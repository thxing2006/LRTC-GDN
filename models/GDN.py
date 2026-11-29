import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from graph_layer.graph_layer import GraphLayer


def get_batch_edge_index(org_edge_index, batch_num, node_num):
    edge_num = org_edge_index.shape[1]
    batch_edge_index = (
        org_edge_index
        .repeat(1, batch_num)
        .contiguous()
    )
    for i in range(batch_num):
        start = i * edge_num
        end = (i + 1) * edge_num
        batch_edge_index[:, start:end] += i * node_num
    return batch_edge_index.long()


class OutLayer(nn.Module):
    def __init__(self, in_num, node_num, layer_num, inter_num=512, norm_type='layer'):
        super().__init__()
        self.norm_type = norm_type
        modules = []
        for i in range(layer_num):
            if i == layer_num - 1:
                modules.append(nn.Linear(in_num if layer_num == 1 else inter_num, 1))
            else:
                layer_in_num = in_num if i == 0 else inter_num
                modules.append(nn.Linear(layer_in_num, inter_num))
                if norm_type == 'batch':
                    modules.append(nn.BatchNorm1d(inter_num))
                elif norm_type == 'layer':
                    modules.append(nn.LayerNorm(inter_num))
                else:
                    raise ValueError(f"Unknown norm_type: {norm_type}")
                modules.append(nn.ReLU())
        self.mlp = nn.ModuleList(modules)

    def forward(self, x):
        out = x
        for mod in self.mlp:
            if isinstance(mod, nn.BatchNorm1d):
                out = out.permute(0, 2, 1)
                out = mod(out)
                out = out.permute(0, 2, 1)
            else:
                out = mod(out)
        return out


class GNNLayer(nn.Module):
    def __init__(self, in_channel, out_channel, inter_dim=0, heads=1, node_num=100,
                 norm_type='layer', use_attention=True):
        super().__init__()
        self.gnn = GraphLayer(
            in_channel,
            out_channel,
            inter_dim=inter_dim,
            heads=heads,
            concat=False,
            use_attention=use_attention
        )
        self.norm_type = norm_type
        if norm_type == 'batch':
            self.norm = nn.BatchNorm1d(out_channel)
        elif norm_type == 'layer':
            self.norm = nn.LayerNorm(out_channel)
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")
        self.relu = nn.ReLU()
        self.att_weight_1 = None
        self.edge_index_1 = None

    def forward(self, x, edge_index, embedding=None, node_num=0, return_attention=False):
        if return_attention:
            out, (new_edge_index, att_weight) = self.gnn(
                x, edge_index, embedding, return_attention_weights=True
            )
            self.att_weight_1 = att_weight
            self.edge_index_1 = new_edge_index
        else:
            out = self.gnn(
                x, edge_index, embedding, return_attention_weights=False
            )
        out = self.norm(out)
        return self.relu(out)


class GDN(nn.Module):
    def __init__(
        self,
        edge_index_sets,
        node_num,
        dim=64,
        embedding_dim=None,
        out_layer_inter_dim=256,
        input_dim=10,
        out_layer_num=1,
        topk=20,
        graph_mode='learned',
        use_embedding=True,
        physical_features=None,
        feature_per_node=4,
        norm_type='layer',
        use_state_cond_embedding=False,
        use_film_modulation=False,
        similarity_edges=None,
        permute_embedding=False,
        permute_type='full',
        use_hierarchical_embedding=False,
        embedding_mode='original',
        use_residual_modulation=False,
        use_conditioned_scorer=False
    ):
        super().__init__()

        self.edge_index_sets = edge_index_sets
        self.node_num = node_num
        self.graph_mode = graph_mode
        self.use_embedding = use_embedding
        self.feature_per_node = feature_per_node
        self.bus_num = node_num // feature_per_node
        self.norm_type = norm_type
        self.use_state_cond_embedding = use_state_cond_embedding
        self.use_film_modulation = use_film_modulation
        self.dim = dim
        self.similarity_edges = similarity_edges
        self.permute_embedding = permute_embedding
        self.permute_type = permute_type
        self.use_hierarchical_embedding = use_hierarchical_embedding
        self.embedding_mode = embedding_mode
        self.use_residual_modulation = use_residual_modulation
        self.use_conditioned_scorer = use_conditioned_scorer
        self.physical_features = physical_features

        if self.use_conditioned_scorer:
            if not self.use_embedding:
                raise ValueError("use_conditioned_scorer requires use_embedding=True")
            if self.use_hierarchical_embedding:
                raise ValueError("use_conditioned_scorer cannot be used with use_hierarchical_embedding")
            if self.physical_features is not None:
                raise ValueError("use_conditioned_scorer cannot be used with physical_features")
            if self.use_state_cond_embedding or self.use_film_modulation or self.use_residual_modulation:
                raise ValueError("use_conditioned_scorer cannot be combined with other embedding enhancement modes")

        if embedding_dim is None:
            self.embedding_dim = dim
        else:
            self.embedding_dim = embedding_dim

        if self.use_hierarchical_embedding:
            if not self.use_embedding:
                raise ValueError("use_hierarchical_embedding requires use_embedding=True")
            self.bus_embedding = nn.Embedding(self.bus_num, dim)
            self.feature_embedding = nn.Embedding(feature_per_node, dim)
            self.embedding = nn.Embedding(node_num, dim)
            self.embedding_proj = None
        else:
            self.bus_embedding = None
            self.feature_embedding = None
            if self.use_embedding:
                self.embedding = nn.Embedding(node_num, self.embedding_dim)
                if self.embedding_dim != dim:
                    self.embedding_proj = nn.Linear(self.embedding_dim, dim)
                else:
                    self.embedding_proj = None
            else:
                self.embedding = None
                self.embedding_proj = None

        if self.use_residual_modulation:
            self.residual_modulation_mlp = nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            )
            self.residual_lambda = nn.Parameter(torch.tensor(0.0))
        else:
            self.residual_modulation_mlp = None
            self.residual_lambda = None

        if self.physical_features is not None:
            self.physical_encoder = nn.Sequential(
                nn.Linear(physical_features.shape[1], 32),
                nn.ReLU(),
                nn.Linear(32, dim)
            )
            self.alpha = nn.Parameter(torch.tensor(0.0))
        else:
            self.physical_encoder = None
            self.alpha = None

        if self.use_state_cond_embedding:
            if not self.use_embedding:
                raise ValueError("use_state_cond_embedding requires use_embedding=True")
            self.dynamic_encoder = nn.Sequential(
                nn.Linear(input_dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            )
            self.dynamic_norm = nn.LayerNorm(dim)
            self.gate = nn.Sequential(
                nn.Linear(2 * dim, dim),
                nn.GELU(),
                nn.Linear(dim, 1),
                nn.Sigmoid()
            )
            self.state_beta = nn.Parameter(torch.tensor(0.0))
        else:
            self.dynamic_encoder = None
            self.dynamic_norm = None
            self.gate = None
            self.state_beta = None

        if self.use_film_modulation:
            if not self.use_embedding:
                raise ValueError("use_film_modulation requires use_embedding=True")
            self.gamma_layer = nn.Linear(dim, dim)
            nn.init.constant_(self.gamma_layer.weight, 0.0)
            nn.init.constant_(self.gamma_layer.bias, 1.0)
            self.beta_layer = nn.Linear(dim, dim)
            nn.init.constant_(self.beta_layer.weight, 0.0)
            nn.init.constant_(self.beta_layer.bias, 0.0)
        else:
            self.gamma_layer = None
            self.beta_layer = None

        if norm_type == 'batch':
            self.bn_outlayer_in = nn.BatchNorm1d(dim)
        elif norm_type == 'layer':
            self.bn_outlayer_in = nn.LayerNorm(dim)
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        edge_set_num = len(edge_index_sets)
        use_attention = (self.graph_mode != 'none')

        self.gnn_layers = nn.ModuleList([
            GNNLayer(
                input_dim,
                dim,
                inter_dim=dim + dim,
                heads=1,
                norm_type=norm_type,
                use_attention=use_attention
            )
            for _ in range(edge_set_num)
        ])

        self.topk = topk

        self.out_layer = OutLayer(
            dim * edge_set_num,
            node_num,
            out_layer_num,
            inter_num=out_layer_inter_dim,
            norm_type=norm_type
        )

        if self.use_conditioned_scorer:
            self.score_conditioner = nn.Sequential(
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            )
            nn.init.zeros_(self.score_conditioner[-1].weight)
            nn.init.zeros_(self.score_conditioner[-1].bias)
            self.score_lambda = nn.Parameter(torch.tensor(1.0))
        else:
            self.score_conditioner = None
            self.score_lambda = None

        self.cache_edge_index_sets = [{} for _ in range(edge_set_num)]
        self.node_index_cache = {}
        self.gated_edge_cache = [{} for _ in range(edge_set_num)]

        self.dp = nn.Dropout(0.2)

        self.init_params()

        if self.permute_embedding and self.embedding is not None:
            self._permute_embedding()

    def init_params(self):
        if self.embedding is not None:
            nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))
        if self.bus_embedding is not None:
            nn.init.kaiming_uniform_(self.bus_embedding.weight, a=math.sqrt(5))
        if self.feature_embedding is not None:
            nn.init.kaiming_uniform_(self.feature_embedding.weight, a=math.sqrt(5))

    def _permute_embedding(self):
        with torch.no_grad():
            if self.permute_type == 'full':
                perm = torch.randperm(self.node_num)
            elif self.permute_type == 'bus':
                bus_perm = torch.randperm(self.bus_num)
                perm = (bus_perm * self.feature_per_node).unsqueeze(1) + torch.arange(self.feature_per_node).unsqueeze(0)
                perm = perm.reshape(-1)
            elif self.permute_type == 'feature':
                feat_perm = torch.randperm(self.feature_per_node)
                perm = torch.arange(self.bus_num).unsqueeze(1) * self.feature_per_node + feat_perm.unsqueeze(0)
                perm = perm.reshape(-1)
            else:
                raise ValueError(f"Unknown permute_type: {self.permute_type}")
            self.embedding.weight.data = self.embedding.weight.data[perm]

    def get_node_index(self, device):
        key = str(device)
        if key not in self.node_index_cache:
            self.node_index_cache[key] = torch.arange(self.node_num, device=device)
        return self.node_index_cache[key]

    def get_cached_batch_edge(self, edge_index, edge_set_id, batch_num, device):
        key = (batch_num, str(device))
        cache = self.cache_edge_index_sets[edge_set_id]
        if key not in cache:
            cache[key] = get_batch_edge_index(edge_index, batch_num, self.node_num).to(device)
        return cache[key]

    def build_gated_edge_index(self, edge_set_id, node_num, device):
        if self.graph_mode == 'none':
            node_index = self.get_node_index(device)
            edge = torch.stack([node_index, node_index], dim=0).long()
            return edge
        elif self.graph_mode == 'physical':
            return self.edge_index_sets[edge_set_id]
        elif self.graph_mode == 'learned':
            if self.embedding is None:
                raise ValueError("learned graph mode requires embedding")
            key = (node_num, str(device))
            cache = self.gated_edge_cache[edge_set_id]
            if key in cache:
                return cache[key]
            node_index = self.get_node_index(device)
            embeddings = self.embedding(node_index)
            weights = embeddings.detach()
            norm = torch.norm(weights, p=2, dim=-1, keepdim=True)
            weights_norm = weights / (norm + 1e-8)
            cos_ji_mat = torch.matmul(weights_norm, weights_norm.T)
            topk_indices_ji = torch.topk(cos_ji_mat, self.topk, dim=-1, largest=True, sorted=False).indices
            gated_i = torch.arange(node_num, device=device).view(-1, 1).expand(-1, self.topk).reshape(-1)
            gated_j = topk_indices_ji.reshape(-1)
            edge = torch.stack([gated_j, gated_i], dim=0).long()
            cache[key] = edge
            return edge
        else:
            raise ValueError(f"Unknown graph_mode: {self.graph_mode}")

    def get_cached_gated_batch_edge(self, edge_set_id, batch_num, node_num, device):
        key = (batch_num, node_num, str(device))
        cache = self.gated_edge_cache[edge_set_id]
        batch_key = ("batch", key)
        if batch_key not in cache:
            base_edge_index = self.build_gated_edge_index(edge_set_id, node_num, device)
            cache[batch_key] = get_batch_edge_index(base_edge_index, batch_num, node_num).to(device)
        return cache[batch_key]

    def clear_graph_cache(self):
        self.cache_edge_index_sets = [{} for _ in self.cache_edge_index_sets]
        self.gated_edge_cache = [{} for _ in self.gated_edge_cache]
        self.node_index_cache = {}

    def get_state_conditioned_embedding(self, data, learnable_emb):
        B, N, W = data.shape
        static_expanded = learnable_emb.unsqueeze(0).expand(B, -1, -1)
        x_window = data.reshape(B * N, W)
        z_dynamic = self.dynamic_encoder(x_window)
        z_dynamic = z_dynamic.reshape(B, N, self.dim)
        z_dynamic = self.dynamic_norm(z_dynamic)
        z_dynamic = F.normalize(z_dynamic, p=2, dim=-1)
        gate_input = torch.cat([static_expanded, z_dynamic], dim=-1)
        alpha = self.gate(gate_input)
        beta = self.state_beta
        node_embedding = static_expanded + beta * alpha * z_dynamic
        aux = {"dynamic_embedding": z_dynamic, "gate": alpha, "state_beta": beta}
        return node_embedding, aux

    def get_state_conditioning_loss(self, node_embedding, static_embedding, detach_static=False):
        if detach_static:
            static_embedding = static_embedding.detach()
        return torch.mean((node_embedding - static_embedding) ** 2)

    def get_embedding_similarity_loss(self):
        if self.similarity_edges is None or self.embedding is None:
            return torch.tensor(0.0, device=self.embedding.weight.device)
        src = self.similarity_edges[0].to(self.embedding.weight.device)
        dst = self.similarity_edges[1].to(self.embedding.weight.device)
        emb = self.embedding.weight
        return torch.mean((emb[src] - emb[dst]) ** 2)

    def get_node_embedding(self, node_index):
        if self.use_hierarchical_embedding:
            bus_ids = node_index // self.feature_per_node
            feat_ids = node_index % self.feature_per_node
            e_bus = self.bus_embedding(bus_ids)
            e_feat = self.feature_embedding(feat_ids)
            e_res = self.embedding(node_index)
            emb = e_bus + e_feat + e_res
        else:
            if self.embedding is None:
                return None
            emb = self.embedding(node_index)
            if self.embedding_proj is not None:
                emb = self.embedding_proj(emb)

            if self.use_residual_modulation:
                residual = self.residual_modulation_mlp(emb)
                emb = emb + self.residual_lambda * residual

            if self.physical_encoder is not None:
                bus_emb = self.physical_encoder(self.physical_features.to(emb.device))
                physical_feature_emb = bus_emb.repeat_interleave(self.feature_per_node, dim=0)
                emb = emb + self.alpha * physical_feature_emb
        return emb

    def apply_embedding_mode(self, emb):
        if self.embedding_mode == 'original':
            return emb
        elif self.embedding_mode == 'normalize':
            return F.normalize(emb, p=2, dim=-1)
        elif self.embedding_mode == 'magnitude':
            norm = torch.norm(emb, p=2, dim=-1, keepdim=True)
            return norm
        elif self.embedding_mode == 'sign':
            return torch.sign(emb)
        else:
            raise ValueError(f"Unknown embedding_mode: {self.embedding_mode}")

    def forward(self, data, org_edge_index, return_mid=False):
        device = data.device
        batch_num, node_num, all_feature = data.shape

        x = data.clone().detach().view(-1, all_feature).contiguous()

        gcn_outs = []
        node_index = self.get_node_index(device)

        for i, edge_index in enumerate(self.edge_index_sets):
            if self.graph_mode == 'learned':
                batch_edge = self.get_cached_gated_batch_edge(i, batch_num, node_num, device)
            elif self.graph_mode == 'physical':
                batch_edge = self.get_cached_batch_edge(edge_index, i, batch_num, device)
            elif self.graph_mode == 'none':
                self_loop = torch.stack([node_index, node_index], dim=0)
                batch_edge = get_batch_edge_index(self_loop, batch_num, node_num).to(device)
            else:
                raise ValueError(f"Unknown graph_mode: {self.graph_mode}")

            if self.embedding is not None:
                all_embeddings = self.get_node_embedding(node_index)
                if all_embeddings is not None:
                    all_embeddings = all_embeddings.repeat(batch_num, 1)
            else:
                all_embeddings = None

            gcn_out = self.gnn_layers[i](
                x,
                batch_edge,
                node_num=node_num * batch_num,
                embedding=all_embeddings,
                return_attention=False
            )
            gcn_outs.append(gcn_out)

        x = torch.cat(gcn_outs, dim=1)
        mid_feature = x.clone().detach().view(batch_num, node_num, -1)
        x = x.view(batch_num, node_num, -1)

        if self.embedding is not None:
            raw_emb = self.get_node_embedding(node_index)
            node_emb_for_scorer = self.apply_embedding_mode(raw_emb)
            emb_for_mul = node_emb_for_scorer

            if self.use_state_cond_embedding:
                node_emb, _ = self.get_state_conditioned_embedding(data, emb_for_mul)
                node_emb = node_emb.unsqueeze(0).expand(batch_num, -1, -1)
                out = torch.mul(x, node_emb)
            elif self.use_film_modulation:
                gamma = self.gamma_layer(emb_for_mul)
                beta = self.beta_layer(emb_for_mul)
                gamma = gamma.unsqueeze(0).expand(batch_num, -1, -1)
                beta = beta.unsqueeze(0).expand(batch_num, -1, -1)
                out = gamma * x + beta
            else:
                if self.embedding_mode == 'magnitude':
                    emb_batch = emb_for_mul.unsqueeze(0).expand(batch_num, -1, -1)
                    out = x * emb_batch
                else:
                    emb_batch = emb_for_mul.unsqueeze(0).expand(batch_num, -1, -1)
                    out = torch.mul(x, emb_batch)
        else:
            out = x
            node_emb_for_scorer = None

        if isinstance(self.bn_outlayer_in, nn.BatchNorm1d):
            out = out.permute(0, 2, 1)
            out = self.bn_outlayer_in(out)
            out = out.permute(0, 2, 1)
        else:
            out = self.bn_outlayer_in(out)

        out = F.relu(out)
        out = self.dp(out)

        if self.use_conditioned_scorer:
            base_layer = self.out_layer.mlp[-1]
            shared_w = base_layer.weight
            shared_b = base_layer.bias

            delta_w = self.score_conditioner(node_emb_for_scorer)
            delta_w = self.score_lambda * delta_w

            w_node = shared_w + delta_w

            w_node_expanded = w_node.unsqueeze(0).expand(batch_num, -1, -1)
            score = torch.sum(out * w_node_expanded, dim=-1) + shared_b
            final_out = score
        else:
            final_out = self.out_layer(out)
            final_out = final_out.squeeze(-1)

        final_out = final_out.view(batch_num, node_num)

        if return_mid:
            return final_out, mid_feature
        return final_out

    def get_last_state_embedding_stats(self):
        if not self.use_state_cond_embedding:
            return {"state_beta": None}
        return {"state_beta": float(self.state_beta.detach().cpu().item())}