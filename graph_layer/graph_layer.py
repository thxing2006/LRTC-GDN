import torch
from torch.nn import Parameter, Linear
import torch.nn.functional as F

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import (
    remove_self_loops,
    add_self_loops,
    softmax
)
from torch_geometric.nn.inits import (
    glorot,
    zeros
)


class GraphLayer(MessagePassing):

    def __init__(
        self,
        in_channels,
        out_channels,
        heads=1,
        concat=True,
        negative_slope=0.2,
        dropout=0,
        bias=True,
        inter_dim=-1,
        use_attention=True,
        **kwargs
    ):
        super().__init__(aggr='add', node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.use_attention = use_attention

        self.__alpha__ = None

        self.lin = Linear(in_channels, heads * out_channels, bias=False)

        self.att_i = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_j = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_i = Parameter(torch.Tensor(1, heads, out_channels))
        self.att_em_j = Parameter(torch.Tensor(1, heads, out_channels))

        if bias:
            if concat:
                self.bias = Parameter(torch.Tensor(heads * out_channels))
            else:
                self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.lin.weight)
        glorot(self.att_i)
        glorot(self.att_j)
        zeros(self.att_em_i)
        zeros(self.att_em_j)
        if self.bias is not None:
            zeros(self.bias)

    def forward(self, x, edge_index, embedding=None, return_attention_weights=False):
        if torch.is_tensor(x):
            x = self.lin(x)
            x = (x, x)
        else:
            x = (self.lin(x[0]), self.lin(x[1]))

        if not self.use_attention:
            out = x[0]

            if self.bias is not None:
                out = out + self.bias

            if return_attention_weights:
                return out, (edge_index, None)

            return out

        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x[1].size(0))

        out = self.propagate(
            edge_index,
            x=x,
            embedding=embedding,
            edges=edge_index,
            return_attention_weights=return_attention_weights
        )

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias

        if return_attention_weights:
            alpha = self.__alpha__
            self.__alpha__ = None
            return out, (edge_index, alpha)

        return out

    def message(self, x_i, x_j, index, ptr, size_i, embedding, edges, return_attention_weights):
        x_i = x_i.view(-1, self.heads, self.out_channels)
        x_j = x_j.view(-1, self.heads, self.out_channels)

        if embedding is not None:
            embedding_i = embedding[index]
            embedding_j = embedding[edges[0]]
            if self.heads == 1:
                embedding_i = embedding_i.unsqueeze(1)
                embedding_j = embedding_j.unsqueeze(1)
            else:
                embedding_i = embedding_i.unsqueeze(1).expand(-1, self.heads, -1)
                embedding_j = embedding_j.unsqueeze(1).expand(-1, self.heads, -1)
        else:
            embedding_i = None
            embedding_j = None

        alpha_i = (x_i * self.att_i).sum(dim=-1)
        alpha_j = (x_j * self.att_j).sum(dim=-1)

        if embedding_i is not None:
            alpha_ei = (embedding_i * self.att_em_i).sum(dim=-1)
            alpha_ej = (embedding_j * self.att_em_j).sum(dim=-1)
            alpha = alpha_i + alpha_ei + alpha_j + alpha_ej
        else:
            alpha = alpha_i + alpha_j

        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index=index, ptr=ptr, num_nodes=size_i, dim=0)

        if return_attention_weights:
            self.__alpha__ = alpha

        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        return x_j * alpha.unsqueeze(-1)

    def __repr__(self):
        return '{}({}, {}, heads={})'.format(
            self.__class__.__name__,
            self.in_channels,
            self.out_channels,
            self.heads
        )