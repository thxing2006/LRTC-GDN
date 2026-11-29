import numpy as np
import torch
import torch.nn as nn
import time
from util.time import *
from util.env import *
from inference import inference
import torch.nn.functional as F
from evaluate.evaluate import get_full_err_scores
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score
from torch.utils.data import DataLoader, random_split, Subset
from scipy.stats import iqr


LOF_WEIGHT_SCALE = 0.0
TRAIN_LOF_SCORES = np.array([])

ATTACK_BUS = [0, 1, 2]
ATTACK_WEIGHT = 1
ONLY_ATTACK_BUS = False


def loss_func(y_pred, y_true, attack_labels=None, sample_indices=None):
    loss = F.mse_loss(y_pred, y_true, reduction='none')

    if attack_labels is not None:
        attack_mask = attack_labels.view(-1)
        weight = torch.ones_like(loss)
        for bus in ATTACK_BUS:
            weight[attack_mask == 1, bus] = ATTACK_WEIGHT
        loss = loss * weight

    if sample_indices is not None and LOF_WEIGHT_SCALE > 0:
        batch_weights = TRAIN_LOF_SCORES[sample_indices]
        batch_weights = 1.0 + LOF_WEIGHT_SCALE * batch_weights
        batch_weights = torch.tensor(batch_weights, dtype=torch.float32, device=y_pred.device)
        loss = loss * batch_weights.view(-1, 1, 1)

    if ONLY_ATTACK_BUS:
        loss = loss[:, ATTACK_BUS]
        return loss.mean()

    return loss.mean()


def _apply_gradients(model, optimizer, grad_accum, group_samples):
    """Finish one accumulated group: rescale, clip and step.

    With ``grad_accum == 1`` nothing is rescaled, so the single-batch path stays
    numerically identical to the original training loop.
    """
    if grad_accum > 1:
        for param in model.parameters():
            if param.grad is not None:
                param.grad /= max(1, group_samples)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad()


def train(model=None, save_path='', config={}, train_dataloader=None, val_dataloader=None,
          feature_map={}, test_dataloader=None, test_dataset=None, dataset_name='swat',
          train_dataset=None):

    seed = config['seed']
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=config['decay'])

    # Gradient accumulation: split one logical batch into `grad_accum` micro-batches.
    # Every normalisation in GDN is per node (LayerNorm), and the graph edges are
    # block diagonal across samples, so the loss of a logical batch is exactly the
    # size-weighted mean of its micro-batch losses. Accumulating the *sum* of the
    # micro-batch losses and dividing the gradients by the number of samples at the
    # end of the group therefore reproduces the gradient of the full logical batch.
    grad_accum = max(1, int(config.get('grad_accum', 1) or 1))

    now = time.time()
    train_loss_list = []

    state_stable_lambda = config.get('state_stable_lambda', 0.0)
    embedding_similarity_lambda = config.get('embedding_similarity_lambda', 0.0)

    min_loss = 1e+8
    epoch = config['epoch']
    early_stop_win = 15
    model.train()

    stop_improve_count = 0
    dataloader = train_dataloader

    for i_epoch in range(epoch):
        torch.manual_seed(seed + i_epoch * 1000)
        acu_loss = 0
        model.train()

        optimizer.zero_grad()
        group_samples = 0
        group_loss_sum = 0.0
        group_micro = 0

        for batch in dataloader:
            if len(batch) == 5:
                x, labels, attack_labels, edge_index, sample_idx = batch
            else:
                x, labels, attack_labels, edge_index = batch
                sample_idx = None

            x, labels, edge_index = [item.float().to(get_device()) for item in [x, labels, edge_index]]

            if sample_idx is not None:
                sample_idx = sample_idx.cpu().numpy() if hasattr(sample_idx, 'cpu') else None

            out = model(x, edge_index).float().to(get_device())

            loss_main = loss_func(out, labels, attack_labels, sample_idx)
            loss = loss_main

            if (state_stable_lambda > 0 and
                getattr(model, 'use_state_cond_embedding', False) and
                getattr(model, 'embedding', None) is not None):

                node_index = model.get_node_index(x.device)
                learnable_emb = model.embedding(node_index)
                node_embedding, _ = model.get_state_conditioned_embedding(x, learnable_emb)
                static_embedding = learnable_emb.unsqueeze(0).expand(x.shape[0], -1, -1)
                loss_stable = model.get_state_conditioning_loss(node_embedding, static_embedding)
                loss = loss_main + state_stable_lambda * loss_stable

            if (embedding_similarity_lambda > 0 and
                hasattr(model, 'get_embedding_similarity_loss')):
                loss_sim = model.get_embedding_similarity_loss()
                loss = loss + embedding_similarity_lambda * loss_sim

            micro_samples = int(x.shape[0])
            if grad_accum == 1:
                loss.backward()
            else:
                # Backward on the per-sample sum; divided once per group below.
                (loss * micro_samples).backward()
            group_samples += micro_samples
            group_loss_sum += float(loss.item()) * micro_samples
            group_micro += 1

            if group_micro == grad_accum:
                group_loss = group_loss_sum / max(1, group_samples)
                _apply_gradients(model, optimizer, grad_accum, group_samples)
                train_loss_list.append(group_loss)
                acu_loss += group_loss
                group_samples = 0
                group_micro = 0
                group_loss_sum = 0.0

        # Trailing micro-batches that did not fill a whole group.
        if group_micro > 0:
            group_loss = group_loss_sum / max(1, group_samples)
            _apply_gradients(model, optimizer, grad_accum, group_samples)
            train_loss_list.append(group_loss)
            acu_loss += group_loss
            group_samples = 0
            group_micro = 0
            group_loss_sum = 0.0

        if val_dataloader is not None:
            val_loss, val_result = inference(model, val_dataloader)
            if val_loss < min_loss:
                torch.save(model.state_dict(), save_path)
                min_loss = val_loss
                stop_improve_count = 0
            else:
                stop_improve_count += 1
            if stop_improve_count >= early_stop_win:
                break
        else:
            if acu_loss < min_loss:
                torch.save(model.state_dict(), save_path)
                min_loss = acu_loss

    return train_loss_list
