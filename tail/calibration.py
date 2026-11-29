# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .channel_ae import ChannelAE
from .utils import (set_seed, l50_params, l50_norm,
                    score_norm_params, score_norm,
                    calibration_ae_seed_base, calibration_split_seed)
from .tail_scorer import compute_mag_and_tail


CHANNEL_NAMES = ["V", "Angle", "P", "Q"]


def train_channel_ae(model, residuals, epochs=15, batch_size=256, lr=1e-3):
    device = next(model.parameters()).device
    model.train()
    dataset = TensorDataset(torch.tensor(residuals, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=True, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for batch in loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x), x)
            loss.backward()
            optimizer.step()


def global_calibrate(train_channels, device, K=10, cal_ratio=0.2,
                     node_num=118, tail_k=3, num_channels=4,
                     outer_seed=None, degenerate_iqr=1e-2,
                     hidden_dim=32, bottleneck_dim=8):
    """
    normal-only channel reliability calibration.

    输入约束（不允许改动）：
      - 只使用 train_channels：当前 seed 的 normal training residual；
      - 不使用 validation attack，不使用 test labels，不跨 seed 泄漏。

    outer_seed 只影响 4 个通道 AE 的随机初始化（以及由此得到的 w*），
    不影响 K 折划分（划分固定，保证 seed 间比较的 common random numbers）。

    hidden_dim / bottleneck_dim：残差 AE 架构（架构消融用）。
    默认值 (32, 8) 与历史实现一致，不改变任何既有结果。
    """
    print("\n[Global Calibration]")
    T = train_channels[0].shape[0]
    print(f"  Total normal windows: {T}")
    print(f"  outer_seed={outer_seed}  ae_seed_base={calibration_ae_seed_base(outer_seed)}")
    shape_ok = all(r.shape[0] == T for r in train_channels)
    print(f"  input shapes: " + ", ".join(f"ch{c}={r.shape}" for c, r in enumerate(train_channels))
          + f"  (all T equal: {shape_ok})")

    cal_size = int(T * cal_ratio)
    train_size = T - cal_size

    all_stabilities = []
    all_weights_k = []

    for k in range(K):
        g = torch.Generator().manual_seed(calibration_split_seed(1000, k))
        perm = torch.randperm(T, generator=g)
        train_idx = perm[:train_size].numpy()
        cal_idx = perm[train_size:].numpy()

        train_res = [r[train_idx] for r in train_channels]
        cal_res = [r[cal_idx] for r in train_channels]

        res_params = [l50_params(train_res[c], degenerate_iqr) for c in range(num_channels)]
        train_res_norm = [l50_norm(train_res[c], *res_params[c])
                          for c in range(num_channels)]

        ae_models_k = []
        for c in range(num_channels):
            set_seed(calibration_ae_seed_base(outer_seed) + k * 10 + c)
            ae = ChannelAE(node_num=node_num,
                           hidden_dim=hidden_dim,
                           bottleneck_dim=bottleneck_dim).to(device)
            train_channel_ae(ae, train_res_norm[c])
            ae_models_k.append(ae)

        train_mag, _ = compute_mag_and_tail(ae_models_k, train_res_norm,
                                             device, tail_k=tail_k)
        score_params = [score_norm_params(train_mag[:, c])
                        for c in range(num_channels)]

        cal_res_norm = [l50_norm(cal_res[c], *res_params[c])
                        for c in range(num_channels)]
        cal_mag, _ = compute_mag_and_tail(ae_models_k, cal_res_norm,
                                           device, tail_k=tail_k)
        cal_mag_norm = np.stack([
            score_norm(cal_mag[:, c], *score_params[c])
            for c in range(num_channels)
        ], axis=1)

        stability_k = np.maximum(np.std(cal_mag_norm, axis=0), 1e-8)
        all_stabilities.append(stability_k)
        w_k = (1.0 / stability_k) / np.sum(1.0 / stability_k)
        all_weights_k.append(w_k)

        print(f"  k={k:02d}  " + "  ".join(
            f"{n}={v:.4f}" for n, v in zip(CHANNEL_NAMES, stability_k)
        ))

    all_stabilities = np.stack(all_stabilities, axis=0)
    all_weights_k = np.stack(all_weights_k, axis=0)

    mean_stability = all_stabilities.mean(axis=0)
    inv = 1.0 / mean_stability
    global_weights = inv / inv.sum()
    w_std = all_weights_k.std(axis=0)

    print("\n  >>> GLOBAL WEIGHTS w*:")
    for n, w, s in zip(CHANNEL_NAMES, global_weights, w_std):
        print(f"    {n:>7s}: {w:.4f}  (std={s:.4f})")

    return global_weights
