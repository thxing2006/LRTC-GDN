# -*- coding: utf-8 -*-
"""
Tail-aware LRTC-GDN Ladder Evaluator (with localization support)
"""

import numpy as np
import torch

from .channel_ae import ChannelAE
from .utils import (set_seed, l50_params, l50_norm,
                    score_norm_params, score_norm,
                    ladder_ae_seed_base)
from .calibration import train_channel_ae
from .tail_scorer import compute_mag_and_tail


def eval_ladder(train_channels, val_channels, test_channels, global_weights,
                device, num_channels=4, node_num=118,
                tail_k=3, alpha=0.5, localization_channel=2,
                outer_seed=None, degenerate_iqr=1e-2,
                hidden_dim=32, bottleneck_dim=8):
    """
    参数：
        localization_channel : 用于定位的通道 index（默认 2 = P）
        outer_seed           : 外层 5-seed 实验的 seed。显式传入后，4 个通道 AE 的
                               随机初始化随外层 seed 变化（1000 + outer_seed*10 + c）；
                               传 None 时保持历史行为（42 + c）。
                               注意：GDN-T checkpoint 不受影响，这里只改 residual AE 初始化。
        hidden_dim / bottleneck_dim : 残差 AE 架构（架构消融用）。
                               默认 (32, 8) 与历史实现一致。

    返回：
        train_L1, train_L2    : [T_train, 4]  每通道分数
        val_L1,   val_L2      : [T_val,   4]
        test_L1,  test_L2     : [T_test,  4]
        test_loc_node_err     : [T_test, N]  定位通道的节点级重构误差
    """
    res_params = [l50_params(train_channels[c], degenerate_iqr) for c in range(num_channels)]
    train_res_norm = [l50_norm(train_channels[c], *res_params[c])
                      for c in range(num_channels)]

    ae_seed_base = ladder_ae_seed_base(outer_seed)
    print(f"  [eval_ladder] outer_seed={outer_seed}  ae_seed_base={ae_seed_base}  "
          f"channel AE seeds = {[ae_seed_base + c for c in range(num_channels)]}")

    ae_models = []
    for c in range(num_channels):
        set_seed(ae_seed_base + c)
        ae = ChannelAE(node_num=node_num,
                       hidden_dim=hidden_dim,
                       bottleneck_dim=bottleneck_dim).to(device)
        train_channel_ae(ae, train_res_norm[c])
        ae_models.append(ae)

    train_mag, train_tail = compute_mag_and_tail(ae_models, train_res_norm,
                                                   device, tail_k=tail_k)
    mag_params = [score_norm_params(train_mag[:, c]) for c in range(num_channels)]
    tail_params = [score_norm_params(train_tail[:, c]) for c in range(num_channels)]

    def _score(channels):
        res_norm = [l50_norm(channels[c], *res_params[c])
                    for c in range(num_channels)]
        mag, tail = compute_mag_and_tail(ae_models, res_norm, device, tail_k=tail_k)
        mag_n = np.stack([score_norm(mag[:, c], *mag_params[c])
                          for c in range(num_channels)], axis=1)
        tail_n = np.stack([score_norm(tail[:, c], *tail_params[c])
                           for c in range(num_channels)], axis=1)
        L1_per_ch = mag_n
        L2_per_ch = (1 - alpha) * mag_n + alpha * tail_n

        # 所有通道的节点级重构误差（用于定位 + 尺度不变量统计量的横向比较）
        loc_node_err_all = []
        for c in range(num_channels):
            x_c = torch.tensor(res_norm[c], dtype=torch.float32).to(device)
            with torch.no_grad():
                loc_node_err_all.append(
                    ae_models[c].get_reconstruction_error(x_c).cpu().numpy())  # [T, N]
        loc_node_err_all = np.stack(loc_node_err_all, axis=0)   # [C, T, N]
        loc_node_err = loc_node_err_all[localization_channel]   # 兼容旧接口

        return L1_per_ch, L2_per_ch, loc_node_err, loc_node_err_all

    train_L1, train_L2, _, _ = _score(train_channels)
    val_L1, val_L2, _, val_loc_node_err_all = _score(val_channels)
    test_L1, test_L2, test_loc_node_err, test_loc_node_err_all = _score(test_channels)

    return (train_L1, train_L2,
            val_L1, val_L2,
            test_L1, test_L2,
            test_loc_node_err,
            test_loc_node_err_all,
            val_loc_node_err_all)
