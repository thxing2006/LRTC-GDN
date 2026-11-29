# -*- coding: utf-8 -*-
import random
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------
# outer seed <-> residual-AE seed 映射
#   outer_seed 为 None 时退回到历史默认值（保持旧结果可复现）
# ----------------------------------------------------------------

LEGACY_LADDER_AE_SEED_BASE = 42
LEGACY_CAL_AE_SEED_BASE = 2000
LEGACY_CAL_SPLIT_SEED_BASE = 1000


def ladder_ae_seed_base(outer_seed):
    """
    Ladder（L1/L2）里 4 个通道 AE 的 seed 基址。
    outer_seed 参与后：1000 + outer_seed * 10，于是
        seed1 -> 1010/1011/1012/1013
        seed5 -> 1050/1051/1052/1053
    outer_seed=None 时保持历史值 42（-> 42/43/44/45）。
    """
    if outer_seed is None:
        return LEGACY_LADDER_AE_SEED_BASE
    return 1000 + int(outer_seed) * 10


def calibration_ae_seed_base(outer_seed):
    """
    Global calibration 里 K 折 x 4 通道 AE 的 seed 基址。
    outer_seed 参与后：2000 + outer_seed * 100（每折再 + k*10 + c）。
    outer_seed=None 时保持历史值 2000。
    """
    if outer_seed is None:
        return LEGACY_CAL_AE_SEED_BASE
    return 2000 + int(outer_seed) * 100


def calibration_split_seed(base_seed, k):
    """
    K 折划分的随机种子。
    注意：这里刻意 **不** 依赖 outer_seed —— 5 个 seed 共用同一套
    train/calibration 划分（common random numbers），这样 seed 之间的差异
    只来自模型与 AE 初始化，而不是来自划分本身。
    """
    return LEGACY_CAL_SPLIT_SEED_BASE + int(k)


def split_channels(residual, num_channels=4):
    channels = []
    for c in range(num_channels):
        idx = np.arange(c, residual.shape[1], 4)
        channels.append(residual[:, idx])
    return channels


def l50_params(r, degenerate_iqr=1e-2):
    """
    逐母线稳健归一化参数 (median, IQR)。

    degenerate_iqr：训练集中近似恒定的母线（IQR≈0）的 IQR 下限。
      * 1e-2（历史默认）：这些列的残差会被放大 20–100 倍；
        在 V/Q 通道上这类列占 47%/56%，会主导通道分数 → 通道失效。
      * 设成一个很大的值（如 1e6）：等效于把这些无信息列归零。
        这是「死通道不应被放大」的正确处理，可用 -degenerate_iqr 切换。
    """
    med = np.median(r, axis=0)
    q75 = np.percentile(r, 75, axis=0)
    q25 = np.percentile(r, 25, axis=0)
    iqr = q75 - q25
    iqr[iqr < 1e-8] = degenerate_iqr
    return med, iqr


def l50_norm(r, med, iqr):
    return (r - med[None, :]) / (iqr[None, :] + 1e-8)


def score_norm_params(s):
    med = np.median(s)
    q75 = np.percentile(s, 75)
    q25 = np.percentile(s, 25)
    iqr = max(q75 - q25, 1e-2)
    return med, iqr


def score_norm(s, med, iqr):
    return (s - med) / (iqr + 1e-8)
