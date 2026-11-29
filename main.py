# -*- coding: utf-8 -*-
"""
连续攻击正向/反向实验稳定版本（GDN-T + PCA）
+ Tail-aware LRTC-GDN 阶梯评估（-use_tail）
"""

import os
from pathlib import Path

# ===== 强制切换工作目录到项目根 =====
os.chdir(Path(__file__).resolve().parent)

import argparse
import hashlib
import json
import random
import re
import sys
import numpy as np
import torch
import pandas as pd
from datetime import datetime

from event_truth import read_events, validate_against_labels

from torch.utils.data import DataLoader, Subset
from sklearn.decomposition import PCA
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from util.env import get_device, set_device
from util.preprocess import build_loc_net, construct_data
from util.net_struct import (get_feature_map, get_fc_graph_struc,
                             get_topology_graph_struc)
from datasets.TimeDataset import TimeDataset
from models.GDN import GDN

from train.train import train
from inference import inference

from evaluate.evaluate import (
    get_full_err_scores,
    get_best_performance_data,
    get_val_performance_data
)

from location import (
    pca_node_localization,
    get_top_k_nodes,
    localization_accuracy,
    node_recall_at_k
)


# ================================================================
# Evaluation protocol helpers
#   - seed / checkpoint 一一对应校验
#   - seed-specific anchor operating point 推导
#   - 分数分布诊断 / 时间对齐诊断
# 说明：这里只做 evaluation protocol 层的检查与统计，
#       不改变 GDN-T backbone、residual 定义、AE、tail scorer 与 channel 权重逻辑。
# ================================================================

CHECKPOINT_SEED_RE = re.compile(r'best_seed(?P<seed>\d+)\.pt$', re.IGNORECASE)


def checkpoint_sha256(path, chunk_size=1 << 20):
    """checkpoint 指纹，用于证明 seed/checkpoint 配对与复现性。"""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_seed_from_checkpoint(path):
    """从 best_seed{N}.pt 解析 seed；无法解析返回 None。"""
    if not path:
        return None
    m = CHECKPOINT_SEED_RE.search(Path(path).name)
    return int(m.group('seed')) if m else None


def resolve_checkpoint_seed(checkpoint_path, explicit_seed=None):
    """
    返回 (checkpoint_seed, source)。

    优先级：显式 -checkpoint_seed > 文件名 best_seed{N}.pt > 无法确定 (None, 'unknown')。
    显式值与文件名冲突时直接报错（不允许"手动覆盖成任意 seed"）。
    """
    filename_seed = parse_seed_from_checkpoint(checkpoint_path)
    explicit = None if explicit_seed in (None, -1, 0) else int(explicit_seed)

    if explicit is not None:
        if filename_seed is not None and filename_seed != explicit:
            raise SystemExit(
                f"ERROR: -checkpoint_seed={explicit} 与 checkpoint 文件名中的 "
                f"seed{filename_seed} 不一致: {checkpoint_path}\n"
                "       Seed and checkpoint must match for final 5-seed evaluation."
            )
        return explicit, 'explicit'

    if filename_seed is not None:
        return filename_seed, 'filename'

    return None, 'unknown'


def derive_anchor_operating_point(normal_scores_gdn, hist_percentile=99.0,
                                  fpr_floor=0.001, fpr_ceil=0.99):
    """
    从"当前这次 run（当前 seed x 当前 HR）"自己的 normal 分数推导 anchor operating point。

    定义（保持原始 GDN-T historical protocol）：
        historical_thr     = percentile(normal_scores_gdn 全部元素展平, 99.0)
                             —— 必须是 2D 展平的 P99，不能改成 percentile(max(axis=0))
        gdn_normal_frame   = max(normal_scores_gdn, axis=0)
        anchor_fpr         = mean(gdn_normal_frame > historical_thr)
        anchor_q           = 1 - anchor_fpr

    L0 / L1 / L2 三个 ladder 共用同一个 seed-specific 的 anchor_q，
    但各自的阈值 tau 由各自 val frame score 的该分位数给出（阈值数值可以不同，
    正常样本上的 operating point 相同）。

    注意：anchor_fpr 必须在每次 (seed x HR) 运行时独立计算，不能全局写死。

    ★ 关于 fpr_ceil：
      旧实现对 anchor_fpr 做 min(fpr, 0.5) 截断。由于 historical_thr 是
      **472 个特征展平后的 P99**，而 anchor_fpr 是在 **frame-level max** 上统计的，
      两者尺度天然不同，实测 raw FPR 常见 45%~62%。一旦触顶，anchor_q 被强行钉在
      0.5（= val 中位数），"historical-anchored" 的定义就被静默替换掉了。
      因此默认上限放宽到 0.99：只防止退化为极端分位数，不再掩盖真实 anchor。
      触顶/触底时在下方显式打印 clip 警告。
    """
    arr = np.asarray(normal_scores_gdn, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"normal_scores_gdn 应为 2 维 [n_feature, T_val]，实际 shape={arr.shape}"
        )

    historical_thr = float(np.percentile(arr.ravel(), hist_percentile))
    gdn_normal_frame = np.max(arr, axis=0)
    raw_fpr = float(np.mean(gdn_normal_frame > historical_thr))
    clipped_fpr = float(min(max(raw_fpr, fpr_floor), fpr_ceil))
    clip_active = bool(abs(clipped_fpr - raw_fpr) > 1e-12)
    if clip_active:
        print(
            f"  [WARN] anchor_fpr={raw_fpr:.4%} 超出 [{fpr_floor}, {fpr_ceil}] "
            f"-> 被截断为 {clipped_fpr:.4%}；anchor_q 已不再等于 1-raw_FPR，"
            "该 seed 的 operating point 不具备 historical-anchored 的含义。"
        )

    return {
        'percentile': float(hist_percentile),
        'historical_thr': historical_thr,
        'gdn_normal_frame': gdn_normal_frame,
        'raw_fpr': raw_fpr,
        'anchor_fpr': clipped_fpr,
        'anchor_q': 1.0 - clipped_fpr,
        'fpr_floor': float(fpr_floor),
        'fpr_ceil': float(fpr_ceil),
        'clip_active': clip_active,
        'n_features': int(arr.shape[0]),
        'n_val_frames': int(arr.shape[1]),
    }


def describe_scores(name, arr, indent='  '):
    """打印并返回一维分数的分布诊断（§11）。"""
    a = np.asarray(arr, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        print(f"{indent}{name}: <empty>")
        return {}

    stats = {
        'n': int(a.size),
        'min': float(np.min(a)),
        'mean': float(np.mean(a)),
        'std': float(np.std(a)),
        'p50': float(np.percentile(a, 50)),
        'p95': float(np.percentile(a, 95)),
        'p99': float(np.percentile(a, 99)),
        'max': float(np.max(a)),
    }
    print(
        f"{indent}{name}: n={stats['n']} min={stats['min']:.6f} "
        f"mean={stats['mean']:.6f} std={stats['std']:.6f} "
        f"P50={stats['p50']:.6f} P95={stats['p95']:.6f} "
        f"P99={stats['p99']:.6f} max={stats['max']:.6f}"
    )
    return stats


def target_fpr_threshold(scores, target_fpr):
    """Return a strict-greater threshold whose calibration FPR does not exceed target."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("calibration scores are empty")
    if not 0.0 < float(target_fpr) < 1.0:
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    threshold = float(np.quantile(arr, 1.0 - float(target_fpr), method='higher'))
    calibration_fpr = float(np.mean(arr > threshold))
    return threshold, calibration_fpr


def build_similarity_pairs(X_train, node_num, topk=5):
    corr = np.corrcoef(X_train.T)
    np.fill_diagonal(corr, -1.0)
    src_nodes, dst_nodes = [], []
    for i in range(node_num):
        topk_indices = np.argsort(corr[i])[-topk:]
        for j in topk_indices:
            src_nodes.append(i)
            dst_nodes.append(j)
    return torch.tensor([src_nodes, dst_nodes], dtype=torch.long)


class Main:

    def __init__(self, train_config, env_config):
        self.train_config = train_config
        self.env_config = env_config
        self.datestr = None

        # ==== 第一步：seed / checkpoint 一一对应校验（在读数据、建模型之前）====
        self.checkpoint_info = self.validate_seed_checkpoint_pairing()

        dataset = self.env_config['dataset']
        data_path = self.env_config.get('data_path', '')

        if data_path:
            train_path = os.path.join(data_path, 'train.csv')
            test_path = os.path.join(data_path, 'test.csv')
        else:
            train_path = f'./data/{dataset}/train.csv'
            test_path = f'./data/{dataset}/test.csv'

        train_orig = pd.read_csv(train_path, sep=',', index_col=0)
        test_orig = pd.read_csv(test_path, sep=',', index_col=0)

        self.test_orig_raw = test_orig.copy()

        train = train_orig.copy()
        test = test_orig.copy()

        if 'attack' in train.columns:
            train = train.drop(columns=['attack'])
        if 'attack' in test.columns:
            test = test.drop(columns=['attack'])
        if 'attack_type' in test.columns:
            test = test.drop(columns=['attack_type'])

        self.X_train = train.values.astype(np.float32)
        self.X_test = test.values.astype(np.float32)
        self.y_test = test_orig['attack'].values.astype(int)

        self.dataset_name = dataset
        self.train_feature_columns = list(train.columns)

        feature_map = get_feature_map(dataset)
        graph_structure = env_config.get('graph_structure', 'fc')
        if graph_structure == 'topology':
            fc_struc = get_topology_graph_struc(dataset)
            print(f'[graph] structure=physical topology '
                  f'({len(fc_struc)} nodes for dataset "{dataset}")')
        elif graph_structure == 'fc':
            fc_struc = get_fc_graph_struc(dataset)
            print(f'[graph] structure=fully connected '
                  f'({len(fc_struc)} nodes for dataset "{dataset}")')
        else:
            raise ValueError(f'Unknown graph_structure: {graph_structure}')

        set_device(env_config['device'])
        self.device = get_device()

        fc_edge_index = build_loc_net(
            fc_struc,
            list(train.columns),
            feature_map=feature_map
        )
        fc_edge_index = torch.tensor(fc_edge_index, dtype=torch.long)
        self.feature_map = feature_map
        self.fc_edge_index = fc_edge_index

        train_data = construct_data(train, feature_map, labels=0)
        test_data = construct_data(test, feature_map, labels=test_orig['attack'].tolist())

        cfg = {
            'slide_win': train_config['slide_win'],
            'slide_stride': train_config['slide_stride']
        }
        self.cfg = cfg

        train_dataset = TimeDataset(train_data, fc_edge_index, mode='train', config=cfg)
        test_dataset = TimeDataset(test_data, fc_edge_index, mode='test', config=cfg)

        self.train_dataloader, self.val_dataloader = self.get_loaders(
            train_dataset,
            train_config['seed'],
            train_config['batch'],
            train_config['val_ratio']
        )
        self.test_dataloader = DataLoader(
            test_dataset, batch_size=train_config['batch'], shuffle=False, num_workers=0
        )

        self.normal_calibration_dataloader = None
        self.normal_calibration_info = {
            'source': 'internal_validation',
            'external': False,
            'n_windows': 0,
            'n_blocks': 0,
        }
        calibration_path = self.env_config.get('normal_calibration_path', '')
        if calibration_path:
            calibration_path = Path(calibration_path).resolve()
            blocks_path_arg = self.env_config.get('normal_calibration_blocks', '')
            blocks_path = (
                Path(blocks_path_arg).resolve()
                if blocks_path_arg
                else calibration_path.parent / 'blocks.json'
            )
            if not calibration_path.is_file():
                raise SystemExit(
                    f"ERROR: normal calibration CSV not found: {calibration_path}")
            if not blocks_path.is_file():
                raise SystemExit(
                    f"ERROR: normal calibration blocks not found: {blocks_path}")

            cal_orig = pd.read_csv(calibration_path, sep=',', index_col=0)
            if list(cal_orig.columns) != self.train_feature_columns:
                raise SystemExit(
                    "ERROR: normal calibration feature columns do not exactly "
                    "match train.csv columns/order.\n"
                    f"       calibration={len(cal_orig.columns)} columns, "
                    f"train={len(self.train_feature_columns)} columns")
            if cal_orig.empty:
                raise SystemExit("ERROR: normal calibration CSV is empty")
            if not np.isfinite(cal_orig.values).all():
                raise SystemExit("ERROR: normal calibration CSV contains non-finite values")
            expected_index = np.arange(len(cal_orig))
            if not np.array_equal(cal_orig.index.to_numpy(), expected_index):
                raise SystemExit(
                    "ERROR: normal calibration index must be contiguous 0..N-1")

            blocks_payload = json.loads(blocks_path.read_text(encoding='utf-8'))
            if blocks_payload.get('protocol') != 'old_protocol':
                raise SystemExit(
                    "ERROR: normal calibration blocks must use old_protocol")
            if int(blocks_payload.get('slide_win', -1)) != int(train_config['slide_win']):
                raise SystemExit(
                    "ERROR: normal calibration slide_win does not match this run")
            if int(blocks_payload.get('total_frames', -1)) != len(cal_orig):
                raise SystemExit(
                    "ERROR: normal calibration total_frames does not match CSV")

            blocks = sorted(
                blocks_payload.get('blocks', []),
                key=lambda item: int(item['start']))
            if not blocks:
                raise SystemExit("ERROR: normal calibration has no blocks")
            subset_indices = []
            block_records = []
            expected_start = 0
            for block in blocks:
                start = int(block['start'])
                end = int(block['end'])
                n_frames = int(block.get('n_frames', end - start + 1))
                if start != expected_start or end < start or end >= len(cal_orig):
                    raise SystemExit(
                        "ERROR: normal calibration blocks must be contiguous, "
                        "ordered, and within CSV bounds")
                if n_frames != end - start + 1:
                    raise SystemExit(
                        "ERROR: normal calibration block frame count mismatch")
                allowed_end = list(
                    range(start + train_config['slide_win'], end + 1))
                expected_n_windows = end - start + 1 - train_config['slide_win']
                if int(block.get('n_windows', expected_n_windows)) != expected_n_windows:
                    raise SystemExit(
                        "ERROR: normal calibration block window count mismatch")
                subset_indices.extend(
                    end_pos - train_config['slide_win'] for end_pos in allowed_end)
                block_records.append({
                    'block_id': int(block['block_id']),
                    'seed': int(block['seed']),
                    'start': start,
                    'end': end,
                    'n_frames': n_frames,
                    'n_windows': expected_n_windows,
                    'sha256': block.get('sha256'),
                })
                expected_start = end + 1
            if expected_start != len(cal_orig):
                raise SystemExit(
                    "ERROR: normal calibration blocks do not cover the full CSV")
            if len(subset_indices) != int(blocks_payload.get('total_windows', -1)):
                raise SystemExit(
                    "ERROR: normal calibration total_windows mismatch")

            cal_data = construct_data(cal_orig, feature_map, labels=0)
            cal_dataset = TimeDataset(
                cal_data, fc_edge_index, mode='test', config=cfg)
            if max(subset_indices) >= len(cal_dataset):
                raise RuntimeError(
                    "ERROR: normal calibration subset exceeds dataset length")
            self.normal_calibration_dataloader = DataLoader(
                Subset(cal_dataset, subset_indices),
                batch_size=train_config['batch'],
                shuffle=False,
                num_workers=0,
            )
            self.X_normal_calibration = cal_orig.values.astype(np.float32)
            self.normal_calibration_frames = np.asarray([
                idx + train_config['slide_win'] for idx in subset_indices
            ], dtype=np.int64)

            manifest_path = calibration_path.parent / 'manifest.json'
            manifest = {}
            manifest_matches = None
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                expected_sha = (
                    manifest.get('normalization', {})
                    .get('calibration_csv_sha256')
                )
                if expected_sha:
                    actual_sha = checkpoint_sha256(calibration_path)
                    manifest_matches = bool(actual_sha == expected_sha)
                    if not manifest_matches:
                        raise SystemExit(
                            "ERROR: normal calibration CSV hash does not match "
                            "manifest.json")
            self.normal_calibration_info = {
                'source': 'external_normal_calibration',
                'external': True,
                'path': str(calibration_path),
                'sha256': checkpoint_sha256(calibration_path),
                'blocks_path': str(blocks_path),
                'blocks_sha256': checkpoint_sha256(blocks_path),
                'manifest_path': str(manifest_path) if manifest else None,
                'manifest_matches': manifest_matches,
                'n_frames': int(len(cal_orig)),
                'n_windows': int(len(subset_indices)),
                'n_blocks': int(len(blocks)),
                'seeds': [int(block['seed']) for block in block_records],
                'blocks': block_records,
                'fit_policy': (
                    'threshold/operating-point calibration only; '
                    'not used for fitting, early stopping, or model selection'),
            }
            print(
                f"[normal calibration] {len(cal_orig)} frames, "
                f"{len(subset_indices)} non-crossing windows, "
                f"{len(blocks)} blocks")

        physical_features = None
        if self.env_config.get('use_physical_embedding', False):
            print("计算母线级物理统计 embedding...")
            n_bus_ = self.X_train.shape[1] // 4
            X_train_reshaped = self.X_train.reshape(-1, n_bus_, 4)
            node_means = X_train_reshaped.mean(axis=0)
            node_stds = X_train_reshaped.std(axis=0)
            physical_features = np.concatenate([node_means, node_stds], axis=1)
            physical_features = torch.tensor(physical_features, dtype=torch.float32)
        elif self.env_config.get('use_dynamic_embedding', False):
            print("计算母线级动态统计 embedding...")
            n_bus_ = self.X_train.shape[1] // 4
            X_diff = np.diff(self.X_train, axis=0).reshape(-1, n_bus_, 4)
            std_diff = X_diff.std(axis=0)
            median_diff = np.median(X_diff, axis=0)
            mad_diff = np.median(np.abs(X_diff - median_diff), axis=0)
            dynamic_features = np.concatenate([std_diff, mad_diff], axis=1)
            physical_features = torch.tensor(dynamic_features, dtype=torch.float32)

        similarity_edges = None
        if self.env_config.get('use_embedding_similarity', False):
            print("构建节点相似对...")
            similarity_edges = build_similarity_pairs(self.X_train, len(feature_map), topk=5)

        edge_index_sets = [fc_edge_index]

        # 关键：use_embedding 硬编码 True，与预训练 checkpoint 一致
        self.model = GDN(
            edge_index_sets,
            len(feature_map),
            dim=train_config['dim'],
            embedding_dim=self.env_config.get('embedding_dim', None),
            input_dim=train_config['slide_win'],
            out_layer_num=train_config['out_layer_num'],
            out_layer_inter_dim=train_config['out_layer_inter_dim'],
            topk=train_config['topk'],
            graph_mode=self.env_config.get('graph_mode', 'learned'),
            use_embedding=not self.env_config.get('no_embedding', False),
            physical_features=physical_features,
            feature_per_node=4,
            norm_type=self.env_config.get('norm_type', 'layer'),
            use_state_cond_embedding=self.env_config.get('use_state_cond_embedding', False),
            use_film_modulation=self.env_config.get('use_film_modulation', False),
            similarity_edges=similarity_edges,
            permute_embedding=self.env_config.get('permute_embedding', False),
            permute_type=self.env_config.get('permute_type', 'full'),
            use_hierarchical_embedding=self.env_config.get('use_hierarchical_embedding', False),
            embedding_mode=self.env_config.get('embedding_mode', 'original'),
            use_residual_modulation=self.env_config.get('use_residual_modulation', False),
            use_conditioned_scorer=self.env_config.get('use_conditioned_scorer', False)
        ).to(self.device)

    # ================================================================
    # seed / checkpoint 管理
    # ================================================================
    def validate_seed_checkpoint_pairing(self):
        """
        规则（§4）：
          1. -random_seed 必须与 checkpoint 的 seed 一致，否则直接 ERROR 并停止；
          2. checkpoint 的 seed 优先从文件名 best_seed{N}.pt 解析，
             文件名解析不出来时必须显式给 -checkpoint_seed；
          3. -checkpoint_seed 与文件名冲突时直接 ERROR；
          4. 正式 5-seed 评估（-use_tail）不允许使用无法确定 seed 的 checkpoint。
        不涉及模型/算法，只做协议层校验。
        """
        info = {
            'path': '',
            'sha256': None,
            'random_seed': int(self.train_config['seed']),
            'seed_in_filename': None,
            'seed': None,
            'seed_source': 'none',
            'checked': False,
        }

        ckpt = self.env_config.get('load_model_path', '')
        if not ckpt:
            return info

        info['path'] = os.path.abspath(ckpt)
        if not os.path.isfile(ckpt):
            # 交给后面的 torch.load 报错，这里只提示
            print(f"WARNING: checkpoint 不存在: {ckpt}")
            return info

        explicit = self.env_config.get('checkpoint_seed', -1)
        ckpt_seed, source = resolve_checkpoint_seed(ckpt, explicit)

        info['sha256'] = checkpoint_sha256(ckpt)
        info['seed_in_filename'] = parse_seed_from_checkpoint(ckpt)
        info['seed'] = ckpt_seed
        info['seed_source'] = source
        info['checked'] = True

        random_seed = int(self.train_config['seed'])

        if ckpt_seed is None:
            if self.env_config.get('use_tail', False):
                raise SystemExit(
                    f"ERROR: 无法从 checkpoint 文件名解析 seed: {ckpt}\n"
                    "       正式 5-seed 评估要求 seed 与 checkpoint 严格一一对应；\n"
                    "       请显式传入 -checkpoint_seed <seed>，或把 checkpoint 命名为 best_seed{N}.pt。"
                )
            print(f"WARNING: 无法解析 checkpoint seed（{os.path.basename(ckpt)}），跳过一致性校验。")
            return info

        if ckpt_seed != random_seed:
            raise SystemExit(
                f"ERROR: random_seed={random_seed} but checkpoint appears to be seed{ckpt_seed}.\n"
                f"       checkpoint: {ckpt}\n"
                f"       sha256    : {info['sha256'][:16]}...\n"
                "       Seed and checkpoint must match for final 5-seed evaluation."
            )

        return info

    # ================================================================
    # 主入口
    # ================================================================
    def run(self):
        if self.env_config.get('use_tail', False):
            self.run_tail_eval()
            return

        if self.env_config.get('reverse_exp', False):
            self.run_reverse_exp()
            return

        if len(self.env_config['load_model_path']) > 0:
            model_save_path = self.env_config['load_model_path']
            print(f"加载模型: {model_save_path}")
        else:
            model_save_path = self.get_save_path()[0]
            print("训练 GDN-T...")
            self.train_log = train(
                self.model,
                model_save_path,
                config=self.train_config,
                train_dataloader=self.train_dataloader,
                val_dataloader=self.val_dataloader,
                feature_map=self.feature_map,
                test_dataloader=self.test_dataloader,
                test_dataset=None,
                train_dataset=None,
                dataset_name=self.dataset_name
            )
            print("训练完成。")

        self.model.load_state_dict(torch.load(model_save_path, map_location=self.device))
        best_model = self.model.to(self.device)
        best_model.eval()

        if hasattr(self.model, 'use_state_cond_embedding') and self.model.use_state_cond_embedding:
            stats = self.model.get_last_state_embedding_stats()
            print(f"state_beta: {stats['state_beta']:.8f}")

        _, test_result = inference(best_model, self.test_dataloader)
        _, val_result = inference(best_model, self.val_dataloader)

        test_scores, normal_scores = get_full_err_scores(test_result, val_result)

        window = self.train_config['slide_win']
        labels_aligned = self.y_test[window:].astype(int)
        min_len = min(test_scores.shape[1], len(labels_aligned))
        test_scores = test_scores[:, :min_len]
        labels_final = labels_aligned[:min_len]

        gdn_scores = np.max(test_scores, axis=0)

        _, _, _, _, gdn_th_fixed = get_val_performance_data(
            test_scores,
            normal_scores,
            labels_final.tolist(),
            topk=1
        )

        best_info = get_best_performance_data(
            test_scores,
            labels_final.tolist(),
            topk=1
        )

        print("\n" + "=" * 70)
        print("GDN-T 检测结果 (固定 99% 阈值)")
        print("=" * 70)

        prec_fixed = compute_precision(labels_final, gdn_scores, gdn_th_fixed)
        rec_fixed = compute_recall(labels_final, gdn_scores, gdn_th_fixed)
        f1_fixed = compute_f1(labels_final, gdn_scores, gdn_th_fixed)
        auc_fixed = compute_auc(labels_final, gdn_scores)

        print(f"Threshold: {gdn_th_fixed:.6f}")
        print(f"Precision: {prec_fixed:.4f}")
        print(f"Recall:    {rec_fixed:.4f}")
        print(f"F1:        {f1_fixed:.4f}")
        print(f"AUC:       {auc_fixed:.4f}")

        print("\n" + "=" * 70)
        print("GDN-T 检测结果 (最佳 F1 阈值) — ORACLE / TEST-LABEL-ASSISTED")
        print("  [WARN] 该阈值由 test labels 扫描得到，仅作参考，不得作为正式主结果")
        print("=" * 70)

        print(f"Threshold: {best_info[4]:.6f}")
        print(f"Precision: {best_info[1]:.4f}")
        print(f"Recall:    {best_info[2]:.4f}")
        print(f"F1:        {best_info[0]:.4f}")
        print(f"AUC:       {best_info[3]:.4f}")

        print("\n" + "=" * 70)
        print("GDN-T 异常分数分布统计")
        print("=" * 70)

        normal_mask_final = (labels_final == 0)
        attack_mask_final = (labels_final == 1)

        if normal_mask_final.sum() > 0 and attack_mask_final.sum() > 0:
            normal_scores_final = gdn_scores[normal_mask_final]
            attack_scores_final = gdn_scores[attack_mask_final]

            mu_n = np.mean(normal_scores_final)
            sigma_n = np.std(normal_scores_final)
            mu_a = np.mean(attack_scores_final)
            sigma_a = np.std(attack_scores_final)

            d_prime = (mu_a - mu_n) / np.sqrt((sigma_a ** 2 + sigma_n ** 2) / 2)

            print(f"正常样本异常分数: 均值={mu_n:.6f}, 标准差={sigma_n:.6f}")
            print(f"  P95={np.percentile(normal_scores_final, 95):.6f}, P99={np.percentile(normal_scores_final, 99):.6f}")
            print(f"攻击样本异常分数: 均值={mu_a:.6f}, 标准差={sigma_a:.6f}")
            print(f"  P95={np.percentile(attack_scores_final, 95):.6f}, P99={np.percentile(attack_scores_final, 99):.6f}")
            print(f"分离度 d' = {d_prime:.6f}")
        else:
            print("[WARN] 正常或攻击样本为空，无法计算分离度")

        print("\n" + "=" * 70)
        print("PCA 节点定位")
        print("=" * 70)

        pca_model = PCA(n_components=50)
        pca_model.fit(self.X_train)

        node_scores = pca_node_localization(self.X_test, pca_model)

        test_labels_orig = self.y_test
        attack_indices_raw = np.where(test_labels_orig == 1)[0]

        if len(attack_indices_raw) == 0:
            print("无攻击样本。")
        else:
            node_scores_attack = node_scores[attack_indices_raw]
            avg_scores = np.mean(node_scores_attack, axis=0)
            top10 = np.argsort(-avg_scores)[:10]
            print("Top-10 异常节点: " + ", ".join([f"BUS{n}" for n in top10]))

            if self.env_config.get('eval_mode', 'paper') == 'paper':
                true_nodes = list(self.env_config.get('attack_nodes') or [])
                events_path = Path(self.env_config.get('data_path', '')) / 'events.csv'
                if events_path.is_file():
                    events = read_events(events_path)
                    true_nodes = sorted({
                        int(bus) for event in events for bus in event['buses']
                    })
                    print(f"Event truth source: {events_path.resolve()} "
                          f"({len(events)} events)")
                if not true_nodes:
                    print("[WARN] No events.csv or explicit -attack_nodes; "
                          "ground-truth localization nodes are unavailable.")
                print(f"真实攻击节点: {true_nodes}")

                top_nodes_attack, _ = get_top_k_nodes(node_scores_attack, k=5)

                for k in [1, 3, 5]:
                    hit_acc, hits, total = localization_accuracy(top_nodes_attack, true_nodes, k)
                    node_rec, node_rec_dict = node_recall_at_k(top_nodes_attack, true_nodes, k)
                    print(f"Top-{k} Hit@K: {hit_acc:.2%} ({hits}/{total}) | Node Recall@K: {node_rec:.2%} {node_rec_dict}")

                print("\nEvent-level 定位评估:")
                for k in [1, 3, 5]:
                    event_topk = top10[:k]
                    hit = len(set(event_topk) & set(true_nodes)) > 0
                    print(f"  Event-level Top-{k}: {'命中' if hit else '未命中'} (预测节点: {[f'BUS{n}' for n in event_topk]})")

    # ================================================================
    # Tail-aware Ladder Evaluation
    # ================================================================
    def run_tail_eval(self):
        """Tail-aware LRTC-GDN 阶梯评估（含 Tail 定位）"""
        from collections import Counter
        from sklearn.metrics import (
            average_precision_score as _ap,
            f1_score as _f1, precision_score as _prec, recall_score as _rec
        )
        from tail.utils import split_channels
        from tail.calibration import global_calibrate
        from tail.ladder_evaluator import eval_ladder

        print("\n" + "=" * 78)
        print("Tail-aware LRTC-GDN Ladder Evaluation (Normal-calibrated + Localization)")
        print("=" * 78)

        if not self.env_config['load_model_path']:
            print("ERROR: --use_tail 需要 -load_model_path")
            return

        seed = int(self.train_config['seed'])
        # residual-AE 的初始化 seed：默认跟随外层 seed，可用 -ae_seed 单独覆盖，
        # 以便把 "AE 初始化" 这一随机源的方差从 checkpoint 差异中分离出来测量。
        ae_seed = self.env_config.get('ae_seed', -1)
        ae_seed = seed if ae_seed is None or ae_seed < 0 else int(ae_seed)
        data_path = self.env_config.get('data_path', '')
        hr_tag = Path(data_path).name if data_path else self.env_config['dataset']
        ckpt_info = self.checkpoint_info

        model_save_path = self.env_config['load_model_path']
        print(f"\n[Run] seed={seed}  hr={hr_tag}  device={self.device}")
        print(f"[Run] ae_seed = {ae_seed}  (residual-AE 初始化；GDN-T checkpoint 不受影响)")
        print(f"[Run] checkpoint = {os.path.abspath(model_save_path)}")
        if ckpt_info.get('sha256'):
            print(f"[Run] checkpoint sha256 = {ckpt_info['sha256']}")
        print(f"[Run] checkpoint seed = {ckpt_info.get('seed')} "
              f"(source={ckpt_info.get('seed_source')})  <-- 已与 -random_seed={seed} 校验一致")

        self.model.load_state_dict(
            torch.load(model_save_path, map_location=self.device)
        )

        # ------------------------------------------------------------
        # 负向对照（negative control）：打乱节点嵌入后重新评估。
        # 注意：permute 必须发生在 load_state_dict **之后**，否则会被
        # checkpoint 覆盖掉，开关静默失效（旧代码就是这个情况）。
        # ------------------------------------------------------------
        self.permute_info = None
        if self.env_config.get('permute_embedding', False):
            emb = getattr(self.model, 'embedding', None)
            if emb is None:
                raise SystemExit('ERROR: -permute_embedding 需要 use_embedding=True')
            ptype = self.env_config.get('permute_type', 'full')
            torch.manual_seed(12345)          # 固定，保证对照可复现
            before = emb.weight.detach().clone()
            self.model._permute_embedding()
            moved = float((emb.weight.detach() - before).abs().max().item())
            self.permute_info = {'type': ptype, 'max_delta': moved}
            print(f"\n[Negative Control] permute_embedding type={ptype}  "
                  f"嵌入最大改动={moved:.6f}（0 表示未生效）")

        best_model = self.model.to(self.device)
        best_model.eval()

        window = self.train_config['slide_win']
        res_win = 5
        start_idx = window + res_win

        # 结果记录（用于 5-seed 汇总与 regression check）
        record = {
            'seed': seed,
            'ae_seed': ae_seed,
            'hr': hr_tag,
            'data_path': data_path,
            'checkpoint': os.path.abspath(model_save_path),
            'checkpoint_sha256': ckpt_info.get('sha256'),
            'checkpoint_seed': ckpt_info.get('seed'),
            'checkpoint_seed_source': ckpt_info.get('seed_source'),
            'window': window,
            'res_win': res_win,
            'start_idx': start_idx,
            'permute': self.permute_info,
            # 溯源：图结构轴 / 嵌入轴 / 训练口径。缺了这些字段，不同消融行的
            # JSON 只能靠目录名区分，回归检查时无法自证口径。
            'graph_mode': self.env_config.get('graph_mode'),
            'graph_structure': self.env_config.get('graph_structure'),
            'no_embedding': bool(self.env_config.get('no_embedding', False)),
            'batch': self.train_config.get('batch'),
            'grad_accum': self.train_config.get('grad_accum'),
            'dim': self.train_config.get('dim'),
            'topk': self.train_config.get('topk'),
            'target_fpr': float(self.env_config.get('target_fpr', 0.01)),
            'calibration': dict(self.normal_calibration_info),
        }

        # ============================================================
        # 1. L0 分数 + anchor FPR
        # ============================================================
        calibration_loader = (
            self.normal_calibration_dataloader
            if self.normal_calibration_dataloader is not None
            else self.val_dataloader
        )
        _, test_result = inference(best_model, self.test_dataloader)
        _, val_result = inference(best_model, self.val_dataloader)
        if calibration_loader is self.val_dataloader:
            calibration_result = val_result
        else:
            _, calibration_result = inference(best_model, calibration_loader)

        test_scores_gdn, normal_scores_gdn = get_full_err_scores(
            test_result, calibration_result)

        # ------------------------------------------------------------
        # 残差生成器消融：把预测换成纯时间/重构预测器（AR-Ridge / PCA / LSTM /
        # persistence）。只替换 "预测" 这一步，L1/L2 与阈值逻辑完全不动。
        # 对齐检查用主流程自己的 ground truth 做逐帧比对，不一致直接报错。
        # ------------------------------------------------------------
        residual_source = self.env_config.get('residual_source', 'gdn')
        alt_pred = None
        if residual_source != 'gdn':
            from tail.alt_predictors import build_alt_predictions
            alt_pred = build_alt_predictions(
                self.X_train, self.X_test,
                win=window,
                val_ratio=self.train_config.get('val_ratio', 0.2),
                source=residual_source,
                seed=seed,
                device=self.device,
                pca_dim=self.env_config.get('alt_pca_dim', 32),
                lstm_epochs=self.env_config.get('alt_lstm_epochs', 30),
                X_calibration=(
                    self.X_normal_calibration
                    if self.normal_calibration_dataloader is not None
                    else None
                ),
                calibration_frames=(
                    self.normal_calibration_frames
                    if self.normal_calibration_dataloader is not None
                    else None
                ),
            )
            streams = [('test', test_result), ('val', val_result)]
            if self.normal_calibration_dataloader is not None:
                streams.append(('calibration', calibration_result))
            for _split, _triple in streams:
                _pred, _true = alt_pred[_split]
                _ref = np.asarray(_triple[1], dtype=np.float64)
                if _true.shape != _ref.shape:
                    raise SystemExit(
                        f"ERROR: 残差源对齐失败 {_split}: {_true.shape} vs {_ref.shape}")
                if not np.allclose(_true, _ref, rtol=1e-4, atol=1e-6):
                    raise SystemExit(f"ERROR: 残差源 {_split} 段 ground truth 与主流程不一致")
                _triple[0] = _pred.tolist()
            test_scores_gdn, normal_scores_gdn = get_full_err_scores(
                test_result, calibration_result)
            print(f"\n[Residual source] {residual_source}: 预测已替换，L0 分数已按新残差重算")
        record['residual_source'] = residual_source

        # ---- seed-specific anchor operating point（不再全局写死）----
        anchor = derive_anchor_operating_point(
            normal_scores_gdn,
            hist_percentile=self.env_config.get('anchor_percentile', 99.0),
            fpr_floor=self.env_config.get('anchor_fpr_floor', 0.001),
            fpr_ceil=self.env_config.get('anchor_fpr_ceil', 0.99),
        )
        historical_thr = anchor['historical_thr']
        gdn_cal_frame_full = anchor['gdn_normal_frame']
        anchor_fpr = anchor['anchor_fpr']
        anchor_q = anchor['anchor_q']
        target_fpr = float(self.env_config.get('target_fpr', 0.01))
        target_q = 1.0 - target_fpr

        gdn_test_frame_full = np.max(test_scores_gdn, axis=0)

        print("\n" + "=" * 90)
        print(f"[Anchor] seed={seed}  hr={hr_tag}  checkpoint={os.path.basename(model_save_path)}")
        print("=" * 90)
        print(f"  normal GDN feature score shape      : "
              f"{np.asarray(normal_scores_gdn).shape} (n_feature x T_val)")
        print(f"  historical_thr = pooled P99        : {historical_thr:.6f}")
        print(f"  gdn_normal_frame raw FPR           : {anchor['raw_fpr']:.4%}")
        print(f"  anchor_fpr (clip [{anchor['fpr_floor']:.3f}, {anchor['fpr_ceil']:.3f}]) "
              f": {anchor_fpr:.4%}   clip_active={anchor['clip_active']}")
        print(f"  anchor_q = 1 - anchor_fpr          : {anchor_q:.6f} ({anchor_q:.4%})")
        print(f"  primary target FPR                 : {target_fpr:.4%} "
              f"(q={target_q:.6f})")
        norm_frame_stats = describe_scores('gdn_normal_frame', gdn_cal_frame_full, indent='  ')

        L0_test_aligned = gdn_test_frame_full[res_win:]
        L0_cal_frame = gdn_cal_frame_full[res_win:]
        L0_labels = self.y_test[start_idx:]

        record['anchor'] = {
            'historical_thr': historical_thr,
            'raw_fpr': anchor['raw_fpr'],
            'anchor_fpr': anchor_fpr,
            'anchor_q': anchor_q,
            'clip_active': anchor['clip_active'],
            'n_val_frames': anchor['n_val_frames'],
            'target_fpr': target_fpr,
            'target_q': target_q,
            'calibration_source': self.normal_calibration_info['source'],
            'n_features': anchor['n_features'],
            'gdn_normal_frame_stats': norm_frame_stats,
        }
        record['calibration']['n_scored_frames'] = int(anchor['n_val_frames'])
        record['calibration']['target_fpr'] = target_fpr
        record['calibration']['target_q'] = target_q
        record['calibration']['internal_validation_windows'] = int(
            len(self.val_dataloader.dataset))

        # ============================================================
        # 2. 残差 + Global Calibration + Ladder
        # ============================================================
        print("\n[Residual] Extracting...")
        _, train_result = inference(best_model, self.train_dataloader)
        _, val_result_res = inference(best_model, self.val_dataloader)

        if alt_pred is not None:
            _tr_true = np.asarray(train_result[1], dtype=np.float64)
            if alt_pred['train'][1].shape != _tr_true.shape:
                raise SystemExit(
                    f"ERROR: 残差源对齐失败 train: "
                    f"{alt_pred['train'][1].shape} vs {_tr_true.shape}")
            _tr_ref = np.asarray(train_result[1][:alt_pred['train'][1].shape[0]],
                                 dtype=np.float64)
            if not np.allclose(alt_pred['train'][1], _tr_ref, rtol=1e-4, atol=1e-6):
                raise SystemExit("ERROR: 残差源 train 段 ground truth 与主流程不一致")
            train_residual = np.abs(alt_pred['train'][0] - alt_pred['train'][1])
            val_residual = np.abs(alt_pred['val'][0] - alt_pred['val'][1])
            test_residual = np.abs(alt_pred['test'][0] - alt_pred['test'][1])
            cal_residual = np.abs(
                alt_pred['calibration'][0] - alt_pred['calibration'][1])
        else:
            train_residual = np.abs(np.array(train_result[1]) - np.array(train_result[0]))
            val_residual = np.abs(np.array(val_result_res[1]) - np.array(val_result_res[0]))
            test_residual = np.abs(np.array(test_result[1]) - np.array(test_result[0]))
            cal_residual = np.abs(
                np.array(calibration_result[1]) - np.array(calibration_result[0]))

        train_channels = split_channels(train_residual, num_channels=4)
        val_channels = split_channels(val_residual, num_channels=4)
        test_channels = split_channels(test_residual, num_channels=4)
        cal_channels = split_channels(cal_residual, num_channels=4)

        print(f"  train residual: {train_residual.shape}")
        print(f"  val   residual: {val_residual.shape}")
        print(f"  cal   residual: {cal_residual.shape}")
        print(f"  test  residual: {test_residual.shape}")
        _n_feat = train_residual.shape[1]
        print(f"  [shape check] train/val/test 均应为 [T, n_bus x 4]，当前 n_bus x 4 = {_n_feat} "
              f"(= {_n_feat // 4} bus x 4 channel)，三者列数一致: "
              f"{train_residual.shape[1] == val_residual.shape[1] == test_residual.shape[1]}")

        record['residual_shapes'] = {
            'train': list(train_residual.shape),
            'val': list(val_residual.shape),
            'calibration': list(cal_residual.shape),
            'test': list(test_residual.shape),
        }

        # raw（未归一化）逐帧平均绝对残差：判断 val 段与 test 段分布是否可比。
        # 纯诊断项，不参与任何分数与阈值计算。
        def _raw_frame_stats(res):
            per_frame = np.asarray(res, dtype=np.float64).mean(axis=1)
            return {
                'min': float(np.min(per_frame)),
                'p50': float(np.percentile(per_frame, 50)),
                'p90': float(np.percentile(per_frame, 90)),
                'p99': float(np.percentile(per_frame, 99)),
                'max': float(np.max(per_frame)),
                'mean': float(np.mean(per_frame)),
            }

        record['raw_residual_frame_stats'] = {
            'train': _raw_frame_stats(train_residual),
            'val': _raw_frame_stats(val_residual),
            'calibration': _raw_frame_stats(cal_residual),
            'test': _raw_frame_stats(test_residual),
        }
        print("  [raw |err| per-frame, 未归一化]")
        for _name, _st in record['raw_residual_frame_stats'].items():
            print(f"    {_name:<6s} mean={_st['mean']:.6f} P50={_st['p50']:.6f} "
                  f"P90={_st['p90']:.6f} P99={_st['p99']:.6f} max={_st['max']:.6f}")

        # 泄漏约束：global_weights 只从 train_channels（当前 seed 的 normal training
        # residual）估计；不接触 validation attack，也不接触 test labels（§6）。
        # outer_seed 显式传入，保证 AE 初始化随外层 seed 变化（§5）。
        global_weights = global_calibrate(
            train_channels, self.device,
            K=10, cal_ratio=0.2, node_num=train_channels[0].shape[1],
            outer_seed=ae_seed,
            degenerate_iqr=self.env_config.get('degenerate_iqr', 1e-2),
            hidden_dim=self.env_config.get('ae_hidden', 32),
            bottleneck_dim=self.env_config.get('ae_bottleneck', 8),
        )
        record['global_weights'] = [float(w) for w in np.asarray(global_weights).ravel()]

        print("\n[Ladder] Evaluating...")
        (_, _,
         val_L1_pc, val_L2_pc,
         test_L1_pc, test_L2_pc,
         test_loc_node_err, test_loc_node_err_all, val_loc_node_err_all) = eval_ladder(
            train_channels, cal_channels, test_channels,
            global_weights, self.device,
            num_channels=4, node_num=train_channels[0].shape[1],
            tail_k=3, alpha=0.5,
            localization_channel=2,     # P 通道
            outer_seed=ae_seed,
            degenerate_iqr=self.env_config.get('degenerate_iqr', 1e-2),
            hidden_dim=self.env_config.get('ae_hidden', 32),
            bottleneck_dim=self.env_config.get('ae_bottleneck', 8),
        )

        L1_test_series = (test_L1_pc @ global_weights)[res_win:]
        L1_cal_frame = val_L1_pc @ global_weights
        L2_test_series = (test_L2_pc @ global_weights)[res_win:]
        L2_cal_frame = val_L2_pc @ global_weights

        # ============================================================
        # 严格时间对齐（§12）：L0/L1/L2 test frame 与 label 必须等长，
        # 长度不一致直接 ERROR，绝不静默 min() 截断。
        # ============================================================
        series_lengths = {
            'L0_test': int(len(L0_test_aligned)),
            'L1_test': int(len(L1_test_series)),
            'L2_test': int(len(L2_test_series)),
            'labels': int(len(L0_labels)),
            'L0_cal': int(len(L0_cal_frame)),
            'L1_cal': int(len(L1_cal_frame)),
            'L2_cal': int(len(L2_cal_frame)),
        }
        print("\n[Alignment] " + "  ".join(f"{k}={v}" for k, v in series_lengths.items()))
        if len({series_lengths['L0_test'], series_lengths['L1_test'],
                series_lengths['L2_test'], series_lengths['labels']}) != 1:
            raise RuntimeError(
                "ERROR: 时间对齐失败，L0/L1/L2 test frame score 与 label 长度不一致: "
                f"{series_lengths}\n"
                "       请检查 TimeDataset(slide_win/slide_stride)、res_win 与 y_test 切片的对应关系。"
            )

        labels_aligned = L0_labels
        record['alignment'] = series_lengths

        # ------------------------------------------------------------
        # 落盘原始分数序列（.npz）：用于离线比较不同的 operating point 定义，
        # 避免"换个阈值就要重跑模型"。只存分数与标签，不存任何中间张量。
        # ------------------------------------------------------------
        if self.env_config.get('dump_scores', True):
            score_dir = Path(self.env_config.get('results_dir', './results'))
            score_dir.mkdir(parents=True, exist_ok=True)
            tag = self.env_config.get('run_tag', '')
            npz_path = score_dir / f'tail_eval_{tag}{hr_tag}_seed{seed}.npz'
            np.savez_compressed(
                npz_path,
                # Historical keys remain for downstream compatibility. They now
                # contain external normal-calibration scores, not internal val.
                L0_val=L0_cal_frame,
                L1_val=L1_cal_frame,
                L2_val=L2_cal_frame,
                L0_cal=L0_cal_frame,
                L1_cal=L1_cal_frame,
                L2_cal=L2_cal_frame,
                L0_test=L0_test_aligned,
                L1_test=L1_test_series,
                L2_test=L2_test_series,
                # 分通道序列（已与 test label 对齐），用于离线做通道消融：
                # 单通道 / 等权 / 可靠性加权都可以从这 4 列直接算出来。
                L1_val_pc=val_L1_pc,
                L1_test_pc=test_L1_pc[res_win:],
                L2_val_pc=val_L2_pc,
                L2_test_pc=test_L2_pc[res_win:],
                # 各通道的节点级重构误差 [C, T, N]（与 test label 对齐），
                # 用于尺度不变统计量的横向比较与 EVT 零分布检验。
                loc_node_err_all=test_loc_node_err_all[:, res_win:, :],
                loc_node_err_all_val=val_loc_node_err_all,
                labels=labels_aligned,
                global_weights=np.asarray(global_weights, dtype=np.float64),
                historical_thr=historical_thr,
                anchor_q=anchor_q,
                anchor_fpr=anchor_fpr,
                target_fpr=np.asarray(target_fpr, dtype=np.float64),
                calibration_source=np.asarray(
                    self.normal_calibration_info['source']),
                calibration_n_frames=np.asarray(
                    self.normal_calibration_info.get('n_frames', 0),
                    dtype=np.int64),
                seed=seed,
                hr=hr_tag,
                permute=np.asarray(
                    [self.permute_info['type']] if self.permute_info else ['none']),
            )
            print(f"[Saved] {npz_path.resolve()}")

        # ============================================================
        # 3. 检测评估
        # ============================================================
        def eval_at_normal_calibration(test_series, cal_series, labels, name):
            """
            统一 operating point：tau = quantile(val_frame_score, anchor_q_seed)。
            阈值数值 L0/L1/L2 可以不同，但正常样本上的分位点相同。
            """
            labels_arr = np.asarray(labels)
            test_arr = np.asarray(test_series).ravel()
            cal_arr = np.asarray(cal_series).ravel()
            auc = roc_auc_score(labels_arr, test_arr)
            thr, calibration_fpr = target_fpr_threshold(cal_arr, target_fpr)
            pred = (test_arr > thr).astype(int)

            print(f"\n  [{name}] operating point / distribution diagnostics")
            cal_stats = describe_scores('cal_frame ', cal_arr, indent='    ')
            print(f"    tau = quantile(cal_frame, target_fpr={target_fpr:.4%}) "
                  f"= {thr:.6f}")
            print(f"    calibration FPR = {calibration_fpr:.4%} "
                  f"over {len(cal_arr)} frames")
            test_stats = describe_scores('test_frame', test_arr, indent='    ')

            n_attack = int(np.sum(labels_arr == 1))
            n_pred_pos = int(np.sum(pred == 1))
            print(f"    n_test={len(test_arr)}  n_attack={n_attack} "
                  f"({n_attack / max(len(test_arr), 1):.4%})  n_pred_pos={n_pred_pos} "
                  f"({n_pred_pos / max(len(test_arr), 1):.4%})")
            if n_pred_pos == len(test_arr):
                print("    [WARN] 全部 test 帧被判为异常 (all-positive collapse)，"
                      "请检查 val/test 分数分布是否错位")

            return {
                "name": name,
                "AUC": float(auc),
                "AUC-PR": float(_ap(labels_arr, test_arr)),
                "thr": float(thr),
                "target_fpr": float(target_fpr),
                "calibration_fpr": float(calibration_fpr),
                "n_calibration": int(len(cal_arr)),
                "prec": float(_prec(labels_arr, pred, zero_division=0)),
                "rec": float(_rec(labels_arr, pred, zero_division=0)),
                "f1": float(_f1(labels_arr, pred, zero_division=0)),
                "n_test": int(len(test_arr)),
                "n_attack": n_attack,
                "n_pred_pos": n_pred_pos,
                "all_positive": bool(n_pred_pos == len(test_arr)),
                "cal_frame_stats": cal_stats,
                "test_frame_stats": test_stats,
            }

        pred_hist = (L0_test_aligned > historical_thr).astype(int)
        L0_hist = {
            "name": "L0-historical",
            "AUC": float(roc_auc_score(L0_labels, L0_test_aligned)),
            "AUC-PR": float(_ap(L0_labels, L0_test_aligned)),
            "thr": float(historical_thr),
            "prec": float(_prec(L0_labels, pred_hist, zero_division=0)),
            "rec": float(_rec(L0_labels, pred_hist, zero_division=0)),
            "f1": float(_f1(L0_labels, pred_hist, zero_division=0)),
            "n_test": int(len(L0_test_aligned)),
            "n_attack": int(np.sum(np.asarray(L0_labels) == 1)),
            "n_pred_pos": int(np.sum(pred_hist == 1)),
        }
        print(f"\n  [{L0_hist['name']}] 原始协议: thr = pooled P99 = {historical_thr:.6f}, "
              f"n_pred_pos={L0_hist['n_pred_pos']}/{L0_hist['n_test']}")
        L0_anch = eval_at_normal_calibration(
            L0_test_aligned, L0_cal_frame, L0_labels, "L0: GDN-T")
        L1_m = eval_at_normal_calibration(
            L1_test_series, L1_cal_frame, labels_aligned, "L1: +Mag")
        L2_m = eval_at_normal_calibration(
            L2_test_series, L2_cal_frame, labels_aligned, "L2: +Tail")

        record['results'] = {
            'L0_historical': L0_hist,
            'L0_anchored': L0_anch,
            'L1_anchored': L1_m,
            'L2_anchored': L2_m,
            'L0_normal_calibrated': L0_anch,
            'L1_normal_calibrated': L1_m,
            'L2_normal_calibrated': L2_m,
        }
        record['operating_point'] = {
            'policy': 'external normal calibration at target FPR',
            'target_fpr': float(target_fpr),
            'calibration_source': self.normal_calibration_info['source'],
            'calibration_frames': int(
                self.normal_calibration_info.get('n_frames', 0)),
            'scored_calibration_frames': int(
                self.normal_calibration_info.get('n_scored_frames', 0)),
        }
        # AUC-PR 现算并存进 JSON：npz 逐窗中间产物是可丢弃的，这个标量不是。
        # 只记三个 anchored 层级，与 tools/ablation_summary.py 的口径一致。
        record['auc_pr'] = {
            level: record['results'][level]['AUC-PR']
            for level in ('L0_anchored', 'L1_anchored', 'L2_anchored')
        }

        # ============================================================
        # 4. 输出检测表
        # ============================================================
        path = self.env_config.get('data_path', '')
        print("\n" + "=" * 90)
        print(f"Ladder Results ({path})")
        print(f"评估窗口: time index >= {start_idx}  (window={window}, res_win={res_win})")
        print(f"Operating Point: anchor_q = {anchor_q:.4%}  "
              f"(≈ {anchor_fpr:.2%} frame-level FPR)")
        print("=" * 90)

        print("\n[Table A: Historical L0 — 复现原 GDN-T 协议]")
        print(f"  {'Method':<18s} {'AUC':>8s} {'Thr':>10s} "
              f"{'Prec':>8s} {'Rec':>8s} {'F1':>8s}")
        print(f"  {L0_hist['name']:<18s} "
              f"{L0_hist['AUC']:>8.4f} {L0_hist['thr']:>10.6f} "
              f"{L0_hist['prec']:>8.4f} {L0_hist['rec']:>8.4f} {L0_hist['f1']:>8.4f}")

        print(f"\n[Table B: Historical-anchored Ladder — 主结果]")
        print(f"  {'Method':<18s} {'AUC':>8s} {'Thr':>10s} "
              f"{'Prec':>8s} {'Rec':>8s} {'F1':>8s}")
        for m in [L0_anch, L1_m, L2_m]:
            print(f"  {m['name']:<18s} "
                  f"{m['AUC']:>8.4f} {m['thr']:>10.6f} "
                  f"{m['prec']:>8.4f} {m['rec']:>8.4f} {m['f1']:>8.4f}")

        print(f"\n[Table B Δ (vs L0-anchored)]")
        for m in [L1_m, L2_m]:
            print(f"  {m['name']:<18s} "
                  f"ΔAUC={m['AUC'] - L0_anch['AUC']:+.4f}  "
                  f"ΔF1={m['f1'] - L0_anch['f1']:+.4f}  "
                  f"ΔRec={m['rec'] - L0_anch['rec']:+.4f}")

        # ============================================================
        # 5. Tail Localization (P 通道)
        # ============================================================
        print("\n" + "=" * 90)
        print("Tail Localization on P-channel (基于 Tail AE 的节点级重构误差)")
        print("=" * 90)

        loc_aligned = test_loc_node_err[res_win:]      # [T_test - window, n_bus]
        if len(loc_aligned) != len(labels_aligned):
            raise RuntimeError(
                "ERROR: 定位分支时间对齐失败: "
                f"loc_node_err={len(loc_aligned)}  vs  labels={len(labels_aligned)}"
            )
        labels_loc = labels_aligned
        record['localization_alignment'] = {
            'loc_node_err': int(len(loc_aligned)),
            'labels': int(len(labels_loc)),
            'start_idx': int(start_idx),
            'global_frame_start': int(start_idx),
            'global_frame_end': int(start_idx + len(labels_loc) - 1),
        }

        events_path = Path(data_path) / 'events.csv'
        events = []
        truth_map = None
        if events_path.is_file():
            events = read_events(events_path, n_bus=loc_aligned.shape[1])
            events, truth_map = validate_against_labels(
                events, labels_loc, start_idx, n_bus=loc_aligned.shape[1])
            record['attack_truth'] = {
                'source': str(events_path.resolve()),
                'mode': 'events_csv_frame_aligned',
                'n_events': int(len(events)),
                'n_attack_frames': int(sum(event['length'] for event in events)),
                'events': events,
            }
        else:
            fallback = [
                int(n) for n in (self.env_config.get('attack_nodes') or [])
            ]
            if fallback:
                attack_indices = np.flatnonzero(labels_loc == 1)
                truth_map = np.full(
                    (len(labels_loc), loc_aligned.shape[1]), -1, dtype=np.int32)
                truth_map[attack_indices[:, None], np.asarray(fallback)[None, :]] = 0
                events = [{
                    'event_id': 0,
                    'start': int(start_idx + attack_indices[0]),
                    'end': int(start_idx + attack_indices[-1]),
                    'length': int(labels_loc.sum()),
                    'buses': fallback,
                    'severity': None,
                    'delta_norm': None,
                    'test_start': int(attack_indices[0]),
                    'test_end': int(attack_indices[-1]),
                }]
            record['attack_truth'] = {
                'source': 'explicit -attack_nodes' if fallback else None,
                'mode': 'fixed_vector_fallback' if fallback else 'unavailable',
                'n_events': int(len(events)),
                'n_attack_frames': int(labels_loc.sum()),
                'events': events,
            }
            print(f"[WARN] No events.csv under {data_path}; "
                  + ("using explicit -attack_nodes fallback."
                     if fallback else "ground-truth localization unavailable."))

        normal_mask = labels_loc == 0
        attack_mask = labels_loc == 1

        # ---- 攻击期 top-1 节点频次 ----
        top1_attack = []
        for i in range(len(loc_aligned)):
            if attack_mask[i]:
                top1 = int(np.argmax(loc_aligned[i]))
                top1_attack.append(top1)

        if len(top1_attack) == 0:
            print("无攻击样本，跳过定位评估。")
        else:
            counter = Counter(top1_attack)
            print(f"\n攻击期 top-1 节点频次 (top-10):")
            for node, cnt in counter.most_common(10):
                print(f"  BUS{node:>3d}: {cnt:>3d}")

            inferred = [n for n, _ in counter.most_common(3)]
            print(f"\n推断攻击节点 (top-1 频次前 3): {inferred}")

            # ---- 与 ground truth 对比 ----
            true_nodes = sorted({
                int(bus) for event in events for bus in event['buses']
            }) if events else []
            print(f"Ground truth 攻击节点: {true_nodes}")

            def topk_hits(errors, mask, k, nodes):
                sub = errors[mask]
                hits = np.zeros(len(sub), dtype=int)
                for i in range(len(sub)):
                    topk = np.argsort(-sub[i])[:k]
                    hits[i] = len(set(topk.tolist()) & set(nodes))
                return hits

            print(f"\nTop-K hit rate (vs ground truth {true_nodes}):")
            print(f"  {'K':>4s} {'Attack HitRate':>16s} "
                  f"{'Normal HitRate':>16s} {'Attack AvgHits':>16s}")
            loc_record = {'ground_truth_nodes': [int(n) for n in true_nodes],
                          'inferred_nodes': [int(n) for n in inferred],
                          'top1_frequency': {f'BUS{n}': int(c) for n, c in counter.most_common(10)},
                          'topk': {}}
            for k in [1, 3, 5, 10]:
                if attack_mask.sum() > 0 and normal_mask.sum() > 0:
                    h_att = topk_hits(loc_aligned, attack_mask, k, true_nodes)
                    h_norm = topk_hits(loc_aligned, normal_mask, k, true_nodes)
                    print(f"  {k:>4d} {(h_att > 0).mean():>15.2%} "
                          f"{(h_norm > 0).mean():>15.2%} "
                          f"{h_att.mean():>15.2f}")
                    loc_record['topk'][str(k)] = {
                        'attack_hit_rate': float((h_att > 0).mean()),
                        'normal_hit_rate': float((h_norm > 0).mean()),
                        'attack_avg_hits': float(h_att.mean()),
                    }

            def truth_for_frame(frame_idx):
                if truth_map is None:
                    return []
                return sorted({
                    int(bus) for bus, event_id in enumerate(truth_map[frame_idx])
                    if event_id >= 0
                })

            loc_record['ground_truth_nodes'] = union_nodes = sorted({
                int(bus) for event in events for bus in event['buses']
            }) if events else []
            loc_record['ground_truth_by_event'] = [
                {'event_id': int(event['event_id']),
                 'buses': [int(n) for n in event['buses']]}
                for event in events
            ]
            loc_record['frame_topk'] = {}
            loc_record['event_topk'] = {}
            loc_record['event_records'] = []
            attack_indices = np.flatnonzero(attack_mask)
            for k in [1, 3, 5, 10]:
                if len(attack_indices) == 0:
                    continue
                frame_hits = np.asarray([
                    topk_hits(loc_aligned, np.asarray([idx]), k,
                              truth_for_frame(idx))[0]
                    for idx in attack_indices
                ], dtype=int)
                frame_denom = np.asarray([
                    max(len(truth_for_frame(idx)), 1)
                    for idx in attack_indices
                ], dtype=float)
                normal_hits = topk_hits(
                    loc_aligned, normal_mask, k, union_nodes)
                loc_record['frame_topk'][str(k)] = {
                    'attack_hit_rate': float((frame_hits > 0).mean()),
                    'normal_reference_hit_rate': float((normal_hits > 0).mean()),
                    'attack_avg_hits': float(frame_hits.mean()),
                    'node_recall': float((frame_hits / frame_denom).mean()),
                    'n_attack_frames': int(len(frame_hits)),
                }
                loc_record['topk'][str(k)] = {
                    'attack_hit_rate': float((frame_hits > 0).mean()),
                    'normal_hit_rate': float((normal_hits > 0).mean()),
                    'attack_avg_hits': float(frame_hits.mean()),
                    'node_recall': float((frame_hits / frame_denom).mean()),
                }

            for event in events:
                lo, hi = int(event['test_start']), int(event['test_end'])
                event_nodes = [int(n) for n in event['buses']]
                mean_error = loc_aligned[lo:hi + 1].mean(axis=0)
                ranking = np.argsort(-mean_error)
                event_row = {
                    'event_id': int(event['event_id']),
                    'start': int(event['start']),
                    'end': int(event['end']),
                    'test_start': lo,
                    'test_end': hi,
                    'buses': event_nodes,
                    'severity': event.get('severity'),
                    'delta_norm': event.get('delta_norm'),
                    'top1_node': int(ranking[0]),
                    'top1_correct': bool(int(ranking[0]) in event_nodes),
                }
                for k in [1, 3, 5, 10]:
                    hits = len(set(int(n) for n in ranking[:k]) & set(event_nodes))
                    event_row[f'hit_at_{k}'] = bool(hits > 0)
                    event_row[f'node_recall_at_{k}'] = float(
                        hits / max(len(event_nodes), 1))
                loc_record['event_records'].append(event_row)

            if loc_record['event_records']:
                for k in [1, 3, 5, 10]:
                    loc_record['event_topk'][str(k)] = {
                        'event_hit_rate': float(np.mean([
                            row[f'hit_at_{k}']
                            for row in loc_record['event_records']
                        ])),
                        'event_node_recall': float(np.mean([
                            row[f'node_recall_at_{k}']
                            for row in loc_record['event_records']
                        ])),
                        'n_events': int(len(loc_record['event_records'])),
                    }
            print("Event-level localization:")
            for row in loc_record['event_records']:
                print(f"  event={row['event_id']} buses={row['buses']} "
                      f"top1=BUS{row['top1_node']} correct={row['top1_correct']} "
                      f"hit@1={row['hit_at_1']} hit@3={row['hit_at_3']} "
                      f"hit@5={row['hit_at_5']}")
            record['localization'] = loc_record

        print("=" * 90)

        # ============================================================
        # 6. 落盘（供 5-seed 汇总 + regression check 使用）
        # ============================================================
        out_dir = Path(self.env_config.get('results_dir', './results'))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"tail_eval_{self.env_config.get('run_tag', '')}{hr_tag}_seed{seed}.json"
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        print(f"[Saved] {out_path.resolve()}")

    # ================================================================
    # 反向实验（保持不变）
    # ================================================================
    def run_reverse_exp(self):
        print("\n" + "=" * 70)
        print("反向实验模式：用攻击样本训练 GDN-T，测试正常样本")
        print("=" * 70)

        df_raw = self.test_orig_raw
        attack_mask = df_raw['attack'] == 1
        normal_mask = df_raw['attack'] == 0

        drop_cols = ['attack']
        if 'attack_type' in df_raw.columns:
            drop_cols.append('attack_type')

        attack_data = df_raw[attack_mask].drop(columns=drop_cols)
        normal_data = df_raw[normal_mask].drop(columns=drop_cols)

        attack_data = attack_data.sort_index()
        normal_data = normal_data.sort_index()

        attack_train_data = construct_data(attack_data, self.feature_map, labels=0)
        attack_train_dataset = TimeDataset(attack_train_data, self.fc_edge_index, mode='train', config=self.cfg)
        normal_test_data = construct_data(normal_data, self.feature_map, labels=0)
        normal_test_dataset = TimeDataset(normal_test_data, self.fc_edge_index, mode='test', config=self.cfg)

        train_loader, val_loader = self.get_loaders(
            attack_train_dataset,
            self.train_config['seed'],
            self.train_config['batch'],
            self.train_config['val_ratio']
        )
        test_loader = DataLoader(
            normal_test_dataset,
            batch_size=self.train_config['batch'],
            shuffle=False,
            num_workers=0
        )

        model_save_path = self.get_save_path()[0]
        print("训练 GDN-T（使用攻击样本）...")
        self.train_log = train(
            self.model,
            model_save_path,
            config=self.train_config,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            feature_map=self.feature_map,
            test_dataloader=test_loader,
            test_dataset=None,
            train_dataset=None,
            dataset_name=self.dataset_name
        )
        print("训练完成。")

        self.model.load_state_dict(torch.load(model_save_path, map_location=self.device))
        best_model = self.model.to(self.device)
        best_model.eval()

        _, val_result = inference(best_model, val_loader)
        _, test_result = inference(best_model, test_loader)

        test_scores, normal_scores = get_full_err_scores(test_result, val_result)
        gdn_scores_test = np.max(test_scores, axis=0)
        val_scores = np.max(normal_scores, axis=0)

        threshold = np.percentile(val_scores, 99.0)
        print(f"验证集 99% 分位数阈值: {threshold:.6f}")

        false_positive_rate = np.mean(gdn_scores_test > threshold)

        print("\n" + "=" * 70)
        print("攻击验证集异常分数统计")
        print("=" * 70)
        print(f"  样本数: {len(val_scores)}")
        print(f"  均值: {np.mean(val_scores):.6f}")
        print(f"  标准差: {np.std(val_scores):.6f}")
        print(f"  最小值: {np.min(val_scores):.6f}")
        print(f"  最大值: {np.max(val_scores):.6f}")
        print(f"  99%分位数: {np.percentile(val_scores, 99):.6f}")

        print("\n" + "=" * 70)
        print("反向实验结果")
        print("=" * 70)
        print(f"正常样本异常分数统计:")
        print(f"  均值: {np.mean(gdn_scores_test):.6f}")
        print(f"  标准差: {np.std(gdn_scores_test):.6f}")
        print(f"  最小值: {np.min(gdn_scores_test):.6f}")
        print(f"  最大值: {np.max(gdn_scores_test):.6f}")
        print(f"  99%分位数: {np.percentile(gdn_scores_test, 99):.6f}")
        print(f"  超过阈值（{threshold:.6f}）的比例: {false_positive_rate:.2%}")
        print("=" * 70)

    def get_loaders(self, train_dataset, seed, batch, val_ratio=0.1):
        dataset_len = int(len(train_dataset))
        train_use_len = int(dataset_len * (1 - val_ratio))
        val_use_len = int(dataset_len * val_ratio)
        indices = torch.arange(dataset_len)

        train_sub_indices = indices[:train_use_len]
        val_sub_indices = indices[train_use_len:train_use_len + val_use_len]

        train_subset = Subset(train_dataset, train_sub_indices)
        val_subset = Subset(train_dataset, val_sub_indices)

        train_dataloader = DataLoader(train_subset, batch_size=batch, shuffle=False)
        val_dataloader = DataLoader(val_subset, batch_size=batch, shuffle=False)

        return train_dataloader, val_dataloader

    def get_save_path(self, feature_name=''):
        dir_path = self.env_config['save_path']
        if self.datestr is None:
            self.datestr = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_name = self.env_config.get('save_model_name', '')
        if model_name:
            if not model_name.endswith('.pt'):
                model_name += '.pt'
            file_name = model_name
        else:
            file_name = f'best_{self.datestr}.pt'
        paths = [f'./pretrained/{dir_path}/{file_name}']
        for path in paths:
            Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
        return paths


def compute_precision(labels, scores, threshold):
    pred = (scores > threshold).astype(int)
    return precision_score(labels, pred, zero_division=0)


def compute_recall(labels, scores, threshold):
    pred = (scores > threshold).astype(int)
    return recall_score(labels, pred, zero_division=0)


def compute_f1(labels, scores, threshold):
    pred = (scores > threshold).astype(int)
    return f1_score(labels, pred, zero_division=0)


def compute_auc(labels, scores):
    return roc_auc_score(labels, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-batch', type=int, default=256)
    parser.add_argument('-grad_accum', type=int, default=1,
                        help="Micro-batches per optimizer step. Keep -batch at the "
                             "protocol value and raise this only when a single "
                             "batch does not fit in VRAM: the gradients of the "
                             "accumulated group equal the gradients of one "
                             "(-batch * -grad_accum) batch. 1 keeps the original "
                             "single-batch loop unchanged.")
    parser.add_argument('-epoch', type=int, default=30)
    parser.add_argument('-slide_win', type=int, default=5)
    parser.add_argument('-dim', type=int, default=64)
    parser.add_argument('-embedding_dim', type=int, default=None)
    parser.add_argument('-slide_stride', type=int, default=1)
    parser.add_argument('-save_path_pattern', type=str, default='ieee118')
    parser.add_argument('-save_model_name', type=str, default='',
                        help='指定 checkpoint 文件名（如 best_seed7.pt）。留空则用时间戳命名。')
    parser.add_argument('-dataset', type=str, default='ieee118')
    parser.add_argument('-device', type=str, default='cuda')
    parser.add_argument('-random_seed', type=int, default=5)
    parser.add_argument('-comment', type=str, default='')
    parser.add_argument('-out_layer_num', type=int, default=1)
    parser.add_argument('-out_layer_inter_dim', type=int, default=128)
    parser.add_argument('-decay', type=float, default=0)
    parser.add_argument('-val_ratio', type=float, default=0.2)
    parser.add_argument('-topk', type=int, default=5)
    parser.add_argument('-report', type=str, default='val')
    parser.add_argument('-load_model_path', type=str, default='')
    parser.add_argument('-checkpoint_seed', type=int, default=-1,
                        help='显式声明 checkpoint 对应的 seed（文件名为 best_seed{N}.pt 时可省略；'
                             '必须与 -random_seed 一致，否则直接报错退出）')
    parser.add_argument('-anchor_percentile', type=float, default=99.0,
                        help='historical threshold 的分位数（原始 GDN-T 协议 = 99.0，不要改）')
    parser.add_argument('-anchor_fpr_floor', type=float, default=0.001)
    parser.add_argument('-anchor_fpr_ceil', type=float, default=0.99,
                        help='anchor FPR 的截断上限。旧默认 0.5 会把 4/5 个 seed 的 operating '
                             'point 静默钉死在中位数；默认改为 0.99')
    parser.add_argument('-dump_scores', type=int, default=1,
                        help='1=把 L0/L1/L2 的 val/test 分数序列落盘为 results/*.npz（默认开）')
    parser.add_argument(
        '-normal_calibration_path', type=str, default='',
        help='External normal-only calibration CSV. It is used only to '
             'select the operating threshold, never for fitting or model selection.')
    parser.add_argument(
        '-normal_calibration_blocks', type=str, default='',
        help='Optional blocks.json for the external calibration CSV. '
             'Defaults to blocks.json beside the CSV.')
    parser.add_argument(
        '-target_fpr', type=float, default=0.01,
        help='Target normal-frame false-positive rate for threshold calibration.')
    parser.add_argument('-ae_seed', type=int, default=-1,
                        help='residual-AE 的初始化 seed（默认 -1 = 跟随 -random_seed）。'
                             '用于把"AE 初始化"这一随机源的方差单独测出来：'
                             '同一个 checkpoint + 不同 -ae_seed = 只变 AE 初始化')
    parser.add_argument('-results_dir', type=str, default='./results',
                        help='结果落盘目录（默认 ./results）。负向对照建议用单独目录。')
    parser.add_argument('-run_tag', type=str, default='',
                        help='结果文件名前缀标签，例如 negctl_full_')
    parser.add_argument('-degenerate_iqr', type=float, default=1e-2,
                        help='训练集中近似恒定的母线在稳健归一化时的 IQR 下限。'
                             '1e-2=历史行为（会把死列的噪声放大 20-100 倍）；'
                             '设成 1e6 等效于把无信息的死列归零，用于验证 V/Q 通道是否被死列污染')
    parser.add_argument('-ae_hidden', type=int, default=32,
                        help='残差 AE 的隐藏层维度（架构消融用）。'
                             '默认 32 = 历史实现；设 0 表示去掉隐藏层（单层线性瓶颈）')
    parser.add_argument('-ae_bottleneck', type=int, default=8,
                        help='残差 AE 的瓶颈维度（架构消融用）。默认 8 = 历史实现')
    parser.add_argument('-data_path', type=str, default='')
    parser.add_argument(
        '-attack_nodes', type=int, nargs='+', default=[],
        help='Explicit fallback truth only when events.csv is unavailable.')
    parser.add_argument('-eval_mode', type=str, default='paper', choices=['paper', 'deploy'])
    parser.add_argument('-reverse_exp', type=bool, default=False)
    parser.add_argument('-graph_mode', type=str, default='learned', choices=['learned', 'physical', 'none'])
    parser.add_argument('-graph_structure', type=str, default='fc',
                        choices=['fc', 'topology'],
                        help="Which edge set '-graph_mode physical' consumes: "
                             "'fc' = fully connected (data/ieee118/list.txt), "
                             "'topology' = physical IEEE bus topology "
                             "(data/<dataset>/topology_edges.json).")
    parser.add_argument('-norm_type', type=str, default='layer', choices=['batch', 'layer'])
    parser.add_argument('-no_embedding', action='store_true', default=False)
    parser.add_argument('-use_physical_embedding', action='store_true', default=False)
    parser.add_argument('-use_dynamic_embedding', action='store_true', default=False)
    parser.add_argument('-use_state_cond_embedding', action='store_true', default=False)
    parser.add_argument('-state_stable_lambda', type=float, default=0.0)
    parser.add_argument('-use_film_modulation', action='store_true', default=False)
    parser.add_argument('-use_embedding_similarity', action='store_true', default=False)
    parser.add_argument('-embedding_similarity_lambda', type=float, default=0.0)
    parser.add_argument('-permute_embedding', action='store_true', default=False)
    parser.add_argument('-permute_type', type=str, default='full', choices=['full', 'bus', 'feature'])
    parser.add_argument('-use_hierarchical_embedding', action='store_true', default=False)
    parser.add_argument('-embedding_mode', type=str, default='original',
                        choices=['original', 'normalize', 'magnitude', 'sign'])
    parser.add_argument('-use_residual_modulation', action='store_true', default=False)
    parser.add_argument('-use_conditioned_scorer', action='store_true', default=False)
    parser.add_argument('-use_tail', action='store_true', default=False)
    parser.add_argument('-residual_source', type=str, default='gdn',
                        choices=['gdn', 'persistence', 'ar_ridge', 'pca', 'lstm'],
                        help='残差生成器消融：把预测残差的来源从 GDN-T 换成纯时间/重构预测器，'
                             '下游分通道、残差 AE、w*、尾部集中度与阈值逻辑完全不变。'
                             '默认 gdn = 主流程。')
    parser.add_argument('-alt_pca_dim', type=int, default=32,
                        help='-residual_source pca 时的主成分数')
    parser.add_argument('-alt_lstm_epochs', type=int, default=30,
                        help='-residual_source lstm 时的训练轮数')

    args = parser.parse_args()

    seed = args.random_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.cuda.empty_cache()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    train_config = {
        'batch': args.batch,
        'grad_accum': args.grad_accum,
        'epoch': args.epoch,
        'slide_win': args.slide_win,
        'dim': args.dim,
        'embedding_dim': args.embedding_dim,
        'slide_stride': args.slide_stride,
        'comment': args.comment,
        'seed': seed,
        'out_layer_num': args.out_layer_num,
        'out_layer_inter_dim': args.out_layer_inter_dim,
        'decay': args.decay,
        'val_ratio': args.val_ratio,
        'topk': args.topk,
        'state_stable_lambda': args.state_stable_lambda,
        'embedding_similarity_lambda': args.embedding_similarity_lambda
    }
    env_config = {
        'save_path': args.save_path_pattern,
        'save_model_name': args.save_model_name,
        'dataset': args.dataset,
        'report': args.report,
        'device': args.device,
        'load_model_path': args.load_model_path,
        'checkpoint_seed': args.checkpoint_seed,
        'anchor_percentile': args.anchor_percentile,
        'anchor_fpr_floor': args.anchor_fpr_floor,
        'anchor_fpr_ceil': args.anchor_fpr_ceil,
        'normal_calibration_path': args.normal_calibration_path,
        'normal_calibration_blocks': args.normal_calibration_blocks,
        'target_fpr': args.target_fpr,
        'dump_scores': bool(args.dump_scores),
        'ae_seed': args.ae_seed,
        'results_dir': args.results_dir,
        'run_tag': args.run_tag,
        'degenerate_iqr': args.degenerate_iqr,
        'ae_hidden': args.ae_hidden,
        'ae_bottleneck': args.ae_bottleneck,
        'data_path': args.data_path,
        'eval_mode': args.eval_mode,
        'attack_nodes': args.attack_nodes,
        'reverse_exp': args.reverse_exp,
        'graph_mode': args.graph_mode,
        'graph_structure': args.graph_structure,
        'norm_type': args.norm_type,
        'no_embedding': args.no_embedding,
        'use_physical_embedding': args.use_physical_embedding,
        'use_dynamic_embedding': args.use_dynamic_embedding,
        'use_state_cond_embedding': args.use_state_cond_embedding,
        'use_film_modulation': args.use_film_modulation,
        'use_embedding_similarity': args.use_embedding_similarity,
        'permute_embedding': args.permute_embedding,
        'permute_type': args.permute_type,
        'use_hierarchical_embedding': args.use_hierarchical_embedding,
        'embedding_mode': args.embedding_mode,
        'use_residual_modulation': args.use_residual_modulation,
        'use_conditioned_scorer': args.use_conditioned_scorer,
        'use_tail': args.use_tail,
        'residual_source': args.residual_source,
        'alt_pca_dim': args.alt_pca_dim,
        'alt_lstm_epochs': args.alt_lstm_epochs
    }
    main = Main(train_config, env_config)
    main.run()
