# -*- coding: utf-8 -*-
"""
消融实验汇总器：把变体结果目录与主线 results/ablation/baseline 逐 (seed, HR) 配对比较。

为什么必须逐配对而不是各算各的均值：
  * seed 之间差异很大（AUC-PR 的 seed 间标准差与消融效应同量级）；
  * 只有同一 seed、同一 HR 的成对差才能把"模型差异"从"随机种子差异"里剥出来。

用法：
    python tools/ablation_summary.py --variant graph_learned=./results/ablation/graph_learned
    python tools/ablation_summary.py --variant noemb=./results/ablation/noemb \\
        --variant persistence=./results/ablation/resid_persistence --seeds 1 2 3 --hrs 10 20 30

AUC-PR 优先读取每个 JSON 顶层的 `auc_pr`；仅历史文件缺少该字段时
才从同名 *.npz 现算。旧固定真值/重复切片产生的定位列已撤下，
定位统一由事件对齐脚本单独报告。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from scipy import stats


LEVELS = ['L0_historical', 'L0_anchored', 'L1_anchored', 'L2_anchored']


def load_dir(directory):
    """返回 {(seed, HR): record}；同时尽量读入 npz 里的分数序列。"""
    directory = Path(directory)
    out = {}
    for p in sorted(directory.glob('tail_eval_*.json')):
        with open(p, 'r', encoding='utf-8') as f:
            rec = json.load(f)
        key = (int(rec['seed']), str(rec['hr']))
        npz_path = p.with_suffix('.npz')
        if npz_path.is_file():
            with np.load(npz_path) as z:
                labels = np.asarray(z['labels']).ravel()
                for name, arr in (('L0_anchored', z['L0_test']),
                                  ('L1_anchored', z['L1_test']),
                                  ('L2_anchored', z['L2_test'])):
                    # JSON 里已经有 AUC-PR 就用它；只有缺字段（旧结果）才回落到 npz。
                    rec.setdefault('auc_pr', {}).setdefault(
                        name, float(average_precision_score(
                            labels, np.asarray(arr).ravel())))
        out[key] = rec
    return out


def metric_of(rec, level, metric):
    if metric == 'AUC-PR':
        value = rec.get('auc_pr', {}).get(level)
        if value is None:
            value = rec.get('results', {}).get(level, {}).get(metric)
        return value
    return rec.get('results', {}).get(level, {}).get(metric)


def paired(base, var, level, metric, keys):
    """返回 (base 均值, var 均值, var-base 的成对均值 ± 成对标准差, n)。"""
    b, v = [], []
    for k in keys:
        if k in base and k in var:
            mb, mv = metric_of(base[k], level, metric), metric_of(var[k], level, metric)
            if mb is None or mv is None:
                continue
            if not (np.isfinite(mb) and np.isfinite(mv)):
                continue
            b.append(mb)
            v.append(mv)
    if not b:
        return None
    d = np.asarray(v) - np.asarray(b)
    return (float(np.mean(b)), float(np.mean(v)), float(np.mean(d)),
            float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, len(d))


def clustered(base, var, level, metric, keys, seeds):
    """按 seed 聚类的配对比较：同一 seed 先跨 HR 取均值 -> 单位＝独立 seed。

    返回 (Δ均值, Δstd(seed), 配对 t, 双侧 p, Cohen's d_z, n_seed, 逐 seed Δ)。
    """
    per_seed, seed_ids = [], []
    for s in seeds:
        ds = []
        for k in keys:
            if k[0] != s or k not in base or k not in var:
                continue
            mb, mv = metric_of(base[k], level, metric), metric_of(var[k], level, metric)
            if mb is None or mv is None:
                continue
            if not (np.isfinite(mb) and np.isfinite(mv)):
                continue
            ds.append(mv - mb)
        if ds:
            per_seed.append(float(np.mean(ds)))
            seed_ids.append(s)
    if len(per_seed) < 2:
        return None
    a = np.asarray(per_seed)
    sd = float(np.std(a, ddof=1))
    t, p = stats.ttest_1samp(a, 0.0)
    dz = float(np.mean(a) / sd) if sd > 0 else 0.0
    return (float(np.mean(a)), sd, float(t), float(p), dz, len(a), seed_ids, per_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', type=str, default='./results/ablation/baseline')
    ap.add_argument('--variant', action='append', required=True,
                    metavar='NAME=DIR', help='可重复；NAME 只用于打印')
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    ap.add_argument('--hrs', type=int, nargs='+', default=[10, 20, 30, 40, 50])
    args = ap.parse_args()

    base = load_dir(args.baseline)
    keys = [(s, f'HR{h}') for h in args.hrs for s in args.seeds]
    keys = [k for k in keys if k in base]
    if not keys:
        raise SystemExit(f'baseline 目录 {args.baseline} 里没有匹配的 (seed, HR)')

    print(f'baseline: {args.baseline}   成对样本: {len(keys)} 个 (seed, HR) 组合')
    print('差值定义: 变体 - 主线（正=变体更好）\n')

    for spec in args.variant:
        name, _, directory = spec.partition('=')
        var = load_dir(directory)
        print('=' * 96)
        print(f'变体 {name}  <-  {directory}   可用记录 {len(var)}')
        print('=' * 96)
        header = f"{'level':<14s}{'metric':<10s}{'主线':>9s}{'变体':>9s}{'Δ成对均值':>12s}{'Δstd':>9s}{'n':>5s}"
        print(header)
        print('-' * len(header))
        for level in LEVELS:
            for metric in ('AUC', 'AUC-PR', 'f1'):
                r = paired(base, var, level, metric, keys)
                if r is None:
                    continue
                label = 'ROC-AUC' if metric == 'AUC' else metric
                print(f'{level:<14s}{label:<10s}{r[0]:>9.4f}{r[1]:>9.4f}'
                      f'{r[2]:>+12.4f}{r[3]:>9.4f}{r[4]:>5d}')
        print()
        print('按 seed 聚类（同 seed 跨 HR 先取均值，单位＝独立 seed；H0: Δ=0）')
        header = (f"{'level':<14s}{'metric':<10s}{'Δ均值':>9s}{'Δstd':>9s}"
                  f"{'t':>8s}{'p':>10s}{'d_z':>7s}{'n':>4s}   逐 seed Δ")
        print(header)
        print('-' * len(header))
        for level in LEVELS:
            for metric in ('AUC-PR', 'f1'):
                r = clustered(base, var, level, metric, keys, args.seeds)
                if r is None:
                    continue
                print(f'{level:<14s}{metric:<10s}{r[0]:>+9.4f}{r[1]:>9.4f}'
                      f'{r[2]:>8.2f}{r[3]:>10.4g}{r[4]:>+7.2f}{r[5]:>4d}   '
                      + '  '.join(f's{i}{d:+.3f}' for i, d in zip(r[6], r[7])))
        print()


if __name__ == '__main__':
    main()
