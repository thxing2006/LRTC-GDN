# -*- coding: utf-8 -*-
"""
5-seed x HR 批量评估驱动 + FINAL 汇总

用法示例
--------
# 1) 只跑一个 case 做回归确认（seed=5, HR20）
python tools/run_5seed_eval.py --seeds 5 --hrs 20

# 2) 跑 seed=1~5 的 HR20（单列）
python tools/run_5seed_eval.py --seeds 1 2 3 4 5 --hrs 20

# 3) 全量 5 seed x HR10~HR50
python tools/run_5seed_eval.py

# 4) 不重跑，只用已有 results/*.json 重新打印汇总
python tools/run_5seed_eval.py --summarize-only

设计约束
--------
* 每个 (seed, HR) 都用 **同一个** seed 的 checkpoint：best_seed{N}.pt，
  并把 -checkpoint_seed N 一并传给 main.py，让 main.py 自己再做一次硬校验。
* 只跑 evaluation（-use_tail），不重新训练 GDN-T。
* 结果 JSON 由 main.py 落盘到 ./results/tail_eval_{HR}_seed{N}.json。
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


METHODS = [
    ('L0-historical', 'L0_historical'),
    ('L0-anchored', 'L0_anchored'),
    ('L1-anchored', 'L1_anchored'),
    ('L2-anchored', 'L2_anchored'),
]

METRICS = ['AUC', 'prec', 'rec', 'f1']
METRIC_TITLES = {'AUC': 'AUC', 'prec': 'Precision', 'rec': 'Recall', 'f1': 'F1'}


def build_command(args, seed, hr):
    checkpoint = f'./pretrained/{args.save_path_pattern}/best_seed{seed}.pt'
    data_path = str(Path(args.data_root) / f'HR{hr}')
    cmd = [
        args.python, 'main.py',
        '-dataset', args.dataset,
        '-data_path', data_path,
        '-save_path_pattern', args.save_path_pattern,
        '-slide_stride', '1',
        '-slide_win', str(args.slide_win),
        '-batch', str(args.batch),
        '-epoch', '30',
        '-comment', 'msl',
        '-random_seed', str(seed),
        '-decay', '0',
        '-dim', '64',
        '-out_layer_num', '1',
        '-out_layer_inter_dim', '128',
        '-val_ratio', '0.2',
        '-report', 'val',
        '-topk', '5',
        '-device', args.device,
        '-graph_mode', args.graph_mode,
        '-graph_structure', args.graph_structure,
        '-use_tail',
        '-load_model_path', checkpoint,
        '-checkpoint_seed', str(seed),
        '-results_dir', args.results_dir,
        '-run_tag', args.run_tag,
    ]
    if args.residual_source != 'gdn':
        cmd += ['-residual_source', args.residual_source,
                '-alt_pca_dim', str(args.alt_pca_dim),
                '-alt_lstm_epochs', str(args.alt_lstm_epochs)]
    # 模型结构必须与 checkpoint 对齐：noemb checkpoint 里没有 embedding.weight，
    # 若仍按默认带嵌入建模型，load_state_dict(strict=True) 会直接报错。
    if args.no_embedding or 'noemb' in Path(args.save_path_pattern).name.lower():
        cmd.append('-no_embedding')
    return cmd


def run_one(args, seed, hr):
    cmd = build_command(args, seed, hr)
    print('\n' + '#' * 100)
    print(f'# RUN  seed={seed}  HR{hr}')
    print('# ' + ' '.join(cmd))
    print('#' * 100, flush=True)
    if args.dry_run:
        return 0
    # 控制台可能是 GBK 代码页；强制子进程用 UTF-8 输出，避免中文/符号
    # 触发 UnicodeEncodeError 把评测跑崩（曾导致 npz 已落盘而 json 丢失）。
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    proc = subprocess.run(cmd, cwd=str(args.root), env=env)
    if proc.returncode != 0:
        print(f'!!! seed={seed} HR{hr} 退出码 {proc.returncode}', file=sys.stderr)
    return proc.returncode


def load_records(root, results_dir=None):
    results_dir = Path(results_dir) if results_dir else Path(root) / 'results'
    if not results_dir.is_absolute():
        results_dir = Path(root) / results_dir
    records = {}
    if not results_dir.is_dir():
        return records
    for p in sorted(results_dir.glob('tail_eval_*.json')):
        with open(p, 'r', encoding='utf-8') as f:
            rec = json.load(f)
        records[(int(rec['seed']), str(rec['hr']))] = rec
    return records


def hr_key(hr):
    """results 文件名与 JSON 里的 hr 字段统一为 'HRxx' 形式。"""
    s = str(hr)
    return s if s.upper().startswith('HR') else f'HR{s}'


def _fmt_cell(v):
    return f'{v:6.4f}' if np.isfinite(v) else '   n/a'


def print_summary(records, hrs, seeds):
    print('\n' + '=' * 110)
    print('FINAL 5-SEED SUMMARY  (mean ± std over seeds, per HR)')
    print('=' * 110)

    for metric in METRICS:
        print(f'\n### {METRIC_TITLES[metric]}')
        header = f"{'Method':<16s}" + ''.join(f"|  HR{h:<6d}" for h in hrs) + '|  mean ± std'
        print(header)
        print('-' * len(header))
        for label, key in METHODS:
            row = f'{label:<16s}'
            per_hr_means = []
            for h in hrs:
                vals = [records[(s, hr_key(h))]['results'][key][metric]
                        for s in seeds if (s, hr_key(h)) in records]
                vals = [v for v in vals if v is not None and np.isfinite(v)]
                if vals:
                    row += f"|  {np.mean(vals):.4f}"
                    per_hr_means.append(np.mean(vals))
                else:
                    row += '|    n/a '
            if per_hr_means:
                row += f"|  {np.mean(per_hr_means):.4f} ± {np.std(per_hr_means):.4f}"
            print(row)

    print(f'\n### Localization (Tail AE on P-channel, attack-period)')
    header = f"{'Metric':<16s}" + ''.join(f"|  HR{h:<6d}" for h in hrs) + '|  mean ± std'
    print(header)
    print('-' * len(header))
    for k in ['1', '3', '5', '10']:
        row = f'Top-{k} HitRate  '
        means = []
        for h in hrs:
            vals = []
            for s in seeds:
                rec = records.get((s, hr_key(h)))
                if not rec:
                    continue
                loc = rec.get('localization', {}).get('topk', {}).get(k)
                if loc:
                    vals.append(loc['attack_hit_rate'])
            if vals:
                row += f"|  {np.mean(vals):.4f}"
                means.append(np.mean(vals))
            else:
                row += '|    n/a '
        if means:
            row += f"|  {np.mean(means):.4f} ± {np.std(means):.4f}"
        print(row)

    row = f"{'AvgHits@10':<16s}"
    means = []
    for h in hrs:
        vals = []
        for s in seeds:
            rec = records.get((s, hr_key(h)))
            if not rec:
                continue
            loc = rec.get('localization', {}).get('topk', {}).get('10')
            if loc:
                vals.append(loc['attack_avg_hits'])
        if vals:
            row += f"|  {np.mean(vals):.4f}"
            means.append(np.mean(vals))
        else:
            row += '|    n/a '
    if means:
        row += f"|  {np.mean(means):.4f} ± {np.std(means):.4f}"
    print(row)

    print(f'\n### Per-seed raw results (anchor operating point)')
    header = (f"{'seed':<6s}{'HR':<6s}{'historical_thr':>16s}{'anchor_fpr':>12s}"
              f"{'anchor_q':>10s}{'ckpt_sha8':>12s}")
    print(header)
    print('-' * len(header))
    for h in hrs:
        for s in seeds:
            rec = records.get((s, hr_key(h)))
            if not rec:
                continue
            a = rec['anchor']
            sha = (rec.get('checkpoint_sha256') or '')[:8]
            print(f"{s:<6d}HR{h:<4d}{a['historical_thr']:>16.6f}{a['anchor_fpr']:>12.4%}"
                  f"{a['anchor_q']:>10.4f}{sha:>12s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=str, default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--data-root', type=str,
                    default='data/ieee118/hr')
    ap.add_argument('--dataset', type=str, default='ieee118',
                    help='Feature-map identifier under data/: ieee118 or ieee57.')
    ap.add_argument('--python', type=str, default=sys.executable)
    ap.add_argument('--save-path-pattern', type=str, default='ieee118')
    ap.add_argument('--graph-mode', type=str, default='none',
                    choices=['none', 'learned', 'physical'],
                    help='图结构消融：none=仅自环（主线），learned/physical 需配 '
                         '--save-path-pattern ieee118_learned / ieee118_fc / '
                         'ieee118_topology')
    ap.add_argument('--residual-source', type=str, default='gdn',
                    choices=['gdn', 'persistence', 'ar_ridge', 'pca', 'lstm'],
                    help='残差来源消融：gdn=主线 GDN-T，其余为替代预测器')
    ap.add_argument('--no-embedding', action='store_true', default=False,
                    help='嵌入调制消融：等价于 main.py 的 -no_embedding。'
                         '--save-path-pattern 含 noemb 时自动开启（保证模型结构与 checkpoint 匹配）。')
    ap.add_argument('--alt-pca-dim', type=int, default=32)
    ap.add_argument('--alt-lstm-epochs', type=int, default=30)
    ap.add_argument('--slide-win', type=int, default=5)
    ap.add_argument('--batch', type=int, default=256,
                    help='batch size used inside main.py for the evaluation pass. '
                         'Lower it on a small GPU (the fully connected graph at '
                         '472 nodes OOMs on 8 GB above ~32); it must stay '
                         'consistent with the batch the checkpoint was trained at.')
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    ap.add_argument('--hrs', type=int, nargs='+', default=[10, 20, 30, 40, 50])
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--summarize-only', action='store_true')
    ap.add_argument('--stop-on-error', action='store_true')
    ap.add_argument('--results-dir', type=str, default='./results')
    ap.add_argument('--graph-structure', type=str, default='fc',
                    choices=['fc', 'topology'],
                    help="Only used when --graph-mode physical: 'fc' = fully "
                         "connected control, 'topology' = physical IEEE bus graph.")
    ap.add_argument('--run-tag', type=str, default='')
    args = ap.parse_args()

    if not args.summarize_only:
        for seed in args.seeds:
            for hr in args.hrs:
                rc = run_one(args, seed, hr)
                if rc != 0 and args.stop_on_error:
                    sys.exit(rc)

    records = load_records(args.root, args.results_dir)
    if not records:
        print('没有找到 results/*.json，跳过汇总。')
        return
    print_summary(records, sorted(args.hrs), sorted(args.seeds))


if __name__ == '__main__':
    main()
