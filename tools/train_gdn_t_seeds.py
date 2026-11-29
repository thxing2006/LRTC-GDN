# -*- coding: utf-8 -*-
"""
统一重训 GDN-T 的 10 个 seed（默认无图 baseline，可用 --graph-mode 做图消融）

为什么必须统一重训：
  * train.csv 在 HR10~HR50 之间字节完全相同，训练与 HR 无关，可以只训一次；
  * 但 checkpoint 必须来自**同一套命令模板**，否则 seed 间差异里混入了配置差异；
  * 旧的 best_seed5.pt 与 best_20260904_205723.pt 的 SHA256 完全相同，
    说明当时某个 seed 用了旧模型，不能用于正式的 seed 统计。

训练配置（与评估脚本 tools/run_5seed_eval.py 保持一致）：
    -slide_stride 1 -slide_win 5 -batch 256 -grad_accum 1 -epoch 30 -decay 0
    -dim 64 -out_layer_num 1 -out_layer_inter_dim 128 -val_ratio 0.2
    -topk 5 -graph_mode <none|learned|physical>

    Only the fully connected row needs a smaller -batch (222,312 edges, ~0.44 GiB
    per sample of training memory): use --batch 8 --grad-accum 32 so that the
    effective batch stays 256. See docs/图消融_全连接档运行报告_20261016.md.

用法：
    python tools/train_gdn_t_seeds.py                       # 训练 seed 1~10
    python tools/train_gdn_t_seeds.py --seeds 1 2 3         # 只训指定 seed
    python tools/train_gdn_t_seeds.py --graph-mode learned  # 图消融（图-相似度边）
    python tools/train_gdn_t_seeds.py --dry-run
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def build_command(args, seed):
    cmd = [
        args.python, 'main.py',
        '-dataset', args.dataset,
        '-data_path', str(Path(args.data_root) / f'HR{args.train_hr}'),
        '-save_path_pattern', args.save_path_pattern,
        '-save_model_name', f'best_seed{seed}.pt',
        '-slide_stride', '1',
        '-slide_win', str(args.slide_win),
        '-batch', str(args.batch),
        '-grad_accum', str(args.grad_accum),
        '-epoch', str(args.epoch),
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
    ]
    if args.no_embedding:
        cmd.append('-no_embedding')
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=str, default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--data-root', type=str,
                    default='data/ieee118/hr')
    ap.add_argument('--dataset', type=str, default='ieee118',
                    help='Feature-map identifier under data/: ieee118 or ieee57.')
    ap.add_argument('--train-hr', type=int, default=50,
                    help='用哪个 HR 的 train.csv 训练（train.csv 各 HR 完全相同，随便选一个）')
    ap.add_argument('--python', type=str, default=sys.executable)
    ap.add_argument('--save-path-pattern', type=str, default='ieee118')
    ap.add_argument('--slide-win', type=int, default=5)
    ap.add_argument('--batch', type=int, default=256,
                    help='batch size for both training and evaluation inside '
                         'main.py. The canonical/protocol value is 256; lower it '
                         'only when the machine cannot hold 256 (e.g. the 8 GB '
                         'laptop for the fully connected graph). Rows trained at '
                         'different batch sizes are not strictly comparable, so '
                         'record the batch next to any result.')
    ap.add_argument('--epoch', type=int, default=30)
    ap.add_argument('--grad-accum', type=int, default=1,
                    help='Micro-batches per optimizer step (main.py -grad_accum). '
                         'Use it to keep -batch at the protocol value when one '
                         'batch does not fit in VRAM: effective batch = '
                         '-batch * -grad_accum.')
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--graph-mode', type=str, default='none',
                    choices=['none', 'learned', 'physical'],
                    help='图结构消融用。non-none 时默认把 checkpoint 落到 '
                         'pretrained/<pattern>_<mode>/，避免覆盖主表 checkpoint。')
    ap.add_argument('--no-embedding', action='store_true', default=False,
                    help='嵌入调制消融用（等价于 main.py 的 -no_embedding）。'
                         '启用时默认把 checkpoint 落到 pretrained/<pattern>_noemb/。')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(1, 11)))
    ap.add_argument('--graph-structure', type=str, default='fc',
                    choices=['fc', 'topology'],
                    help="Only used when --graph-mode physical: 'fc' = fully "
                         "connected control, 'topology' = physical IEEE bus graph "
                         "(needs data/<dataset>/topology_edges.json).")
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    if args.save_path_pattern == 'ieee118' and (args.graph_mode != 'none' or args.no_embedding):
        if args.graph_mode == 'physical':
            # The two physical rows are different edge sets, so they must not
            # share a checkpoint directory.
            suffix = args.graph_structure
        elif args.graph_mode == 'learned':
            suffix = 'learned'
        else:
            suffix = 'noemb'
        if args.no_embedding and args.graph_mode != 'none':
            suffix = f'{suffix}_noemb'
        args.save_path_pattern = f'ieee118_{suffix}'
        print(f'[guard] non-none graph mode: save_path_pattern -> {args.save_path_pattern}')

    print(f'Training GDN-T (graph_mode={args.graph_mode}, '
          f'no_embedding={args.no_embedding}) for seeds {args.seeds}')
    for seed in args.seeds:
        cmd = build_command(args, seed)
        ckpt = Path(args.root) / 'pretrained' / args.save_path_pattern / f'best_seed{seed}.pt'
        print(f'\n{"=" * 90}\n[{time.strftime("%H:%M:%S")}] seed={seed} -> {ckpt}\n{"=" * 90}', flush=True)
        if args.dry_run:
            print(' '.join(cmd))
            continue
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(args.root)).returncode
        print(f'seed={seed} finished in {time.time() - t0:.1f}s (rc={rc})', flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == '__main__':
    main()
