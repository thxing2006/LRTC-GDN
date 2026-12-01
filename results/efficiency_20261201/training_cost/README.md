# GDN-T backbone training cost

The benchmark invokes the canonical graph-free GDN-T training command for seeds 1-5, with 30 epochs, batch 256, and five-frame windows.

## Environment

* Python: 3.10.20
* Executable: `D:\ANACONDA\envs\gdn_new\python.exe`
* GPU: NVIDIA GeForce RTX 4060 Laptop GPU
* OS: Windows-10-10.0.26200-SP0

## Command template

```text
D:\ANACONDA\envs\gdn_new\python.exe main.py -data_path D:\Topology\ATTACK\Load_Redistribution\HR\HR50 -save_path_pattern ele_eff_main -save_model_name best_seed1.pt -slide_stride 1 -slide_win 5 -batch 256 -grad_accum 1 -epoch 30 -comment msl -random_seed 1 -decay 0 -dim 64 -out_layer_num 1 -out_layer_inter_dim 128 -val_ratio 0.2 -report val -topk 5 -device cuda:0 -graph_mode none -graph_structure fc
```

## Per-seed cost

| Seed | Wall time (s) | sec/epoch | Exit | Checkpoint bytes | Checkpoint SHA256 |
|---:|---:|---:|---:|---:|---|
| 1 | 48.08 | 1.603 | 0 | 129259 | `6dd717cfb1de1a2569935ea228961daeda9a5d57c20174eeb3865dc640a7b046` |
| 2 | 40.65 | 1.355 | 0 | 129259 | `35318e1df723bc463088304d243c3e5bf17f1cf08f81c986ab7f29d4d901aec1` |
| 3 | 40.61 | 1.354 | 0 | 129259 | `3ff9694d2b272ae0371b9087c96bec2647974c6e9295af7369869beaf45509e4` |
| 4 | 40.68 | 1.356 | 0 | 129259 | `97142020027493dc1578c40f613ad097ad74ed5e9205b0985b45b42a311ea52f` |
| 5 | 40.74 | 1.358 | 0 | 129259 | `77b5458ee43ec9d2e3038a0b0dc5dc1a8205759b542eec97f9c2e05352556344` |

Mean wall time: 42.15 s; sample SD: 3.32 s; range: 40.61-48.08 s.

## Claim boundaries

* This measures GDN-T backbone training only.
* Residual-channel AE training, calibration, scoring, and localisation are excluded.
* Times are from one laptop GPU and are intended for computational-cost comparison, not a deployment performance guarantee.
* The newly trained checkpoints are isolated under `pretrained/ele_eff_main/` and do not overwrite the paper checkpoints.
