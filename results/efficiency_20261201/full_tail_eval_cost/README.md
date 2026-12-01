# Full tail-evaluation offline cost

Five graph-free GDN-T seeds are evaluated sequentially through the standard `main.py -use_tail` path. Each run includes residual extraction, channel-wise calibration AEs, scoring, and P-channel localisation. Raw score export is disabled to isolate computation rather than optional disk output.

## Environment

* Python: 3.10.20
* Executable: `D:\ANACONDA\envs\gdn_new\python.exe`
* PyTorch: 1.13.1+cu117
* CUDA: 11.7
* GPU: NVIDIA GeForce RTX 4060 Laptop GPU
* OS: Windows-10-10.0.26200-SP0

## Protocol

* Data: `D:\Topology\ATTACK\Load_Redistribution\HR\HR50`
* Seeds: [1, 2, 3, 4, 5]
* Window: 5 frames
* Checkpoint directory: `D:\RE-GDN-T\pretrained\ele`
* Result directory: `D:\RE-GDN-T\results\efficiency_20261201\full_tail_eval_cost`
* Calibration/evaluation AEs use the same seed as the outer run.

## Per-seed offline cost

| Seed | Wall time (s) | AUC-PR L0 | AUC-PR L1 | AUC-PR L2 | Exit | Timed out |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.70 | 0.9884 | 0.9906 | 0.9914 | 0 | 0 |
| 2 | 17.07 | 0.9558 | 0.9709 | 0.9624 | 0 | 0 |
| 3 | 17.19 | 0.9723 | 0.9917 | 0.9879 | 0 | 0 |
| 4 | 17.23 | 0.9869 | 0.9864 | 0.9841 | 0 | 0 |
| 5 | 17.13 | 0.9607 | 0.9917 | 0.9907 | 0 | 0 |

Mean wall time: 17.26 s; sample SD: 0.25 s; range: 17.07-17.70 s over 5 successful seeds.

## Claim boundaries

* This is offline calibration and evaluation cost, not online inference latency.
* It includes channel-wise AE retraining during calibration; it is not a single end-to-end model-training time.
* The benchmark loads existing GDN-T checkpoints and does not retrain the backbone.
* The timing is from one laptop GPU and is not an industrial real-time guarantee.
* Optional raw-score export is disabled; enabling it would add disk time.
