# LRTC-GDN

Reference implementation of the local-residual and tail-concentration
enhanced graph deviation network (LRTC-GDN) for detecting and localizing
AC-consistent load redistribution attacks in power systems.

The method builds a node-level temporal residual field from voltage magnitude,
voltage angle, active power, and reactive power measurements. A residual
autoencoder estimates the residual magnitude, while a tail-concentration score
captures sparse node-level deviations. The two scores are fused for frame-level
detection, and the active-power channel is used for bus localization.

## Repository layout

| Path | Description |
| --- | --- |
| `main.py` | Training, evaluation, and tail-aware scoring entry point. |
| `location.py` | Node-level localization utilities. |
| `event_truth.py` | Validation of event-level ground truth. |
| `datasets/`, `models/`, `train/`, `inference/`, `evaluate/` | Data, model, training, and evaluation modules. |
| `graph_layer/`, `tail/`, `util/` | Graph operations, residual-field scoring, and shared utilities. |
| `tools/` | Seed training, batch evaluation, baseline, and result-summary scripts. |
| `data/` | Bus lists and IEEE network metadata used by the code. |
| `pretrained/` | GDN-T checkpoints for IEEE 118 (`ele`) and IEEE 57 (`ele57`). |

Raw measurement files are not included.

## Environment

The reference environment uses Python 3.10, PyTorch, and PyTorch Geometric.
Install the PyTorch build appropriate for the local CPU or CUDA version first,
then install the remaining packages:

```bash
pip install -r requirements.txt
```

## Data format

Each processed case is a directory containing:

```text
<case>/
├── train.csv
├── test.csv
└── events.csv            # optional when frame labels are sufficient
```

`train.csv` and `test.csv` must contain four measurement columns per bus in the
order listed by `data/<system>/list.txt`:

```text
Bus0_V, Bus0_Angle, Bus0_P, Bus0_Q, ...
```

`test.csv` must also contain an integer `attack` column. An optional
`attack_type` column is ignored by the detector.

When available, `events.csv` uses these columns:

```text
event_id,start,end,length,buses,severity,delta_norm
```

The `buses` field is a list such as `[12, 35, 47]`.

## Training

Train one seed:

```bash
python main.py \
  -dataset ele \
  -data_path /path/to/case \
  -device cuda:0 \
  -save_path_pattern ele \
  -save_model_name best_seed1.pt \
  -random_seed 1 \
  -graph_mode none
```

Train multiple seeds:

```bash
python tools/train_gdn_t_seeds.py \
  --python python \
  --data-root /path/to/load_redistribution_cases \
  --seeds 1 2 3 4 5 \
  --graph-mode none
```

## Evaluation

Run one trained checkpoint through the tail-aware detector:

```bash
python main.py \
  -dataset ele \
  -data_path /path/to/case \
  -device cuda:0 \
  -graph_mode none \
  -load_model_path pretrained/ele/best_seed1.pt \
  -checkpoint_seed 1 \
  -random_seed 1 \
  -use_tail
```

Batch evaluation over seeds and attack intensities:

```bash
python tools/run_5seed_eval.py \
  --python python \
  --data-root /path/to/load_redistribution_cases \
  --save-path-pattern ele \
  --graph-mode none \
  --seeds 1 2 3 4 5 \
  --hrs 10 20 30 40 50
```

Results are written to `results/` by default.

## Baseline and summary utilities

```bash
python tools/baseline_unified.py --help
python tools/deep_baselines.py --help
python tools/ablation_summary.py --help
python tools/make_baseline_table.py --help
```

