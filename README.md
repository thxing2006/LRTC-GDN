# LRTC-GDN

Reference implementation and evaluation data for **LRTC-GDN**
(Local-Residual and Tail-Concentration Enhanced Graph Deviation Network),
used to detect and localize AC-consistent load redistribution attacks in
power systems.

LRTC-GDN constructs a node-level temporal residual field from voltage
magnitude, voltage angle, active power, and reactive power. Its graph-free
temporal residual backbone is the GDN-T predictor. The complete detector adds
residual-magnitude reliability fusion and a tail-concentration score, then
uses the active-power residual channel for attack-bus localization.

## Method levels

| Name | Manuscript meaning |
| --- | --- |
| GDN-T | Graph-free temporal residual backbone |
| L0 | Maximum node residual from the GDN-T backbone |
| L1 | Four-channel residual-magnitude reliability fusion |
| L2 | L1 plus tail-concentration scoring; complete **LRTC-GDN** |

Training and threshold calibration use normal-validation data only. The test
data and test labels are never used for fitting, model selection, or threshold
selection.

## Repository layout

| Path | Description |
| --- | --- |
| `main.py` | Training, evaluation, and tail-aware scoring entry point. |
| `location.py` | Node-level localization utilities. |
| `event_truth.py` | Event-level ground-truth validation. |
| `datasets/`, `models/`, `train/`, `inference/`, `evaluate/` | Data, model, training, and evaluation modules. |
| `graph_layer/`, `tail/`, `util/` | Graph operations, residual-field scoring, and shared utilities. |
| `tools/` | Seed training, batch evaluation, baselines, and result summaries. |
| `data/ieee118/` | IEEE 118 metadata, five HR cases, and the Single101 set. |
| `data/ieee57/` | IEEE 57 metadata and five manuscript HR cases. |
| `pretrained/` | Ten released seeds for IEEE 118 and IEEE 57. |

## Included datasets

All measurement files, labels, event records, and preprocessing scalers used
by the manuscript protocol are included in this repository.

| Dataset | Path | Attack levels | Frames per case | Channels | Test positives |
| --- | --- | --- | ---: | ---: | ---: |
| IEEE 118 | `data/ieee118/hr/` | HR10, HR20, HR30, HR40, HR50 | 1,000 train / 1,000 test | 472 | 101 |
| IEEE 118 Single101 | `data/ieee118/single101/` | `file0`, `file1`, `file2` | 1,000 train / 1,000 test | 472 | 101 per file |
| IEEE 57 | `data/ieee57/hr/` | HR10, HR15, HR20, HR30, HR50 | 1,000 train / 1,000 test | 228 | 101 |

Each Single101 file contains one physical event with 101 attack frames. The
manuscript evaluates these three physical events over ten seeds, producing
30 correlated runs. The main evaluation stream excludes the initial
ten-frame alignment interval, so metrics use 990 test frames; 101 positive
frames correspond to approximately 10.20% prevalence.

See [data/README.md](data/README.md) for directory details and split semantics.

## Environment

The reference environment uses Python 3.10, PyTorch, and PyTorch Geometric.
Install the PyTorch build for the local CPU or CUDA version first, then install
the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Data format

Each HR case contains:

```text
HRxx/
├── train.csv
├── test.csv
├── list.txt               # IEEE 118 HR cases
├── scaler/                # IEEE 57 HR cases
├── scaler_118/            # IEEE 118 Single101 cases
└── system-tagged arrays   # released alongside their parent case
```

`train.csv` and `test.csv` contain four measurement columns per bus in the
order listed by `data/ieee118/list.txt` or `data/ieee57/list.txt`:

```text
Bus0_V, Bus0_Angle, Bus0_P, Bus0_Q, ...
```

`test.csv` also contains the binary `attack` label. Single101 event windows use
the following `events.csv` fields:

```text
event_id,start,end,length,buses,severity,delta_norm
```

The `buses` field is a list such as `[81, 20, 2]`.

## Training

Train one IEEE 118 seed with the graph-free GDN-T backbone:

```bash
python main.py \
  -dataset ieee118 \
  -data_path data/ieee118/hr/HR50 \
  -device cuda:0 \
  -save_path_pattern ieee118 \
  -save_model_name best_seed1.pt \
  -random_seed 1 \
  -graph_mode none
```

Train multiple seeds:

```bash
python tools/train_gdn_t_seeds.py \
  --dataset ieee118 \
  --python python \
  --data-root data/ieee118/hr \
  --seeds 1 2 3 4 5 6 7 8 9 10 \
  --graph-mode none
```

For IEEE 57, use `--dataset ieee57`, `--data-root data/ieee57/hr`, and
`--save-path-pattern ieee57`.

## Evaluation

Evaluate one released IEEE 118 checkpoint with the complete LRTC-GDN detector:

```bash
python main.py \
  -dataset ieee118 \
  -data_path data/ieee118/hr/HR10 \
  -device cuda:0 \
  -graph_mode none \
  -load_model_path pretrained/ieee118/best_seed1.pt \
  -checkpoint_seed 1 \
  -random_seed 1 \
  -use_tail
```

Batch evaluation over the five IEEE 118 attack levels:

```bash
python tools/run_5seed_eval.py \
  --dataset ieee118 \
  --python python \
  --data-root data/ieee118/hr \
  --save-path-pattern ieee118 \
  --graph-mode none \
  --seeds 1 2 3 4 5 \
  --hrs 10 20 30 40 50
```

IEEE 57:

```bash
python tools/run_5seed_eval.py \
  --dataset ieee57 \
  --data-root data/ieee57/hr \
  --save-path-pattern ieee57 \
  --graph-mode none \
  --seeds 1 2 3 4 5 \
  --hrs 10 15 20 30 50
```

Single101 event:

```bash
python main.py \
  -dataset ieee118 \
  -data_path data/ieee118/single101/file0 \
  -device cuda:0 \
  -graph_mode none \
  -load_model_path pretrained/ieee118/best_seed1.pt \
  -checkpoint_seed 1 \
  -random_seed 1 \
  -use_tail
```

Results are written to `results/` by default.

## Baseline and summary utilities

The default baseline data root is the included IEEE 118 HR directory:

```bash
python tools/baseline_unified.py --help
python tools/deep_baselines.py --help
python tools/ablation_summary.py --help
python tools/make_baseline_table.py --help
```
