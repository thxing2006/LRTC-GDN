# Evaluation data

This directory contains the processed datasets used by the LRTC-GDN
manuscript. The files are included to make the reported protocol
reproducible without external path substitution.

## IEEE 118 HR

```text
ieee118/hr/
├── HR10/
├── HR20/
├── HR30/
├── HR40/
└── HR50/
```

Each case has 1,000 training frames and 1,000 test frames. The measurement
space contains 118 buses x 4 channels = 472 columns. The test set contains
101 attacked frames.

## IEEE 118 Single101

```text
ieee118/single101/
├── benchmark_meta.json
├── file0/
├── file1/
└── file2/
```

Each file is one physical event with 101 attacked frames. `events.csv` gives
the frame interval and true attack buses. The ten-seed evaluation over three
physical events yields 30 correlated runs, not 30 independent events.

## IEEE 57 HR

```text
ieee57/hr/
├── HR10/
├── HR15/
├── HR20/
├── HR30/
└── HR50/
```

Each case has 1,000 training frames and 1,000 test frames. The measurement
space contains 57 buses x 4 channels = 228 columns. The test set contains
101 attacked frames.

## Split and calibration rules

- `train.csv` contains normal training data only.
- `test.csv` contains measurements and the frame-level binary `attack` label.
- `scaler/` and `scaler_118/` contain the preprocessing scalers associated
  with the released cases.
- The main pipeline evaluates test frames 10-999, giving 990 scored frames.
- Normal validation data alone determines the detection threshold.
- Test labels are used for scoring only.
