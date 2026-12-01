# Curated result snapshots

This directory contains the processed evidence released with the LRTC-GDN
manuscript. Generated experiment output remains ignored by default; the two
snapshots below are explicitly released so that the reported efficiency and
inspection-budget values can be audited without rerunning the models.

| Directory | Content |
| --- | --- |
| `efficiency_20261201/` | Forward cost, five-seed backbone training cost, and five-seed tail calibration/evaluation cost. |
| `inspection_value_20261201/` | Physical-event-level candidate coverage, complete recovery, and inspection workload from P-channel localisation. |

The raw JSON and CSV files preserve the original measurements, including
machine-specific provenance paths where applicable. Summary claims and their
limits are documented in each directory's `README.md`.

## Reproduction

Forward-cost benchmark:

```bash
python tools/benchmark_inference_efficiency.py --device cuda:0
```

Five-seed backbone training benchmark:

```bash
python tools/run_training_cost_benchmark.py \
  --python python \
  --data-root data/ieee118/hr \
  --device cuda:0
```

Five-seed full tail-evaluation benchmark:

```bash
python tools/benchmark_full_tail_eval_cost.py \
  --python python \
  --data-root data/ieee118/hr \
  --checkpoint-dir pretrained/ieee118 \
  --device cuda:0
```

Inspection-budget analysis requires the raw localisation NPZ files from the
`single101` and `multievent` protocols and their event records:

```bash
python tools/evaluate_inspection_value.py \
  --result-root results/supplement_localization_attack_20261025 \
  --single101-truth-root data/ieee118/single101 \
  --multievent-truth-root data/ieee118/multievent
```

## Interpretation boundaries

- The `0.409 ms` value is GDN-T forward time per five-frame window, not
  end-to-end detection latency.
- Training time covers the 30-epoch graph-free backbone only.
- The tail-evaluation cost includes residual extraction, channel-wise
  calibration AEs, scoring, and localisation.
- Any-hit@k means at least one attacked bus is present; it is not complete
  recovery of every attacked bus.
- The ten seeds are repeated runs of the same physical event and are not ten
  independent events.
