# Forward inference efficiency

Forward-only GDN-T measurement with five-frame windows and 472 feature nodes (118 buses x V/theta/P/Q). Each timed call is synchronized before and after. Graph/index caches are warmed before measurement.

## Environment

* Python: 3.10.20
* PyTorch: 1.13.1+cu117
* CUDA runtime: 11.7
* GPU: NVIDIA GeForce RTX 4060 Laptop GPU
* OS: Windows-10-10.0.26200-SP0

## Parameter count

| Module | Parameters |
|---|---:|
| GDN-T with node embedding | 31,169 |
| Node embedding | 30,208 |
| Four channel AEs | 33,016 |
| Detection/residual modules combined | 64,185 |

## Timing

| Configuration | Batch | Status | ms/window mean | ms/window P95 | windows/s | peak reserved MiB |
|---|---:|---|---:|---:|---:|---:|
| graph_free | 1 | ok | 0.4092 | 0.7410 | 2443.5 | 22.0 |
| graph_free | 256 | ok | 0.0379 | 0.0443 | 26418.2 | 202.0 |
| fully_connected | 1 | ok | 6.9367 | 7.5912 | 144.2 | 310.0 |
| fully_connected | 256 | oom | - | - | - | 15748.0 |
| physical_topology | 1 | ok | 1.1881 | 1.6720 | 841.7 | 22.0 |
| physical_topology | 256 | ok | 0.2304 | 0.2366 | 4339.5 | 3038.0 |

Process peak working set after all benchmarks: 13313.7 MiB.

## Claim boundaries

* This is GDN-T forward time only, not end-to-end scoring, calibration, event aggregation, or localisation.
* Fully connected and topology rows are controls trained under their own graph configurations.
* Batch-256 OOM, if present, is reported as a hardware constraint rather than replaced by an estimate.
* The timing is measured on one laptop GPU and does not constitute an industrial real-time guarantee.
