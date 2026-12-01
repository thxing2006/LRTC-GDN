# Inspection-budget value from P-channel localisation

This analysis reuses the P-channel node reconstruction residual. For each physical event it averages the residual over the event window, ranks all 118 buses, and reports candidate-set coverage. The ten seeds are repeated measurements of the same physical event.

## Main results

| k | Any-hit@k | Complete@k | Node recall@k | Mean buses checked | Mean workload reduction |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.4429 ([0.2857, 0.6048]) | 0.0000 ([0.0000, 0.0000]) | 0.1476 ([0.0952, 0.2016]) | 11.80 | 90.0% |
| 3 | 0.9905 ([0.9762, 1.0000]) | 0.1429 ([0.0381, 0.2667]) | 0.6714 ([0.6175, 0.7286]) | 11.80 | 90.0% |
| 5 | 1.0000 ([1.0000, 1.0000]) | 0.6048 ([0.4381, 0.7762]) | 0.8540 ([0.7905, 0.9175]) | 11.80 | 90.0% |
| 10 | 1.0000 ([1.0000, 1.0000]) | 0.7857 ([0.6238, 0.9192]) | 0.9270 ([0.8762, 0.9730]) | 11.80 | 90.0% |
| 20 | 1.0000 ([1.0000, 1.0000]) | 0.8524 ([0.7238, 0.9571]) | 0.9508 ([0.9095, 0.9873]) | 11.80 | 90.0% |

## Random-ranking reference

| k | Random Any-hit@k | Random Complete@k | Random node recall@k |
|---:|---:|---:|---:|
| 1 | 0.0254 | 0.0000 | 0.0085 |
| 3 | 0.0750 | 0.0000 | 0.0254 |
| 5 | 0.1228 | 0.0000 | 0.0424 |
| 10 | 0.2351 | 0.0004 | 0.0847 |
| 20 | 0.4302 | 0.0043 | 0.1695 |

## Physical events

* seed runs: 1050 rows = 210 physical-event/seed combinations x 5 k values
* physical events: 21
* combined physical events: 21
* multievent: 18 physical events
* single101: 3 physical events

## Claim boundaries

* Any-hit@k means at least one true attacked bus is covered; it is not complete localisation.
* Seeds are repeated runs, not independent events. Confidence intervals bootstrap physical events.
* Workload reduction is the reduction in the number of buses needing inspection to cover the true attacked buses in this retrospective evaluation.
* The result does not establish automatic remediation, real-grid deployment, or a false-alarm guarantee.
