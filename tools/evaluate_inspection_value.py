# -*- coding: utf-8 -*-
"""Evaluate inspection-budget value from existing node-level localisation runs.

The evaluation reuses the P-channel reconstruction residual
(``loc_node_err_all[2]``). For each physical event, the residual is averaged
over the event window, all 118 buses are ranked, and the following quantities
are reported:

* Any-hit@k: at least one true attacked bus appears in the first k candidates.
* Complete@k: all true attacked buses appear in the first k candidates.
* Node recall@k: fraction of true attacked buses recovered at k.
* Minimum inspection set: the smallest k that covers every true attacked bus.

Ten random-seed runs are treated as repeated measurements of one physical
event. Inference is therefore performed at the physical-event level, not at
the seed-run level.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from event_truth import read_events, validate_against_labels  # noqa: E402


K_VALUES = (1, 3, 5, 10, 20)
SEEDS = tuple(range(1, 11))
P_CHANNEL_INDEX = 2
N_BUS = 118
START_IDX = 10


def dataset_specs(args) -> dict:
    """Return input locations for the two localization protocols."""
    return {
        "single101": {
            "result_dir": args.result_root / "single101",
            "truth_root": args.single101_truth_root,
            "npz_prefix": "tail_eval_supp_single",
        },
        "multievent": {
            "result_dir": args.result_root / "multievent",
            "truth_root": args.multievent_truth_root,
            "npz_prefix": "tail_eval_supp_multi",
        },
    }


def rank_buses(scores: np.ndarray) -> np.ndarray:
    """Return bus ids ordered from highest to lowest residual score."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (N_BUS,):
        raise ValueError(f"expected {N_BUS} bus scores, got {scores.shape}")
    scores = np.nan_to_num(
        scores,
        nan=-np.inf,
        neginf=-np.inf,
        posinf=np.finfo(np.float64).max,
    )
    return np.argsort(-scores, kind="mergesort")


def random_references(k: int, n_attack: int = 3, n_bus: int = N_BUS) -> dict:
    """Analytic random-ranking references for one event."""
    if not 1 <= k <= n_bus:
        raise ValueError(k)
    if not 1 <= n_attack <= n_bus:
        raise ValueError(n_attack)
    any_hit = 1.0 - (
        math.comb(n_bus - n_attack, k) / math.comb(n_bus, k)
        if k <= n_bus - n_attack
        else 0.0
    )
    complete = (
        math.comb(k, n_attack) / math.comb(n_bus, n_attack)
        if k >= n_attack
        else 0.0
    )
    return {
        "random_any_hit": float(any_hit),
        "random_complete": float(complete),
        "random_node_recall": float(k / n_bus),
    }


def bootstrap_ci(values, rng, n_resamples: int = 10000) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return [float("nan"), float("nan")]
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def metric_row(event: dict, ranking: np.ndarray, k: int) -> dict:
    truth = set(int(bus) for bus in event["buses"])
    topk = set(int(bus) for bus in ranking[:k])
    hits = truth & topk
    ranks = {int(bus): int(np.flatnonzero(ranking == bus)[0]) + 1 for bus in truth}
    n_check = max(ranks.values())
    row = {
        "dataset": event["dataset"],
        "file": event["file"],
        "event_id": event["event_id"],
        "seed": event["seed"],
        "k": k,
        "truth_buses": ";".join(str(bus) for bus in event["buses"]),
        "n_truth": len(truth),
        "top1_bus": int(ranking[0]),
        "top1_correct": int(int(ranking[0]) in truth),
        "any_hit": int(bool(hits)),
        "complete": int(len(hits) == len(truth)),
        "node_recall": float(len(hits) / len(truth)),
        "n_check_complete": int(n_check),
        "workload_reduction": float(1.0 - n_check / N_BUS),
        "topk_buses": ";".join(str(int(bus)) for bus in ranking[:k]),
    }
    row.update(random_references(k, n_attack=len(truth)))
    return row


def load_label_template(spec: dict, file_id: int) -> tuple[np.ndarray, list[dict]]:
    prefix = spec["npz_prefix"]
    label_path = spec["result_dir"] / f"{prefix}_file{file_id}_seed1.npz"
    if not label_path.is_file():
        raise FileNotFoundError(label_path)
    with np.load(label_path, allow_pickle=False) as handle:
        labels = np.asarray(handle["labels"], dtype=np.int8)
    events_path = spec["truth_root"] / f"file{file_id}" / "events.csv"
    events = read_events(events_path, n_bus=N_BUS)
    events, _ = validate_against_labels(
        events,
        labels,
        start_idx=START_IDX,
        n_bus=N_BUS,
    )
    return labels, events


def collect_runs(specs) -> tuple[list[dict], list[dict]]:
    seed_rows = []
    event_rows = []
    for dataset_name, spec in specs.items():
        prefix = spec["npz_prefix"]
        for file_id in range(3):
            labels_ref, events = load_label_template(spec, file_id)
            for event in events:
                lo = int(event["test_start"])
                hi = int(event["test_end"])
                event_seed_rows = []
                for seed in SEEDS:
                    npz_path = spec["result_dir"] / f"{prefix}_file{file_id}_seed{seed}.npz"
                    if not npz_path.is_file():
                        raise FileNotFoundError(npz_path)
                    with np.load(npz_path, allow_pickle=False) as handle:
                        labels = np.asarray(handle["labels"], dtype=np.int8)
                        field = np.asarray(handle["loc_node_err_all"], dtype=np.float64)
                    if not np.array_equal(labels, labels_ref):
                        raise ValueError(f"label mismatch in {npz_path}")
                    if field.shape != (4, len(labels), N_BUS):
                        raise ValueError(
                            f"unexpected loc_node_err_all shape in {npz_path}: "
                            f"{field.shape}"
                        )
                    event_scores = field[P_CHANNEL_INDEX, lo : hi + 1, :].mean(axis=0)
                    ranking = rank_buses(event_scores)
                    event_meta = {
                        "dataset": dataset_name,
                        "file": file_id,
                        "event_id": int(event["event_id"]),
                        "buses": sorted(int(bus) for bus in event["buses"]),
                        "seed": seed,
                    }
                    rows = [
                        metric_row(event_meta, ranking, k)
                        for k in K_VALUES
                    ]
                    seed_rows.extend(rows)
                    event_seed_rows.append(rows)

                # Every metric at each k has one row per event and seed.
                for k_index, k in enumerate(K_VALUES):
                    k_rows = [rows[k_index] for rows in event_seed_rows]
                    n_checks = np.asarray(
                        [row["n_check_complete"] for row in k_rows],
                        dtype=np.float64,
                    )
                    event_rows.append({
                        "dataset": dataset_name,
                        "file": file_id,
                        "event_id": int(event["event_id"]),
                        "k": k,
                        "truth_buses": rows[0]["truth_buses"],
                        "n_truth": rows[0]["n_truth"],
                        "n_seeds": len(k_rows),
                        "any_hit_mean": float(np.mean([row["any_hit"] for row in k_rows])),
                        "complete_mean": float(np.mean([row["complete"] for row in k_rows])),
                        "node_recall_mean": float(np.mean([row["node_recall"] for row in k_rows])),
                        "top1_correct_mean": float(np.mean([row["top1_correct"] for row in k_rows])),
                        "n_check_complete_mean": float(n_checks.mean()),
                        "n_check_complete_median": float(np.median(n_checks)),
                        "n_check_complete_p95": float(np.quantile(n_checks, 0.95)),
                        "workload_reduction_mean": float(
                            np.mean([row["workload_reduction"] for row in k_rows])
                        ),
                        "random_any_hit": float(k_rows[0]["random_any_hit"]),
                        "random_complete": float(k_rows[0]["random_complete"]),
                        "random_node_recall": float(k_rows[0]["random_node_recall"]),
                    })
    return seed_rows, event_rows


def summarize_group(rows: list[dict], rng) -> list[dict]:
    summaries = []
    for k in K_VALUES:
        subset = [row for row in rows if row["k"] == k]
        values = {
            "any_hit": np.asarray([row["any_hit_mean"] for row in subset]),
            "complete": np.asarray([row["complete_mean"] for row in subset]),
            "node_recall": np.asarray([row["node_recall_mean"] for row in subset]),
            "n_check_complete": np.asarray(
                [row["n_check_complete_mean"] for row in subset]
            ),
        }
        item = {
            "k": k,
            "n_physical_events": len(subset),
            "any_hit_mean": float(values["any_hit"].mean()),
            "any_hit_sd": float(values["any_hit"].std(ddof=1)) if len(subset) > 1 else 0.0,
            "any_hit_ci95": bootstrap_ci(values["any_hit"], rng),
            "complete_mean": float(values["complete"].mean()),
            "complete_sd": float(values["complete"].std(ddof=1)) if len(subset) > 1 else 0.0,
            "complete_ci95": bootstrap_ci(values["complete"], rng),
            "node_recall_mean": float(values["node_recall"].mean()),
            "node_recall_sd": float(values["node_recall"].std(ddof=1)) if len(subset) > 1 else 0.0,
            "node_recall_ci95": bootstrap_ci(values["node_recall"], rng),
            "n_check_complete_mean": float(values["n_check_complete"].mean()),
            "n_check_complete_median": float(np.median(values["n_check_complete"])),
            "n_check_complete_p95": float(np.quantile(values["n_check_complete"], 0.95)),
            "workload_reduction_from_average_check": float(
                1.0 - values["n_check_complete"].mean() / N_BUS
            ),
            "fixed_budget_workload_reduction": float(1.0 - k / N_BUS),
            "random_any_hit": float(subset[0]["random_any_hit"]),
            "random_complete": float(subset[0]["random_complete"]),
            "random_node_recall": float(subset[0]["random_node_recall"]),
        }
        summaries.append(item)
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def write_markdown(path: Path, summary: dict, event_rows: list[dict], seed_rows: list[dict]) -> None:
    combined = summary["combined"]["by_k"]
    dataset_names = sorted(summary["datasets"])
    lines = [
        "# Inspection-budget value from P-channel localisation",
        "",
        "This analysis reuses the P-channel node reconstruction residual. "
        "For each physical event it averages the residual over the event "
        "window, ranks all 118 buses, and reports candidate-set coverage. "
        "The ten seeds are repeated measurements of the same physical event.",
        "",
        "## Main results",
        "",
        "| k | Any-hit@k | Complete@k | Node recall@k | "
        "Mean buses checked | Mean workload reduction |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for item in combined:
        lines.append(
            f"| {item['k']} | "
            f"{item['any_hit_mean']:.4f} ({fmt_ci(item['any_hit_ci95'])}) | "
            f"{item['complete_mean']:.4f} ({fmt_ci(item['complete_ci95'])}) | "
            f"{item['node_recall_mean']:.4f} ({fmt_ci(item['node_recall_ci95'])}) | "
            f"{item['n_check_complete_mean']:.2f} | "
            f"{100 * item['workload_reduction_from_average_check']:.1f}% |"
        )
    lines.extend([
        "",
        "## Random-ranking reference",
        "",
        "| k | Random Any-hit@k | Random Complete@k | Random node recall@k |",
        "|---:|---:|---:|---:|",
    ])
    for item in combined:
        lines.append(
            f"| {item['k']} | {item['random_any_hit']:.4f} | "
            f"{item['random_complete']:.4f} | {item['random_node_recall']:.4f} |"
        )
    lines.extend([
        "",
        "## Physical events",
        "",
        f"* seed runs: {len(seed_rows)} rows = 210 physical-event/seed combinations x 5 k values",
        f"* physical events: {len(event_rows) // len(K_VALUES)}",
        f"* combined physical events: {summary['combined']['n_physical_events']}",
    ])
    for name in dataset_names:
        lines.append(
            f"* {name}: {summary['datasets'][name]['n_physical_events']} physical events"
        )
    lines.extend([
        "",
        "## Claim boundaries",
        "",
        "* Any-hit@k means at least one true attacked bus is covered; it is not complete localisation.",
        "* Seeds are repeated runs, not independent events. Confidence intervals bootstrap physical events.",
        "* Workload reduction is the reduction in the number of buses needing inspection to cover the true attacked buses in this retrospective evaluation.",
        "* The result does not establish automatic remediation, real-grid deployment, or a false-alarm guarantee.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "results" / "supplement_localization_attack_20261025",
        help="Directory containing the single101 and multievent NPZ result folders.",
    )
    parser.add_argument(
        "--single101-truth-root",
        type=Path,
        default=ROOT / "data" / "ieee118" / "single101",
        help="Directory containing file0--file2 events.csv for the Single101 set.",
    )
    parser.add_argument(
        "--multievent-truth-root",
        type=Path,
        default=ROOT / "data" / "ieee118" / "multievent",
        help="Directory containing file0--file2 events.csv for the multievent set.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "inspection_value_20261201",
        help="Directory for CSV, JSON, and Markdown outputs.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20261201,
        help="Deterministic seed for event-level bootstrap confidence intervals.",
    )
    args = parser.parse_args()

    args.result_root = args.result_root.resolve()
    args.single101_truth_root = args.single101_truth_root.resolve()
    args.multievent_truth_root = args.multievent_truth_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = dataset_specs(args)
    seed_rows, event_rows = collect_runs(specs)

    rng = np.random.default_rng(args.bootstrap_seed)
    combined_by_k = summarize_group(event_rows, rng)
    dataset_summary = {}
    for name in specs:
        subset = [row for row in event_rows if row["dataset"] == name]
        n_events = len({(row["file"], row["event_id"]) for row in subset})
        dataset_summary[name] = {
            "n_physical_events": n_events,
            "by_k": summarize_group(subset, rng),
        }

    summary = {
        "metadata": {
            "p_channel_index": P_CHANNEL_INDEX,
            "n_bus": N_BUS,
            "start_idx": START_IDX,
            "seeds_per_physical_event": list(SEEDS),
            "statistical_unit": "physical event (seed repeats averaged first)",
            "bootstrap_resamples": 10000,
            "bootstrap_seed": args.bootstrap_seed,
            "target_fpr_not_applicable": True,
        },
        "datasets": dataset_summary,
        "combined": {
            "n_physical_events": len(event_rows) // len(K_VALUES),
            "by_k": combined_by_k,
        },
    }

    write_csv(output_dir / "inspection_event_seed_runs.csv", seed_rows)
    write_csv(output_dir / "inspection_physical_events.csv", event_rows)
    combined_csv = []
    for item in combined_by_k:
        combined_csv.append({"scope": "combined", **item})
    for name, item in dataset_summary.items():
        for row in item["by_k"]:
            combined_csv.append({"scope": name, **row})
    write_csv(output_dir / "inspection_summary.csv", combined_csv)
    (output_dir / "inspection_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(output_dir / "README.md", summary, event_rows, seed_rows)

    print(json.dumps(summary["combined"], indent=2))
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
