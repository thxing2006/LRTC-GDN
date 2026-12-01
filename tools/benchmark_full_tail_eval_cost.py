# -*- coding: utf-8 -*-
"""Measure the offline cost of tail calibration and evaluation for five seeds.

This benchmark invokes the repository's standard ``main.py -use_tail`` path for
seed-1 through seed-5 graph-free GDN-T checkpoints. It records wall-clock time,
exit status, checkpoint provenance, logs, and the resulting evaluation JSON.

Scope is the complete offline tail-evaluation pass: residual extraction,
channel-wise calibration AEs, scoring, and localisation. It is not online
inference latency and should not be added to backbone training time as though
it were part of a single model-training run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "data" / "ieee118" / "hr"
DEFAULT_OUTPUT = ROOT / "results" / "efficiency_20261201" / "full_tail_eval_cost"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_command(args, seed: int) -> list[str]:
    checkpoint = args.checkpoint_dir / f"best_seed{seed}.pt"
    data_path = args.data_root / f"HR{args.hr}"
    return [
        args.python,
        "main.py",
        "-dataset",
        "ieee118",
        "-data_path",
        str(data_path),
        "-use_tail",
        "-load_model_path",
        str(checkpoint),
        "-checkpoint_seed",
        str(seed),
        "-random_seed",
        str(seed),
        "-ae_seed",
        str(seed),
        "-results_dir",
        str(args.output_dir),
        "-run_tag",
        args.run_tag,
        "-dump_scores",
        "0",
        "-device",
        args.device,
        "-graph_mode",
        "none",
        "-graph_structure",
        "fc",
        "-slide_stride",
        "1",
        "-slide_win",
        "5",
        "-batch",
        "256",
        "-grad_accum",
        "1",
        "-dim",
        "64",
        "-out_layer_num",
        "1",
        "-out_layer_inter_dim",
        "128",
        "-val_ratio",
        "0.2",
        "-topk",
        "5",
        "-norm_type",
        "layer",
    ]


def stream_command(
    command: list[str],
    log_path: Path,
    cwd: Path,
    timeout_seconds: int,
) -> tuple[int, float, bool]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    started = time.perf_counter()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if (
                    "[Run] seed=" in line
                    or "[Alignment]" in line
                    or "[Saved]" in line
                    or "Traceback" in line
                    or "ERROR" in line
                    or "Error" in line
                ):
                    print(line.rstrip(), flush=True)
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            return_code = process.wait()
    elapsed = time.perf_counter() - started
    return return_code, elapsed, timed_out


def parse_logged_gdn_seconds(log_path: Path) -> float:
    pattern = re.compile(r"GDN 测试完成，耗时\s+([0-9.]+)\s+秒")
    values = []
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = pattern.search(line)
            if match:
                values.append(float(match.group(1)))
    return float(sum(values))


def load_evaluation_json(path: Path, seed: int) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        record = json.load(handle)
    if int(record.get("seed", -1)) != seed:
        raise ValueError(f"seed mismatch in {path}: {record.get('seed')} != {seed}")
    if record.get("graph_mode") != "none":
        raise ValueError(f"unexpected graph mode in {path}: {record.get('graph_mode')}")
    results = record.get("results", {})
    required = ("L0_anchored", "L1_anchored", "L2_anchored")
    missing = [key for key in required if key not in results]
    if missing:
        raise ValueError(f"missing result rows in {path}: {missing}")
    return record


def extract_metrics(record: dict) -> dict:
    rows = record["results"]
    metrics = {}
    for key, label in (
        ("L0_anchored", "l0"),
        ("L1_anchored", "l1"),
        ("L2_anchored", "l2"),
    ):
        row = rows[key]
        metrics[f"auc_pr_{label}"] = float(row["AUC-PR"])
        metrics[f"roc_auc_{label}"] = float(row["AUC"])
        metrics[f"precision_{label}"] = float(row["prec"])
        metrics[f"recall_{label}"] = float(row["rec"])
        metrics[f"f1_{label}"] = float(row["f1"])
        metrics[f"n_pred_pos_{label}"] = int(row["n_pred_pos"])
    metrics["n_test"] = int(rows["L2_anchored"]["n_test"])
    metrics["n_attack"] = int(rows["L2_anchored"]["n_attack"])
    metrics["n_calibration"] = int(rows["L2_anchored"]["n_calibration"])
    metrics["calibration_fpr_l2"] = float(
        rows["L2_anchored"].get("calibration_fpr", float("nan"))
    )
    return metrics


def summarize(rows: list[dict]) -> dict:
    successful = [
        row for row in rows if row["exit_code"] == 0 and row["evaluation_json_exists"]
    ]
    elapsed = np.asarray(
        [row["elapsed_seconds"] for row in successful],
        dtype=np.float64,
    )
    if elapsed.size:
        summary = {
            "n_success": int(elapsed.size),
            "mean_seconds": float(elapsed.mean()),
            "sd_seconds": float(elapsed.std(ddof=1)) if elapsed.size > 1 else 0.0,
            "median_seconds": float(np.median(elapsed)),
            "min_seconds": float(elapsed.min()),
            "max_seconds": float(elapsed.max()),
        }
    else:
        summary = {
            "n_success": 0,
            "mean_seconds": None,
            "sd_seconds": None,
            "median_seconds": None,
            "min_seconds": None,
            "max_seconds": None,
        }
    for label in ("l0", "l1", "l2"):
        value_key = f"auc_pr_{label}"
        values = np.asarray(
            [row[value_key] for row in successful if row[value_key] is not None],
            dtype=np.float64,
        )
        summary[f"auc_pr_{label}_mean"] = float(values.mean()) if values.size else None
        summary[f"auc_pr_{label}_sd"] = (
            float(values.std(ddof=1)) if values.size > 1 else 0.0 if values.size else None
        )
    return summary


def environment_report() -> dict:
    report = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": "unavailable",
        "cuda": "unavailable",
        "gpu": "unavailable",
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["cuda"] = str(torch.version.cuda)
        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return report


def write_markdown(path: Path, payload: dict) -> None:
    rows = payload["runs"]
    summary = payload["summary"]
    env = payload["environment"]
    lines = [
        "# Full tail-evaluation offline cost",
        "",
        "Five graph-free GDN-T seeds are evaluated sequentially through the "
        "standard `main.py -use_tail` path. Each run includes residual "
        "extraction, channel-wise calibration AEs, scoring, and P-channel "
        "localisation. Raw score export is disabled to isolate computation "
        "rather than optional disk output.",
        "",
        "## Environment",
        "",
        f"* Python: {env['python']}",
        f"* Executable: `{env['executable']}`",
        f"* PyTorch: {env['torch']}",
        f"* CUDA: {env['cuda']}",
        f"* GPU: {env['gpu']}",
        f"* OS: {env['platform']}",
        "",
        "## Protocol",
        "",
        f"* Data: `{payload['protocol']['data_path']}`",
        f"* Seeds: {payload['protocol']['seeds']}",
        f"* Window: {payload['protocol']['slide_win']} frames",
        f"* Checkpoint directory: `{payload['protocol']['checkpoint_dir']}`",
        f"* Result directory: `{payload['protocol']['output_dir']}`",
        "* Calibration/evaluation AEs use the same seed as the outer run.",
        "",
        "## Per-seed offline cost",
        "",
        "| Seed | Wall time (s) | AUC-PR L0 | AUC-PR L1 | AUC-PR L2 | Exit | Timed out |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt(value):
            return "-" if value is None else f"{value:.4f}"

        lines.append(
            f"| {row['seed']} | {row['elapsed_seconds']:.2f} | "
            f"{fmt(row['auc_pr_l0'])} | {fmt(row['auc_pr_l1'])} | "
            f"{fmt(row['auc_pr_l2'])} | {row['exit_code']} | "
            f"{int(row['timed_out'])} |"
        )
    if summary["n_success"]:
        lines.extend([
            "",
            f"Mean wall time: {summary['mean_seconds']:.2f} s; "
            f"sample SD: {summary['sd_seconds']:.2f} s; "
            f"range: {summary['min_seconds']:.2f}-{summary['max_seconds']:.2f} s "
            f"over {summary['n_success']} successful seeds.",
        ])
    else:
        lines.extend(["", "No seed completed successfully."])

    lines.extend([
        "",
        "## Claim boundaries",
        "",
        "* This is offline calibration and evaluation cost, not online inference latency.",
        "* It includes channel-wise AE retraining during calibration; it is not a single end-to-end model-training time.",
        "* The benchmark loads existing GDN-T checkpoints and does not retrain the backbone.",
        "* The timing is from one laptop GPU and is not an industrial real-time guarantee.",
        "* Optional raw-score export is disabled; enabling it would add disk time.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--hr", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "pretrained" / "ieee118",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    parser.add_argument("--run-tag", default="eff_full_")
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()

    args = argparse.Namespace(
        **{
            **vars(args),
            "data_root": args.data_root.resolve(),
            "checkpoint_dir": args.checkpoint_dir.resolve(),
            "output_dir": args.output_dir.resolve(),
        }
    )
    if args.output_dir == (ROOT / "results").resolve():
        raise SystemExit("Refusing to write the benchmark into the main results directory.")
    if not args.run_tag.startswith("eff_full_"):
        raise SystemExit("Use a run tag beginning with 'eff_full_' to avoid collisions.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        checkpoint = args.checkpoint_dir / f"best_seed{seed}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        command = build_command(args, seed)
        log_path = args.output_dir / f"tail_eval_seed{seed}.log"
        eval_path = (
            args.output_dir
            / f"tail_eval_{args.run_tag}HR{args.hr}_seed{seed}.json"
        )
        print(f"[{datetime.now().isoformat(timespec='seconds')}] seed={seed}", flush=True)
        return_code, elapsed, timed_out = stream_command(
            command,
            log_path,
            ROOT,
            args.timeout_seconds,
        )
        exists = eval_path.is_file()
        metrics = {
            f"{name}_{suffix}": None
            for name in ("auc_pr", "roc_auc", "precision", "recall", "f1")
            for suffix in ("l0", "l1", "l2")
        }
        metrics.update({
            "n_test": None,
            "n_attack": None,
            "n_calibration": None,
            "calibration_fpr_l2": None,
        })
        eval_sha = None
        if return_code == 0 and exists:
            record = load_evaluation_json(eval_path, seed)
            metrics.update(extract_metrics(record))
            eval_sha = sha256_file(eval_path)
        row = {
            "seed": seed,
            "elapsed_seconds": float(elapsed),
            "exit_code": int(return_code),
            "timed_out": int(timed_out),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(command),
            "log_path": str(log_path),
            "evaluation_json_path": str(eval_path),
            "evaluation_json_exists": int(exists),
            "evaluation_json_sha256": eval_sha,
            "checkpoint_path": str(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "checkpoint_sha256": sha256_file(checkpoint),
            "logged_gdn_seconds_sum": parse_logged_gdn_seconds(log_path),
            **metrics,
        }
        rows.append(row)
        write_csv(args.output_dir / "full_tail_eval_cost.csv", rows)
        print(
            f"  elapsed={elapsed:.2f}s rc={return_code} "
            f"json={'yes' if exists else 'no'}",
            flush=True,
        )

    payload = {
        "environment": environment_report(),
        "protocol": {
            "data_path": str(args.data_root / f"HR{args.hr}"),
            "seeds": args.seeds,
            "slide_win": 5,
            "batch": 256,
            "device": args.device,
            "checkpoint_dir": str(args.checkpoint_dir),
            "output_dir": str(args.output_dir),
            "run_tag": args.run_tag,
            "dump_scores": False,
            "scope": "offline calibration and evaluation; no backbone training",
        },
        "runs": rows,
        "summary": summarize(rows),
    }
    (args.output_dir / "full_tail_eval_cost.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(args.output_dir / "README.md", payload)
    print(json.dumps(payload["summary"], indent=2))
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
