# -*- coding: utf-8 -*-
"""Measure GDN-T backbone training cost for five graph-free seeds.

This benchmark directly invokes the repository's canonical ``main.py`` training
command through ``tools/train_gdn_t_seeds.build_command``. It records wall-clock
time, exit code, checkpoint size, and checkpoint SHA256 for each seed.

Scope is GDN-T backbone training only. It does not include residual-channel AE
training, calibration, scoring, event aggregation, or localisation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from train_gdn_t_seeds import build_command  # noqa: E402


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


def stream_command(command: list[str], log_path: Path, cwd: Path) -> tuple[int, float]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    started = time.perf_counter()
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
        for line in process.stdout:
            log.write(line)
            log.flush()
            if (
                "训练 GDN-T" in line
                or "训练完成" in line
                or "Traceback" in line
                or "ERROR" in line
                or "Error" in line
            ):
                print(line.rstrip(), flush=True)
        return_code = process.wait()
    return return_code, time.perf_counter() - started


def training_args(args) -> SimpleNamespace:
    return SimpleNamespace(
        python=args.python,
        root=str(ROOT),
        dataset="ieee118",
        data_root=args.data_root,
        train_hr=args.train_hr,
        save_path_pattern=args.save_path_pattern,
        slide_win=args.slide_win,
        batch=args.batch,
        grad_accum=args.grad_accum,
        epoch=args.epoch,
        device=args.device,
        graph_mode="none",
        graph_structure="fc",
        no_embedding=False,
    )


def summarize(rows: list[dict]) -> dict:
    successful = [row for row in rows if row["exit_code"] == 0]
    values = np.asarray([row["elapsed_seconds"] for row in successful], dtype=np.float64)
    if values.size:
        stats = {
            "n_success": int(values.size),
            "mean_seconds": float(values.mean()),
            "sd_seconds": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "median_seconds": float(np.median(values)),
            "min_seconds": float(values.min()),
            "max_seconds": float(values.max()),
        }
    else:
        stats = {
            "n_success": 0,
            "mean_seconds": None,
            "sd_seconds": None,
            "median_seconds": None,
            "min_seconds": None,
            "max_seconds": None,
        }
    return stats


def write_markdown(path: Path, summary: dict) -> None:
    rows = summary["runs"]
    stats = summary["summary"]
    lines = [
        "# GDN-T backbone training cost",
        "",
        "The benchmark invokes the canonical graph-free GDN-T training command "
        "for seeds 1-5, with 30 epochs, batch 256, and five-frame windows.",
        "",
        "## Environment",
        "",
        f"* Python: {summary['environment']['python']}",
        f"* Executable: `{summary['environment']['executable']}`",
        f"* GPU: {summary['environment']['gpu']}",
        f"* OS: {summary['environment']['platform']}",
        "",
        "## Command template",
        "",
        "```text",
        summary["command_template"],
        "```",
        "",
        "## Per-seed cost",
        "",
        "| Seed | Wall time (s) | sec/epoch | Exit | Checkpoint bytes | Checkpoint SHA256 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | {row['elapsed_seconds']:.2f} | "
            f"{row['seconds_per_epoch']:.3f} | {row['exit_code']} | "
            f"{row['checkpoint_bytes'] or '-'} | "
            f"`{row['checkpoint_sha256'] or '-'}` |"
        )
    mean = stats["mean_seconds"]
    sd = stats["sd_seconds"]
    if mean is None:
        summary_text = "No seed completed successfully."
    else:
        summary_text = (
            f"Mean wall time: {mean:.2f} s; sample SD: {sd:.2f} s; "
            f"range: {stats['min_seconds']:.2f}-{stats['max_seconds']:.2f} s."
        )
    lines.extend([
        "",
        summary_text,
        "",
        "## Claim boundaries",
        "",
        "* This measures GDN-T backbone training only.",
        "* Residual-channel AE training, calibration, scoring, and localisation are excluded.",
        "* Times are from one laptop GPU and are intended for computational-cost comparison, not a deployment performance guarantee.",
        "* The newly trained checkpoints are isolated under `pretrained/ele_eff_main/` and do not overwrite the paper checkpoints.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "ieee118" / "hr")
    parser.add_argument("--train-hr", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--slide-win", type=int, default=5)
    parser.add_argument("--save-path-pattern", default="ieee118_eff")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "efficiency_20261201" / "training_cost",
    )
    args = parser.parse_args()

    if args.save_path_pattern == "ieee118":
        raise SystemExit("Refusing to overwrite pretrained/ieee118; use a benchmark pattern.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    namespace = training_args(args)
    rows = []

    for seed in args.seeds:
        command = build_command(namespace, seed)
        checkpoint = (
            ROOT / "pretrained" / args.save_path_pattern / f"best_seed{seed}.pt"
        )
        log_path = output_dir / f"train_seed{seed}.log"
        print(f"[{datetime.now().isoformat(timespec='seconds')}] seed={seed}", flush=True)
        return_code, elapsed = stream_command(command, log_path, ROOT)
        checkpoint_exists = checkpoint.is_file()
        row = {
            "seed": seed,
            "elapsed_seconds": float(elapsed),
            "seconds_per_epoch": float(elapsed / args.epoch),
            "exit_code": int(return_code),
            "command": " ".join(command),
            "log_path": str(log_path),
            "checkpoint_path": str(checkpoint),
            "checkpoint_exists": int(checkpoint_exists),
            "checkpoint_bytes": checkpoint.stat().st_size if checkpoint_exists else None,
            "checkpoint_sha256": sha256_file(checkpoint) if checkpoint_exists else None,
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        rows.append(row)
        write_csv(output_dir / "training_cost.csv", rows)
        print(
            f"  elapsed={elapsed:.2f}s rc={return_code} "
            f"checkpoint={'yes' if checkpoint_exists else 'no'}",
            flush=True,
        )

    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        torch_version = torch.__version__
        torch.cuda.empty_cache()
    except Exception:
        gpu = "unavailable"
        torch_version = "unavailable"

    command_template = " ".join(build_command(namespace, args.seeds[0]))
    summary = {
        "environment": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "torch": torch_version,
            "gpu": gpu,
            "platform": platform.platform(),
        },
        "protocol": {
            "seeds": args.seeds,
            "epochs": args.epoch,
            "batch": args.batch,
            "grad_accum": args.grad_accum,
            "slide_win": args.slide_win,
            "graph_mode": "none",
            "save_path_pattern": args.save_path_pattern,
        },
        "command_template": command_template,
        "runs": rows,
        "summary": summarize(rows),
    }
    (output_dir / "training_cost.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(output_dir / "README.md", summary)
    print(json.dumps(summary["summary"], indent=2))
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
