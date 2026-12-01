# -*- coding: utf-8 -*-
"""Benchmark forward-only inference for the paper's GDN-T checkpoints.

Scope:
    * graph-free GDN-T (main model)
    * fully connected graph control
    * physical IEEE 118-bus topology control

The benchmark measures one forward pass of GDN-T on a five-frame window and
does not include residual-channel AEs, score calibration, tail scoring,
event aggregation, or localisation.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.GDN import GDN  # noqa: E402
from tail.channel_ae import ChannelAE  # noqa: E402
from util.net_struct import (  # noqa: E402
    get_fc_graph_struc,
    get_feature_map,
    get_topology_graph_struc,
)
from util.preprocess import build_loc_net  # noqa: E402


DATASET = "ele"
NODE_NUM = 472
INPUT_DIM = 5
FEATURE_PER_NODE = 4
BUS_NUM = 118

CONFIGS = (
    {
        "name": "graph_free",
        "checkpoint": ROOT / "pretrained" / "ieee118" / "best_seed1.pt",
        "graph_mode": "none",
        "graph_structure": "fc",
    },
    {
        "name": "fully_connected",
        "checkpoint": ROOT / "pretrained" / "ieee118_fc" / "best_seed1.pt",
        "graph_mode": "physical",
        "graph_structure": "fc",
    },
    {
        "name": "physical_topology",
        "checkpoint": ROOT / "pretrained" / "ieee118_topology" / "best_seed1.pt",
        "graph_mode": "physical",
        "graph_structure": "topology",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_edge_index(structure: str) -> torch.Tensor:
    feature_map = get_feature_map(DATASET)
    if structure == "topology":
        graph_structure = get_topology_graph_struc(DATASET)
    elif structure == "fc":
        graph_structure = get_fc_graph_struc(DATASET)
    else:
        raise ValueError(structure)
    edge_index = build_loc_net(
        graph_structure,
        feature_map,
        feature_map=feature_map,
    )
    return torch.tensor(edge_index, dtype=torch.long)


def build_model(edge_index: torch.Tensor, graph_mode: str, device: torch.device) -> GDN:
    model = GDN(
        [edge_index],
        NODE_NUM,
        dim=64,
        input_dim=INPUT_DIM,
        out_layer_inter_dim=128,
        out_layer_num=1,
        topk=5,
        graph_mode=graph_mode,
        use_embedding=True,
        feature_per_node=FEATURE_PER_NODE,
        norm_type="layer",
    )
    return model.to(device)


def load_checkpoint(model: GDN, checkpoint: Path, device: torch.device) -> None:
    state = torch.load(checkpoint, map_location=device)
    if not isinstance(state, dict):
        raise TypeError(f"{checkpoint}: expected a state dict")
    model.load_state_dict(state, strict=True)


def latency_stats(values_ms) -> dict:
    values = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "n": int(len(values)),
    }


class ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def windows_peak_rss_mb() -> float | None:
    if os.name != "nt":
        return None

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCountersEx),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    process = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(
        process,
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return None
    return float(counters.PeakWorkingSetSize / 1024 ** 2)


def benchmark_one(
    config: dict,
    edge_index: torch.Tensor,
    batch: int,
    warmups: int,
    timed_runs: int,
    device: torch.device,
) -> dict:
    checkpoint = config["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    torch.manual_seed(20261201 + batch)
    torch.cuda.manual_seed_all(20261201 + batch)
    model = build_model(edge_index, config["graph_mode"], device)
    load_checkpoint(model, checkpoint, device)
    model.eval()
    edge = edge_index.to(device)
    data = torch.randn(batch, NODE_NUM, INPUT_DIM, device=device, dtype=torch.float32)

    result = {
        "name": config["name"],
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "graph_mode": config["graph_mode"],
        "graph_structure": config["graph_structure"],
        "batch_size": batch,
        "directed_edges_per_sample": int(edge_index.shape[1]),
        "warmups": warmups,
        "timed_runs": timed_runs,
        "status": "ok",
        "error": None,
    }

    try:
        with torch.inference_mode():
            # Populate graph/index caches, then remove warm-up work from timing.
            for _ in range(3):
                model(data, edge)
            torch.cuda.synchronize(device)
            for _ in range(warmups):
                model(data, edge)
            torch.cuda.synchronize(device)

            torch.cuda.reset_peak_memory_stats(device)
            times_ms = []
            for _ in range(timed_runs):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                model(data, edge)
                torch.cuda.synchronize(device)
                times_ms.append((time.perf_counter() - start) * 1000.0)
            peak_allocated_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2
            peak_reserved_mb = torch.cuda.max_memory_reserved(device) / 1024 ** 2

        batch_stats = latency_stats(times_ms)
        per_window_ms = [value / batch for value in times_ms]
        per_window_stats = latency_stats(per_window_ms)
        throughput = batch * 1000.0 / batch_stats["mean"]
        result.update({
            "batch_latency_ms": batch_stats,
            "per_window_ms": per_window_stats,
            "windows_per_s": float(throughput),
            "peak_allocated_mb": float(peak_allocated_mb),
            "peak_reserved_mb": float(peak_reserved_mb),
        })
    except RuntimeError as exc:
        message = str(exc)
        if "out of memory" not in message.lower():
            raise
        result.update({
            "status": "oom",
            "error": message.splitlines()[0],
            "batch_latency_ms": None,
            "per_window_ms": None,
            "windows_per_s": None,
            "peak_allocated_mb": float(torch.cuda.memory_allocated(device) / 1024 ** 2),
            "peak_reserved_mb": float(torch.cuda.memory_reserved(device) / 1024 ** 2),
        })
    finally:
        del model, data, edge
        torch.cuda.empty_cache()
    return result


def parameter_report() -> dict:
    gdn = GDN(
        [torch.zeros((2, 1), dtype=torch.long)],
        NODE_NUM,
        dim=64,
        input_dim=INPUT_DIM,
        out_layer_inter_dim=128,
        out_layer_num=1,
        topk=5,
        graph_mode="none",
        use_embedding=True,
        feature_per_node=FEATURE_PER_NODE,
        norm_type="layer",
    )
    gdn_params = sum(parameter.numel() for parameter in gdn.parameters())
    embed_params = int(gdn.embedding.weight.numel())
    channel_ae = ChannelAE(node_num=BUS_NUM, hidden_dim=32, bottleneck_dim=8)
    one_ae = sum(parameter.numel() for parameter in channel_ae.parameters())
    four_ae = 4 * one_ae
    return {
        "gdn_t_parameters": int(gdn_params),
        "node_embedding_parameters": int(embed_params),
        "gdn_t_parameters_excluding_embedding": int(gdn_params - embed_params),
        "channel_ae_parameters_each": int(one_ae),
        "four_channel_ae_parameters": int(four_ae),
        "gdn_t_plus_four_channel_ae_parameters": int(gdn_params + four_ae),
    }


def flatten_csv_row(result: dict) -> dict:
    row = {
        key: result[key]
        for key in (
            "name",
            "batch_size",
            "status",
            "graph_mode",
            "graph_structure",
            "directed_edges_per_sample",
            "warmups",
            "timed_runs",
            "checkpoint",
            "checkpoint_sha256",
            "checkpoint_bytes",
            "error",
        )
    }
    for prefix, key in (
        ("batch_ms", "batch_latency_ms"),
        ("window_ms", "per_window_ms"),
    ):
        stats = result.get(key)
        if stats:
            for stat_name, value in stats.items():
                row[f"{prefix}_{stat_name}"] = value
    row["windows_per_s"] = result.get("windows_per_s")
    row["peak_allocated_mb"] = result.get("peak_allocated_mb")
    row["peak_reserved_mb"] = result.get("peak_reserved_mb")
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary: dict, rows: list[dict]) -> None:
    params = summary["parameters"]
    lines = [
        "# Forward inference efficiency",
        "",
        "Forward-only GDN-T measurement with five-frame windows and 472 "
        "feature nodes (118 buses x V/theta/P/Q). Each timed call is "
        "synchronized before and after. Graph/index caches are warmed before "
        "measurement.",
        "",
        "## Environment",
        "",
        f"* Python: {summary['environment']['python']}",
        f"* PyTorch: {summary['environment']['torch']}",
        f"* CUDA runtime: {summary['environment']['cuda']}",
        f"* GPU: {summary['environment']['gpu']}",
        f"* OS: {summary['environment']['platform']}",
        "",
        "## Parameter count",
        "",
        "| Module | Parameters |",
        "|---|---:|",
        f"| GDN-T with node embedding | {params['gdn_t_parameters']:,} |",
        f"| Node embedding | {params['node_embedding_parameters']:,} |",
        f"| Four channel AEs | {params['four_channel_ae_parameters']:,} |",
        f"| Detection/residual modules combined | "
        f"{params['gdn_t_plus_four_channel_ae_parameters']:,} |",
        "",
        "## Timing",
        "",
        "| Configuration | Batch | Status | ms/window mean | ms/window P95 | "
        "windows/s | peak reserved MiB |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["status"] == "ok":
            per_window = row["per_window_ms"]
            lines.append(
                f"| {row['name']} | {row['batch_size']} | ok | "
                f"{per_window['mean']:.4f} | {per_window['p95']:.4f} | "
                f"{row['windows_per_s']:.1f} | {row['peak_reserved_mb']:.1f} |"
            )
        else:
            lines.append(
                f"| {row['name']} | {row['batch_size']} | {row['status']} | "
                f"- | - | - | {row['peak_reserved_mb']:.1f} |"
            )
    process_peak_rss = summary["environment"]["process_peak_rss_mb"]
    rss_text = (
        f"{process_peak_rss:.1f} MiB"
        if process_peak_rss is not None
        else "unavailable on this platform"
    )
    lines.extend([
        "",
        f"Process peak working set after all benchmarks: {rss_text}.",
        "",
        "## Claim boundaries",
        "",
        "* This is GDN-T forward time only, not end-to-end scoring, calibration, event aggregation, or localisation.",
        "* Fully connected and topology rows are controls trained under their own graph configurations.",
        "* Batch-256 OOM, if present, is reported as a hardware constraint rather than replaced by an estimate.",
        "* The timing is measured on one laptop GPU and does not constitute an industrial real-time guarantee.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-one-warmups", type=int, default=50)
    parser.add_argument("--batch-one-runs", type=int, default=500)
    parser.add_argument("--batch-many-warmups", type=int, default=50)
    parser.add_argument("--batch-many-runs", type=int, default=100)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "efficiency_20261201",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; this benchmark targets the paper GPU setup.")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    edges = {
        structure: build_edge_index(structure)
        for structure in ("fc", "topology")
    }
    rows = []
    for config in CONFIGS:
        edge_index = edges[config["graph_structure"]]
        for batch, warmups, timed_runs in (
            (1, args.batch_one_warmups, args.batch_one_runs),
            (256, args.batch_many_warmups, args.batch_many_runs),
        ):
            print(
                f"Benchmarking {config['name']} batch={batch} "
                f"edges={edge_index.shape[1]}",
                flush=True,
            )
            result = benchmark_one(
                config,
                edge_index,
                batch,
                warmups,
                timed_runs,
                device,
            )
            rows.append(result)
            print(
                f"  status={result['status']} "
                f"window_ms={result['per_window_ms']['mean'] if result['per_window_ms'] else 'n/a'}",
                flush=True,
            )

    properties = torch.cuda.get_device_properties(device)
    summary = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "gpu": properties.name,
            "gpu_total_memory_mb": float(properties.total_memory / 1024 ** 2),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "process_peak_rss_mb": windows_peak_rss_mb(),
        },
        "parameters": parameter_report(),
        "protocol": {
            "node_num": NODE_NUM,
            "input_shape": ["batch", NODE_NUM, INPUT_DIM],
            "feature_order": ["V", "theta", "P", "Q"],
            "checkpoint_seed": 1,
            "warmups": {
                "batch_1": args.batch_one_warmups,
                "batch_256": args.batch_many_warmups,
            },
            "timed_runs": {
                "batch_1": args.batch_one_runs,
                "batch_256": args.batch_many_runs,
            },
            "synchronization": "torch.cuda.synchronize before and after every timed forward",
        },
        "results": rows,
    }
    write_csv(output_dir / "inference_efficiency.csv", [flatten_csv_row(row) for row in rows])
    (output_dir / "inference_efficiency.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(output_dir / "README.md", summary, rows)
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
