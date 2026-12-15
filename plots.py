"""Plots for QuantBench results.

Produces:
  * Pareto plot of quality vs size
  * Scatter of decode tokens/sec vs quality
  * Latency vs context length for the KV-cache sweep
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_records(path: str | Path = "results/results.jsonl") -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _quality(record: dict):
    """Return (higher-is-better quality value, human label) or (None, None)."""
    for key, label in (
        ("gsm8k_acc", "GSM8K accuracy"),
        ("arc_easy_acc", "ARC-Easy accuracy"),
        ("hellaswag_acc", "HellaSwag accuracy"),
    ):
        v = record.get(key)
        if isinstance(v, (int, float)) and not math.isnan(v):
            return float(v), label
    ppl = record.get("perplexity_wikitext2")
    if isinstance(ppl, (int, float)) and not math.isnan(ppl) and ppl > 0:
        return -ppl, f"-perplexity (PPL {ppl:.1f})"
    return None, None


def _pareto(records: list[dict]):
    pts = []
    for r in records:
        size = r.get("size_on_disk_gb")
        q, _ = _quality(r)
        if size is None or q is None:
            continue
        pts.append((size, q, r))
    frontier = []
    for p in pts:
        dominated = any(
            q is not p and q[0] <= p[0] and q[1] >= p[1] and (q[0] < p[0] or q[1] > p[1])
            for q in pts
        )
        if not dominated:
            frontier.append(p)
    frontier.sort(key=lambda t: t[0])
    return pts, frontier


def _ylabel(records: list[dict]) -> str:
    for r in records:
        _, lab = _quality(r)
        if lab:
            return lab
    return "quality (higher is better)"


def plot_pareto_size_quality(records: list[dict], out_path: str | Path) -> None:
    pts, frontier = _pareto(records)
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    sizes = [p[0] for p in pts]
    qs = [p[1] for p in pts]
    labs = [p[2]["variant"] for p in pts]
    ax.scatter(sizes, qs, s=40, zorder=3)
    for x, y, lab in zip(sizes, qs, labs):
        ax.annotate(lab, (x, y), textcoords="offset points", offset=(5, 3), fontsize=7)
    if len(frontier) > 1:
        fx = [p[0] for p in frontier]
        fy = [p[1] for p in frontier]
        ax.plot(fx, fy, "r--", lw=1, label="Pareto frontier", zorder=2)
        ax.legend(fontsize=8)
    ax.set_xlabel("size on disk (GB)")
    ax.set_ylabel(_ylabel(records))
    ax.set_title("Quality vs size (Pareto frontier)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tps_vs_quality(records: list[dict], out_path: str | Path) -> None:
    pts = []
    for r in records:
        tps = r.get("decode_tok_per_s")
        q, _ = _quality(r)
        if tps is None or q is None or math.isnan(tps):
            continue
        pts.append((tps, q, r["variant"]))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    xs, ys, labs = zip(*pts)
    ax.scatter(xs, ys, s=40)
    for x, y, lab in zip(xs, ys, labs):
        ax.annotate(lab, (x, y), textcoords="offset points", offset=(5, 3), fontsize=7)
    ax.set_xlabel("decode tokens/sec")
    ax.set_ylabel(_ylabel(records))
    ax.set_title("Decode throughput vs quality")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_latency_vs_context(kv_records: list[dict], out_path: str | Path) -> None:
    """kv_records: dicts with context_length, cache_kind, prefill_seconds, decode_tok_per_s."""
    if not kv_records:
        return
    ctxs = sorted({r["context_length"] for r in kv_records})
    kinds = sorted({r["cache_kind"] for r in kv_records})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for kind in kinds:
        xs, ys_pre, ys_tps = [], [], []
        for ctx in ctxs:
            sub = [r for r in kv_records if r["context_length"] == ctx and r["cache_kind"] == kind]
            if not sub:
                continue
            xs.append(ctx)
            pre = [v for r in sub for v in (r.get("prefill_seconds") or []) if v is not None]
            tps = [v for r in sub for v in (r.get("decode_tok_per_s") or []) if v is not None]
            ys_pre.append(statistics.median(pre) if pre else float("nan"))
            ys_tps.append(statistics.median(tps) if tps else float("nan"))
        axes[0].plot(xs, ys_pre, marker="o", label=kind)
        axes[1].plot(xs, ys_tps, marker="o", label=kind)

    axes[0].set_xlabel("context length (tokens)")
    axes[0].set_ylabel("prefill / TTFT seconds (median)")
    axes[0].set_title("Prefill latency vs context length")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)

    axes[1].set_xlabel("context length (tokens)")
    axes[1].set_ylabel("decode tokens/sec (median)")
    axes[1].set_title("Decode throughput vs context length")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_all(results_dir: str | Path = "results", plots_dir: str | Path = "plots") -> Path:
    results_dir = Path(results_dir)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(results_dir / "results.jsonl")
    plot_pareto_size_quality(records, plots_dir / "pareto_size_quality.png")
    plot_tps_vs_quality(records, plots_dir / "tps_quality.png")

    kv_path = results_dir / "kv_results.jsonl"
    kv_records = load_records(kv_path) if kv_path.exists() else []
    plot_latency_vs_context(kv_records, plots_dir / "latency_context.png")

    return plots_dir
