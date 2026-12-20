"""Benchmark runner + result reporting (JSON, Markdown, PNG chart)."""

from __future__ import annotations

import json
import logging
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .data import Dataset
from .metrics import evaluate
from .pipelines import PIPELINES, Components, Config

log = logging.getLogger(__name__)

SEARCH_DEPTH = 100  # retrieve this many docs per query; metrics use the top 10 / 50


@dataclass
class PipelineResult:
    pipeline: str
    description: str
    metrics: dict[str, float | int]
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float
    index_seconds: float


def run_benchmark(ds: Dataset, pipeline_names: list[str], cfg: Config) -> tuple[list[PipelineResult], dict[str, dict[str, list[str]]], Components]:
    comps = Components(cfg=cfg, corpus=ds.corpus)
    results: list[PipelineResult] = []
    runs: dict[str, dict[str, list[str]]] = {}
    qids = sorted(ds.queries)
    for name in pipeline_names:
        pipe = PIPELINES[name](comps)
        log.info("[%s] building index", name)
        pipe.index()
        index_s = sum(comps.build_seconds.get(c, 0.0) for c in pipe.components_used())
        # Warm-up so first-call model/graph overhead is not billed to query latency.
        pipe.search(ds.queries[qids[0]], SEARCH_DEPTH)
        run: dict[str, list[str]] = {}
        lat: list[float] = []
        log.info("[%s] searching %d queries", name, len(qids))
        for qid in qids:
            t0 = time.perf_counter()
            run[qid] = pipe.search(ds.queries[qid], SEARCH_DEPTH)
            lat.append((time.perf_counter() - t0) * 1000)
        summary = evaluate(run, ds.qrels)
        lat_sorted = sorted(lat)
        res = PipelineResult(
            pipeline=name,
            description=pipe.description,
            metrics=summary.as_dict(),
            latency_ms_mean=statistics.fmean(lat),
            latency_ms_p50=lat_sorted[len(lat) // 2],
            latency_ms_p95=lat_sorted[min(len(lat) - 1, int(0.95 * len(lat)))],
            index_seconds=index_s,
        )
        log.info("[%s] %s | %.1f ms/query", name, summary.as_dict(), res.latency_ms_mean)
        results.append(res)
        runs[name] = run
    return results, runs, comps


def environment_info(cfg: Config) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "device": cfg.device,
    }
    try:
        import sentence_transformers
        import torch

        info["torch"] = torch.__version__
        info["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:  # pragma: no cover
        pass
    return info


def to_markdown(results: list[PipelineResult]) -> str:
    header = "| Pipeline | nDCG@10 | Recall@10 | Recall@50 | MRR@10 | Latency (ms/query, mean) | p95 (ms) |\n"
    header += "|---|---:|---:|---:|---:|---:|---:|\n"
    best = {m: max(r.metrics[m] for r in results) for m in ("nDCG@10", "Recall@10", "Recall@50", "MRR@10")}
    rows = []
    for r in results:
        cells = []
        for m in ("nDCG@10", "Recall@10", "Recall@50", "MRR@10"):
            v = f"{r.metrics[m]:.3f}"
            cells.append(f"**{v}**" if r.metrics[m] == best[m] else v)
        rows.append(f"| `{r.pipeline}` | " + " | ".join(cells) + f" | {r.latency_ms_mean:.1f} | {r.latency_ms_p95:.1f} |")
    return header + "\n".join(rows) + "\n"


def save_results(
    results: list[PipelineResult],
    out_dir: Path,
    tag: str,
    meta: dict[str, Any],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"results_{tag}.json"
    md_path = out_dir / f"results_{tag}.md"
    png_path = out_dir / f"chart_{tag}.png"
    json_path.write_text(json.dumps({"meta": meta, "results": [asdict(r) for r in results]}, indent=2))
    md = f"# Results: {tag}\n\n{meta.get('dataset_summary', '')}\n\n" + to_markdown(results)
    md_path.write_text(md)
    plot_chart(results, png_path, title=f"FiQA-2018 retrieval quality ({meta.get('dataset_summary', tag)})")
    return {"json": json_path, "md": md_path, "png": png_path}


def plot_chart(results: list[PipelineResult], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    metrics = ["nDCG@10", "Recall@10", "Recall@50", "MRR@10"]
    colors = ["#9aa5b1", "#5b8def", "#f2a541", "#2bb673", "#8e5bd9", "#e0457b"]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(results), 1)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 1]})
    for i, r in enumerate(results):
        vals = [float(r.metrics[m]) for m in metrics]
        bars = ax.bar(x + (i - (len(results) - 1) / 2) * width, vals, width, label=r.pipeline, color=colors[i % len(colors)])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1)
    ax.set_ylabel("score (higher is better)")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    names = [r.pipeline for r in results]
    lats = [r.latency_ms_mean for r in results]
    bars = ax2.bar(names, lats, color=[colors[i % len(colors)] for i in range(len(results))])
    ax2.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax2.set_title("mean latency per query (ms, lower is better)", fontsize=10)
    ax2.tick_params(axis="x", rotation=30, labelsize=8)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
