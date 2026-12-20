"""Command-line interface: ``python -m rag_eval_lab run --pipelines all --subset 5000``."""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .pipelines import DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL, PIPELINES, Config

log = logging.getLogger("rag_eval_lab")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*(/[A-Za-z0-9][A-Za-z0-9._\-]*)?$")
_OLLAMA_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/]*(:[A-Za-z0-9._\-]+)?$")
MAX_SUBSET = 1_000_000


def parse_pipelines(value: str) -> list[str]:
    value = value.strip().lower()
    if value == "all":
        return list(PIPELINES)
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in PIPELINES]
    if not names or unknown:
        raise argparse.ArgumentTypeError(
            f"unknown pipeline(s) {unknown or value!r}; choose from: all, {', '.join(PIPELINES)}"
        )
    return list(dict.fromkeys(names))  # de-dup, keep order


def bounded_int(lo: int, hi: int):  # type: ignore[no-untyped-def]
    def parse(value: str) -> int:
        try:
            n = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from exc
        if not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"{n} must be between {lo} and {hi}")
        return n

    return parse


def model_name(value: str) -> str:
    if not _MODEL_RE.match(value) or ".." in value:
        raise argparse.ArgumentTypeError(f"invalid Hugging Face model id {value!r}")
    return value


def ollama_model(value: str) -> str:
    if not _OLLAMA_MODEL_RE.match(value) or ".." in value:
        raise argparse.ArgumentTypeError(f"invalid Ollama model name {value!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag_eval_lab", description="Benchmark RAG retrievers on BEIR FiQA-2018.")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="download + verify the FiQA dataset")
    d.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")

    r = sub.add_parser("run", help="run the retrieval benchmark")
    r.add_argument("--pipelines", type=parse_pipelines, default=list(PIPELINES),
                   help=f"'all' or comma list of: {', '.join(PIPELINES)}")
    r.add_argument("--subset", type=bounded_int(0, MAX_SUBSET), default=5000,
                   help="corpus size: all relevant docs + seeded random distractors (0 = full 57,638-doc corpus)")
    r.add_argument("--max-queries", type=bounded_int(0, 100_000), default=0, help="limit test queries (0 = all 648)")
    r.add_argument("--seed", type=bounded_int(0, 2**31 - 1), default=42)
    r.add_argument("--chunk-words", type=bounded_int(16, 512), default=100)
    r.add_argument("--rerank-depth", type=bounded_int(1, 1000), default=50)
    r.add_argument("--batch-size", type=bounded_int(1, 4096), default=128)
    r.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    r.add_argument("--embed-model", type=model_name, default=DEFAULT_EMBED_MODEL)
    r.add_argument("--rerank-model", type=model_name, default=DEFAULT_RERANK_MODEL)
    r.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    r.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    r.add_argument("--tag", type=str, default=None, help="suffix for result files (default: subset<N> / full)")
    r.add_argument("--generate", action="store_true", help="also generate answers with a local Ollama model (skipped if absent)")
    r.add_argument("--ollama-model", type=ollama_model, default=None)
    r.add_argument("--generate-n", type=bounded_int(1, 100), default=5)
    r.add_argument("-v", "--verbose", action="store_true")
    return p


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cmd_download(args: argparse.Namespace) -> int:
    from .data import download_fiqa

    path = download_fiqa(args.data_dir)
    print(f"FiQA ready at {path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .data import download_fiqa, limit_queries, load_fiqa, subset_corpus
    from .generate import generate_answers
    from .runner import environment_info, run_benchmark, save_results, to_markdown

    if args.tag is not None and not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", args.tag):
        print("error: --tag must be 1-40 chars of [A-Za-z0-9_-]", file=sys.stderr)
        return 2
    t_start = time.perf_counter()
    ds_dir = download_fiqa(args.data_dir)
    full = load_fiqa(ds_dir, "test")
    try:
        ds = limit_queries(subset_corpus(full, args.subset, args.seed), args.max_queries, args.seed)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    tag = args.tag or ("full" if args.subset == 0 or args.subset >= len(full.corpus) else f"subset{args.subset}")
    summary = f"{len(ds.corpus):,} docs, {len(ds.queries):,} test queries"
    log.info("Dataset: %s", ds.describe())

    cfg = Config(
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        chunk_words=args.chunk_words,
        rerank_depth=args.rerank_depth,
        device=resolve_device(args.device),
        batch_size=args.batch_size,
    )
    results, runs, comps = run_benchmark(ds, args.pipelines, cfg)
    total_s = time.perf_counter() - t_start
    meta = {
        "dataset": "BEIR FiQA-2018 (test split)",
        "dataset_summary": summary,
        "subset": args.subset,
        "seed": args.seed,
        "config": vars(cfg),
        "component_build_seconds": comps.build_seconds,
        "dense_chunks": comps.dense().num_chunks if "dense" in comps.build_seconds else None,
        "environment": environment_info(cfg),
        "total_runtime_seconds": total_s,
    }
    paths = save_results(results, args.results_dir, tag, meta)
    print("\n" + to_markdown(results))
    print(f"Total runtime: {total_s:.1f}s | wrote {', '.join(str(p) for p in paths.values())}")

    if args.generate:
        best = max(results, key=lambda r: float(r.metrics["nDCG@10"])).pipeline
        qids = sorted(ds.queries)[: args.generate_n]
        items = [(q, ds.queries[q], [(d, ds.corpus[d].full_text) for d in runs[best][q][:3]]) for q in qids]
        out = generate_answers(items, args.results_dir / f"generations_{tag}.jsonl", args.ollama_model)
        if out is None:
            print("--generate skipped: no local Ollama available (no API keys are ever used).")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "download":
        return cmd_download(args)
    return cmd_run(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
