"""Download, verify and load the BEIR FiQA-2018 dataset, plus deterministic subsetting."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

FIQA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
# md5 published by BEIR (datasets table); sha256 pinned from our own verified download.
FIQA_MD5 = "17918ed23cd04fb15047f73e6c3bd9d9"
FIQA_SHA256 = "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.text}".strip() if self.title else self.text


@dataclass
class Dataset:
    corpus: dict[str, Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]

    def describe(self) -> str:
        n_rel = sum(len(v) for v in self.qrels.values())
        return (
            f"{len(self.corpus):,} docs | {len(self.queries):,} queries | "
            f"{n_rel:,} relevance judgements"
        )


def _file_hashes(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a zip while refusing entries that would escape ``dest`` (zip-slip)."""
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise RuntimeError(f"Unsafe path in archive: {member.filename!r}")
        zf.extractall(dest)


def download_fiqa(data_dir: Path, force: bool = False) -> Path:
    """Download + checksum-verify + extract FiQA into ``data_dir``. Returns dataset dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir = data_dir / "fiqa"
    if out_dir.joinpath("corpus.jsonl").exists() and not force:
        return out_dir
    zip_path = data_dir / "fiqa.zip"
    if not zip_path.exists() or force:
        log.info("Downloading %s", FIQA_URL)
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(FIQA_URL, timeout=60) as resp, tmp.open("wb") as fh:  # noqa: S310 - fixed https URL
            shutil.copyfileobj(resp, fh)
        tmp.replace(zip_path)
    md5, sha = _file_hashes(zip_path)
    if md5 != FIQA_MD5 or sha != FIQA_SHA256:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for fiqa.zip (md5={md5}, sha256={sha}); file deleted")
    _safe_extract(zip_path, data_dir)
    return out_dir


def load_fiqa(dataset_dir: Path, split: str = "test") -> Dataset:
    """Load corpus, the queries that appear in ``split`` qrels, and those qrels."""
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unknown split {split!r}")
    corpus: dict[str, Document] = {}
    with (dataset_dir / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            corpus[str(row["_id"])] = Document(str(row["_id"]), row.get("title", "") or "", row["text"])

    qrels: dict[str, dict[str, int]] = {}
    with (dataset_dir / "qrels" / f"{split}.tsv").open(encoding="utf-8") as fh:
        next(fh)  # header
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            qid, did, score = parts
            qrels.setdefault(qid, {})[did] = int(score)

    queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if str(row["_id"]) in qrels:
                queries[str(row["_id"])] = row["text"]
    return Dataset(corpus=corpus, queries=queries, qrels=qrels)


def subset_corpus(ds: Dataset, size: int, seed: int = 42) -> Dataset:
    """Deterministic subset: every qrel-relevant doc + random distractors up to ``size``.

    ``size <= 0`` returns the full dataset. Keeping all relevant docs means the
    evaluation is still well-defined (every judged answer is retrievable);
    the distractors are sampled with a fixed seed from the sorted id list, so
    the subset is identical across machines and runs.
    """
    if size <= 0 or size >= len(ds.corpus):
        return ds
    relevant = {d for judg in ds.qrels.values() for d, r in judg.items() if r > 0 and d in ds.corpus}
    if size < len(relevant):
        raise ValueError(
            f"subset size {size} is smaller than the {len(relevant)} relevant docs; "
            f"use at least {len(relevant)}"
        )
    pool = sorted(set(ds.corpus) - relevant)
    rng = random.Random(seed)
    distractors = rng.sample(pool, size - len(relevant))
    keep = relevant | set(distractors)
    corpus = {d: doc for d, doc in ds.corpus.items() if d in keep}
    return Dataset(corpus=corpus, queries=ds.queries, qrels=ds.qrels)


def limit_queries(ds: Dataset, max_queries: int, seed: int = 42) -> Dataset:
    """Deterministically keep at most ``max_queries`` queries (0 = all)."""
    if max_queries <= 0 or max_queries >= len(ds.queries):
        return ds
    qids = sorted(ds.queries)
    keep = set(random.Random(seed).sample(qids, max_queries))
    return Dataset(
        corpus=ds.corpus,
        queries={q: t for q, t in ds.queries.items() if q in keep},
        qrels={q: j for q, j in ds.qrels.items() if q in keep},
    )
