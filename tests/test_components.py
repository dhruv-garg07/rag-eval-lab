import argparse
import zipfile
from pathlib import Path

import numpy as np
import pytest

from rag_eval_lab.bm25 import BM25Index, top_k_indices
from rag_eval_lab.cli import build_parser, parse_pipelines
from rag_eval_lab.data import Dataset, Document, _safe_extract, limit_queries, subset_corpus
from rag_eval_lab.generate import ollama_base_url
from rag_eval_lab.pipelines import PIPELINES, reciprocal_rank_fusion
from rag_eval_lab.text import fixed_size_chunks, tokenize

# ----------------------------------------------------------------- text / chunking


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("The Roth IRA is GREAT!") == ["roth", "ira", "great"]


def test_fixed_size_chunks_cover_all_words() -> None:
    text = " ".join(f"w{i}" for i in range(25))
    chunks = fixed_size_chunks("d", text, 10)
    assert [len(c.text.split()) for c in chunks] == [10, 10, 5]
    assert " ".join(c.text for c in chunks) == text


def test_fixed_size_chunks_overlap() -> None:
    chunks = fixed_size_chunks("d", " ".join(map(str, range(10))), 4, overlap=2)
    assert chunks[1].text.split()[0] == "2"
    assert chunks[-1].text.split()[-1] == "9"


def test_fixed_size_chunks_validation() -> None:
    with pytest.raises(ValueError):
        fixed_size_chunks("d", "x", 0)
    with pytest.raises(ValueError):
        fixed_size_chunks("d", "x", 4, overlap=4)
    assert fixed_size_chunks("d", "", 4)[0].text == ""


# ----------------------------------------------------------------- BM25 / fusion


def test_bm25_ranks_matching_doc_first() -> None:
    idx = BM25Index().fit(["a", "b", "c"], ["index fund fees", "roth ira contribution limits", "credit card fees"])
    hits = idx.search("roth ira limit contribution", 3)
    assert hits[0][0] == "b"
    assert all(score > 0 for _, score in hits)
    assert idx.search("nonexistentterm", 3) == []


def test_bm25_rarer_term_has_higher_idf() -> None:
    idx = BM25Index().fit(["a", "b", "c"], ["fees fees", "fees", "roth"])
    assert idx.idf("roth") > idx.idf("fees")


def test_top_k_indices_sorted() -> None:
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert top_k_indices(s, 2).tolist() == [1, 3]
    assert top_k_indices(s, 10).tolist() == [1, 3, 2, 0]
    assert top_k_indices(s, 0).tolist() == []


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert {fused[0][0], fused[1][0]} == {"a", "b"}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [d for d, _ in fused][2:] == ["c", "d"]


# ----------------------------------------------------------------- data


def _toy_dataset() -> Dataset:
    corpus = {str(i): Document(str(i), "", f"doc {i}") for i in range(100)}
    qrels = {"q1": {"1": 1, "2": 1}, "q2": {"3": 1}}
    return Dataset(corpus=corpus, queries={"q1": "a", "q2": "b"}, qrels=qrels)


def test_subset_keeps_relevant_and_is_deterministic() -> None:
    ds = _toy_dataset()
    a, b = subset_corpus(ds, 10, seed=1), subset_corpus(ds, 10, seed=1)
    assert len(a.corpus) == 10
    assert {"1", "2", "3"} <= set(a.corpus)
    assert set(a.corpus) == set(b.corpus)
    assert subset_corpus(ds, 0) is ds


def test_subset_too_small_raises() -> None:
    with pytest.raises(ValueError):
        subset_corpus(_toy_dataset(), 2)


def test_limit_queries() -> None:
    ds = limit_queries(_toy_dataset(), 1)
    assert len(ds.queries) == 1 and ds.queries.keys() == ds.qrels.keys()


def test_safe_extract_rejects_zip_slip(tmp_path: Path) -> None:
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(RuntimeError):
        _safe_extract(bad, tmp_path / "out")


# ----------------------------------------------------------------- CLI validation


def test_parse_pipelines() -> None:
    assert parse_pipelines("all") == list(PIPELINES)
    assert parse_pipelines("bm25,hybrid,bm25") == ["bm25", "hybrid"]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_pipelines("bm25,magic")


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--subset", "-5"],
        ["run", "--subset", "abc"],
        ["run", "--pipelines", "nope"],
        ["run", "--device", "tpu"],
        ["run", "--embed-model", "../../etc/passwd"],
        ["run", "--ollama-model", "llama3; rm -rf /"],
    ],
)
def test_cli_rejects_bad_args(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_cli_accepts_documented_command() -> None:
    args = build_parser().parse_args(["run", "--pipelines", "all", "--subset", "5000"])
    assert args.subset == 5000 and args.pipelines == list(PIPELINES)


def test_ollama_host_must_be_local(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://evil.example.com:11434")
    with pytest.raises(ValueError):
        ollama_base_url()
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11500")
    assert ollama_base_url() == "http://127.0.0.1:11500"
