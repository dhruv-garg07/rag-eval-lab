# rag-eval-lab

**Most RAG systems fail at retrieval, not generation.** If the right passage never reaches the LLM, no prompt engineering can save the answer. This repo measures how much retrieval quality a typical RAG stack loses, on a real financial-QA benchmark. Every number here was measured on a laptop with no API keys.

> **TL;DR (full FiQA-2018 corpus, 57,638 docs, 648 test queries):**
> Changing the embedding model, at the same model size and with the same infra, gave the biggest win: **+8.4% nDCG@10 and +11.6% MRR@10 over the naive baseline, at the same ~7 ms/query.** The "textbook" upgrades did not deliver. Equal-weight hybrid search made results **worse** (−5.8%). Adding a cross-encoder reranker recovered only +2.6% and made queries **24× slower**.
> The lesson: **measure on your own data before you add components.**

![Retrieval quality and latency on the full FiQA corpus](results/chart_full.png)

---

## The problem

A RAG answer can only be as good as its top-k context. When retrieval misses, the LLM either hallucinates or says "I don't know", and teams usually react by tweaking prompts or switching to a more expensive LLM. A retrieval benchmark tells you, in one number per pipeline, whether the problem is upstream.

This repo uses **[BEIR FiQA-2018](https://github.com/beir-cellar/beir)**: real questions from finance forums (StackExchange Investment and Reddit) with human-judged relevant answers. It's a hard, realistic domain. Questions are informal ("Is it worth paying off my car loan early?") and the answers use different words than the questions.

## The pipelines

Every pipeline implements the same interface (`index()` → `search(query, k) -> [doc_id]`) in [`rag_eval_lab/pipelines.py`](rag_eval_lab/pipelines.py). Heavy components are shared, so each step up the ladder changes exactly one thing.

| Pipeline | What it does | Why it's in the lineup |
|---|---|---|
| `naive` | Fixed 100-word chunks → `all-MiniLM-L6-v2` → cosine top-k (best chunk per doc) | The default stack in most tutorials and starter templates |
| `bm25` | Okapi BM25 (k1=0.9, b=0.4), our own numpy inverted index | Lexical baseline; still what many "search" features run on |
| `hybrid` | BM25 + the `naive` dense retriever, fused with Reciprocal Rank Fusion (k=60) | The most common "best practice" upgrade |
| `hybrid+rerank` | `hybrid` top-50 re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` | The second most common upgrade |
| `tuned-dense` | `BAAI/bge-small-en-v1.5` (same 33M-parameter class), with its recommended query instruction and whole-passage chunks (≤350 words, up to 512 tokens) | Follow-up experiment: "what if we just choose the model well?" |
| `tuned-hybrid+rerank` | BM25 + `tuned-dense` via RRF, top-50 reranked by the same cross-encoder | Follow-up experiment: "what if we stack everything?" |

## Results

### Full corpus (headline): 57,638 docs, 648 test queries

| Pipeline | nDCG@10 | Recall@10 | Recall@50 | MRR@10 | Latency (ms/query, mean) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 0.369 | 0.443 | 0.615 | 0.435 | 6.5 | 8.2 |
| `bm25` | 0.240 | 0.299 | 0.446 | 0.297 | 0.6 | 0.9 |
| `hybrid` | 0.347 | 0.418 | 0.617 | 0.421 | 7.8 | 9.4 |
| `hybrid+rerank` | 0.378 | **0.458** | 0.617 | 0.447 | 158.0 | 159.5 |
| `tuned-dense` | **0.400** | 0.457 | **0.624** | **0.485** | 8.3 | 8.6 |
| `tuned-hybrid+rerank` | 0.373 | 0.454 | 0.619 | 0.443 | 165.6 | 179.3 |

Relative to `naive`:

| Pipeline | nDCG@10 | MRR@10 | Latency |
|---|---:|---:|---:|
| `bm25` | −34.9% | −31.6% | 0.1× |
| `hybrid` | −5.8% | −3.2% | 1.2× |
| `hybrid+rerank` | +2.6% | +2.8% | 24.2× |
| **`tuned-dense`** | **+8.4%** | **+11.6%** | **1.3×** |
| `tuned-hybrid+rerank` | +1.2% | +1.8% | 25.3× |

**Sanity check against published numbers:** our BM25 scores nDCG@10 = 0.240, compared with 0.236 reported in the BEIR paper. Our `all-MiniLM-L6-v2` and `bge-small-en-v1.5` scores (0.369 and 0.400) also match the public figures for those models on FiQA. The harness reproduces known results, so the comparisons are trustworthy.

Raw output: [`results/results_full.json`](results/results_full.json) · [`results/results_full.md`](results/results_full.md)

### Laptop-friendly subset: 5,000 docs (`--subset 5000`)

The subset contains **all 1,706 docs judged relevant for the test queries plus 3,294 random distractors** (fixed seed 42, sampled from the sorted doc-id list, so it is identical on every machine). It runs in about 4 minutes. Because roughly a third of this corpus is relevant to *some* query, absolute scores are inflated. Use it for fast iteration and relative comparisons, not as headline numbers.

| Pipeline | nDCG@10 | Recall@10 | Recall@50 | MRR@10 | Latency (ms/query, mean) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 0.591 | 0.667 | 0.824 | 0.672 | 5.5 | 6.9 |
| `bm25` | 0.409 | 0.480 | 0.645 | 0.487 | 0.1 | 0.1 |
| `hybrid` | 0.535 | 0.598 | 0.820 | 0.623 | 6.5 | 7.8 |
| `hybrid+rerank` | 0.575 | 0.642 | 0.820 | 0.660 | 160.4 | 161.6 |
| `tuned-dense` | **0.603** | **0.669** | **0.840** | **0.686** | 6.9 | 9.7 |
| `tuned-hybrid+rerank` | 0.571 | 0.636 | 0.813 | 0.657 | 163.3 | 165.0 |

The ranking of the pipelines is almost the same as on the full corpus. The one difference is that the reranker doesn't even beat `naive` on the easier subset.

## What this means for your product

1. **Your embedding model choice is probably your biggest, cheapest lever.** `tuned-dense` replaced a generic sentence-similarity model with a retrieval-trained model of the *same size*, used the way its authors recommend. That gave +8.4% nDCG@10 and +11.6% MRR@10, meaning the first relevant answer appears noticeably higher. It needed no new infrastructure and added about 2 ms per query. The cost is a one-time re-index (about 2.2× slower here, because whole passages are longer inputs).
2. **"Add hybrid search" is not automatically an upgrade.** Equal-weight RRF assumes both retrievers are about equally good. On FiQA, BM25 is 35% worse than dense, so fusing it in dragged the good results down (−5.8%). Hybrid search does pay off when your users search for exact tokens: SKUs, tickers, error codes, names. Whether that's true for your product is something you **measure**, not assume.
3. **Rerankers are not free, and not universal.** A general-purpose MS MARCO cross-encoder added 24× latency for +2.6%. Stacked on top of the stronger retriever it actually *lowered* quality (0.400 → 0.373). An off-domain reranker can only re-sort into its own idea of relevance. If you want one, pick or fine-tune it for your domain and evaluate it like any other component.
4. **Recall@50 hardly moves (0.615 → 0.624) while precision metrics do.** Even the best pipeline misses about 38% of relevant answers in its top 50 (macro-averaged Recall@50 = 0.624). That points to the next audit step: query rewriting, metadata filters, chunking and corpus hygiene. Adding more ranking layers won't fix it.
5. **You need a scoreboard.** All of these conclusions came from a 10-minute local benchmark with 648 labelled questions. Your product needs the same thing: a few hundred real user questions with known-good sources, and a harness that scores every change before it ships.

## Reproduce it

Requirements: Python 3.11 (the version tested; the pins in `requirements.txt` are what was run), about 2 GB of disk for dependencies and models, no GPU needed (Apple-silicon MPS and CUDA are used automatically when available).

```bash
git clone https://github.com/dhruv-garg07/rag-eval-lab.git && cd rag-eval-lab
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m rag_eval_lab download                          # fetches FiQA from the official BEIR mirror, verifies md5 + sha256
python -m rag_eval_lab run --pipelines all --subset 5000 # ~4 min on an M4 Pro
python -m rag_eval_lab run --pipelines all --subset 0    # full corpus, ~9 min on an M4 Pro
pytest -q                                                # 34 unit tests (metrics, BM25, RRF, chunking, CLI validation, security checks)
```

Useful flags: `--pipelines naive,hybrid+rerank`, `--max-queries 100`, `--device cpu`, `--chunk-words 200`, `--rerank-depth 100`, `--embed-model <hf-id>`, `--seed 7`. Results are written to `results/results_<tag>.{json,md}` and `results/chart_<tag>.png`.

**Optional generation:** `--generate` sends the top-3 passages from the best pipeline for a few queries to a **local [Ollama](https://ollama.com) model** (`--ollama-model llama3.2:3b`) and writes `results/generations_<tag>.jsonl`. If Ollama isn't running, the step is skipped with a message. No API keys are used anywhere, and `OLLAMA_HOST` is restricted to loopback addresses so corpus text can't be sent off-machine.

### Methodology notes

- **Metrics** ([`metrics.py`](rag_eval_lab/metrics.py)) follow trec_eval/BEIR conventions: nDCG@10 with linear gain and ideal DCG over *all* judged-relevant docs; Recall@k = relevant docs retrieved / all relevant docs; MRR@10. Results are macro-averaged over the 648 test queries. A query that returns nothing scores 0 rather than being skipped.
- **Document-level evaluation:** chunk scores are max-pooled to their parent document, because FiQA relevance is judged per document.
- **Latency** is the wall-clock time per query, one query at a time (no batching), after a warm-up query. It includes query encoding, search, fusion and reranking, and excludes index build time (recorded separately in the JSON). Measured on an Apple M4 Pro, PyTorch MPS backend, Python 3.11.18, torch 2.15.0, sentence-transformers 6.3.0.
- **Retrieval depth:** each first-stage retriever returns its top 100 docs before fusion. The cross-encoder rescores the fused top 50, so its Recall@50 equals hybrid's by construction.
- **No tuning on the test set:** all hyperparameters are standard published defaults (BM25 k1=0.9/b=0.4 from Anserini, RRF k=60, the model authors' recommended query instruction). Nothing was tuned on the FiQA test queries.

### Caveats

- One dataset, one domain. FiQA's answers are long, informal forum posts, which favours dense retrieval. On corpora full of exact identifiers, BM25 and hybrid search can come out ahead. That's the point of running *your* data through a harness like this.
- `all-MiniLM-L6-v2`'s training mix includes StackExchange data, and FiQA's corpus is partly drawn from StackExchange, so `naive` is a strong baseline here, not a weak strawman.
- RRF is used with equal weights on purpose, because that's how it's typically deployed. A weighted fusion tuned on a held-out dev split could do better. That's a sensible next experiment, but it's out of scope here.

## Project layout

```
rag_eval_lab/
  cli.py        # argparse CLI with validated arguments
  data.py       # BEIR download (checksum + zip-slip safe), loading, deterministic subsetting
  text.py       # tokenizer + fixed-size chunker
  bm25.py       # numpy inverted-index Okapi BM25
  pipelines.py  # the 6 pipelines + RRF + shared component cache
  metrics.py    # nDCG@k / Recall@k / MRR@k
  runner.py     # benchmark loop, latency, JSON/Markdown/PNG reports
  generate.py   # optional local-only Ollama generation
tests/          # pytest suite
results/        # committed benchmark outputs
```

---

**Need a RAG audit?** I benchmark your retrieval on your own data, find where answers are being lost, and ship the fixes that move the numbers. [DM me on LinkedIn](https://www.linkedin.com/in/dhruv-garg-1a24b9223/).
