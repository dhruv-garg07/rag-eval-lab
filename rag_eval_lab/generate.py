"""Optional answer generation with a *local* Ollama model. No API keys, no cloud calls.

If Ollama is not reachable (or the model is not pulled) the step is skipped
with a clear message; the retrieval benchmark never depends on it.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

PROMPT = """You are a careful financial assistant. Answer the question using ONLY the context.
If the context does not contain the answer, say "I don't know from the provided sources."
Cite sources as [doc <id>].

Context:
{context}

Question: {question}
Answer:"""


def ollama_base_url() -> str:
    """Base URL from $OLLAMA_HOST (default localhost). Only loopback hosts are allowed,
    so the flag can never be used to ship corpus text to a remote server."""
    raw = os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_URL).strip()
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOCAL_HOSTS:
        raise ValueError(f"OLLAMA_HOST must point to a local host, got {raw!r}")
    port = parsed.port or 11434
    host = f"[{parsed.hostname}]" if parsed.hostname == "::1" else parsed.hostname
    return f"{parsed.scheme}://{host}:{port}"


def _request(url: str, payload: dict[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - loopback only
        return json.loads(resp.read().decode())


def available_models(base: str) -> list[str] | None:
    try:
        tags = _request(f"{base}/api/tags", timeout=2.0)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return [m.get("name", "") for m in tags.get("models", [])]


def generate_answers(
    items: Sequence[tuple[str, str, list[tuple[str, str]]]],
    out_path: Path,
    model: str | None = None,
) -> Path | None:
    """``items`` = (query_id, question, [(doc_id, text), ...]). Writes JSONL; returns path or None if skipped."""
    base = ollama_base_url()
    models = available_models(base)
    if models is None:
        log.warning("Ollama not reachable at %s - skipping --generate (retrieval results are unaffected).", base)
        return None
    if not models:
        log.warning("Ollama is running but has no models pulled (try `ollama pull llama3.2:3b`) - skipping.")
        return None
    chosen = model or models[0]
    if chosen not in models:
        log.warning("Model %r not found in Ollama (%s) - skipping.", chosen, ", ".join(models))
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for qid, question, docs in items:
            context = "\n\n".join(f"[doc {d}] {t[:1500]}" for d, t in docs)
            try:
                resp = _request(
                    f"{base}/api/generate",
                    {"model": chosen, "prompt": PROMPT.format(context=context, question=question), "stream": False},
                    timeout=180.0,
                )
                answer = resp.get("response", "").strip()
            except (urllib.error.URLError, OSError, ValueError) as exc:
                answer = f"<generation failed: {exc}>"
            fh.write(json.dumps({"query_id": qid, "question": question, "doc_ids": [d for d, _ in docs], "model": chosen, "answer": answer}) + "\n")
    log.info("Wrote %d generated answers to %s", len(items), out_path)
    return out_path
