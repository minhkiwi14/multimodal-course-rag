"""Local ONNX Cross-Encoder neural reranker (FastEmbed) for 2-stage RAG retrieval.

Stage 1 (Bi-encoder + lexical hybrid in Qdrant) retrieves a focused candidate pool (~12-15
passages) in ~15-30 ms. Stage 2 (this module) jointly scores ``(question, passage)`` pairs
using a fast ONNX cross-encoder (default: ``Xenova/ms-marco-MiniLM-L-6-v2``, ~22M params,
~0.15-0.35 s on CPU) and fuses Stage 1 + Stage 2 ranks via Reciprocal Rank Fusion (RRF).

CRITICAL INVARIANTS:
  1. The original bi-encoder cosine ``score`` is preserved untouched in ``hit["score"]`` so
     downstream retrieval guardrails (``DEFAULT_MIN_SIMILARITY = 0.62`` OOD abstention)
     retain their calibrated scale. The cross-encoder logit/score is stored in
     ``hit["rerank_score"]``.
  2. Clear out-of-domain queries (``max_bi_score < min_bi_score_for_rerank``) short-circuit
     before running the cross-encoder so OOD abstentions stay sub-second (~0.2 s).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from observability import record_span_metric, traced

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_MIN_BI_SCORE_FOR_RERANK = 0.55

_RERANKER_LOCK = threading.Lock()
_RERANKER_CACHE: dict[str, Any] = {}


def load_cross_encoder(model_name: str = DEFAULT_RERANKER_MODEL) -> Any:
    """Lazily load and cache a FastEmbed ONNX cross-encoder (thread-safe)."""
    with _RERANKER_LOCK:
        cached = _RERANKER_CACHE.get(model_name)
        if cached is not None:
            return cached
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        logger.info("Loading local cross-encoder reranker: %s", model_name)
        model = TextCrossEncoder(model_name=model_name)
        _RERANKER_CACHE[model_name] = model
        return model


@traced("cross_encoder_rerank")
def rerank_hits(
    question: str,
    hits: list[dict[str, Any]],
    *,
    reranker: Any,
    top_k: int | None = None,
    low_info_fn=None,
    stage1_weight: float = 0.40,
    ce_weight: float = 0.60,
    rrf_k: int = 10,
    min_bi_score_for_rerank: float = DEFAULT_MIN_BI_SCORE_FOR_RERANK,
) -> list[dict[str, Any]]:
    """Rerank retrieved passages with a cross-encoder + RRF blend while preserving cosine ``score``.

    Parameters
    ----------
    question:
        User query string.
    hits:
        Deduplicated candidate passages from Stage 1 retrieval (ordered by Stage 1 rank).
    reranker:
        An object exposing ``rerank(query: str, documents: list[str]) -> Iterable[float]``
        (e.g., ``fastembed.rerank.cross_encoder.TextCrossEncoder``). If ``None``, returns
        ``hits[:top_k]`` unchanged.
    top_k:
        Optional final cutoff after reranking.
    low_info_fn:
        Optional predicate ``low_info_fn(text) -> bool`` to keep title/outline slides
        below substantive content slides.
    stage1_weight / ce_weight / rrf_k:
        Reciprocal Rank Fusion weights blending Stage 1 hybrid rank and Stage 2 CE rank.
    min_bi_score_for_rerank:
        Skip cross-encoder when ``max(hit["score"]) < min_bi_score_for_rerank`` (OOD fast path).
    """
    if not hits:
        return []

    def _trim_unchanged() -> list[dict[str, Any]]:
        trimmed = [dict(h) for h in (hits[:top_k] if top_k else hits)]
        for idx, item in enumerate(trimmed, 1):
            item["number"] = idx
        return trimmed

    if reranker is None or len(hits) <= 1:
        return _trim_unchanged()

    max_bi = max(float(h.get("score") or 0.0) for h in hits)
    if min_bi_score_for_rerank > 0 and max_bi < min_bi_score_for_rerank:
        record_span_metric("skipped_ood", True)
        return _trim_unchanged()

    documents = [str(h.get("text") or h.get("caption") or "") for h in hits]
    try:
        raw_scores = [float(s) for s in reranker.rerank(question, documents)]
    except Exception as exc:
        logger.warning(
            "Cross-encoder rerank failed; falling back to Stage 1 order: %s", exc)
        return _trim_unchanged()

    if len(raw_scores) != len(hits):
        logger.warning(
            "Cross-encoder returned %d scores for %d hits; preserving Stage 1 order.",
            len(raw_scores),
            len(hits),
        )
        return _trim_unchanged()

    # Compute Stage 2 cross-encoder rank (1-based, higher CE score = better rank).
    ce_order = sorted(range(len(hits)), key=lambda i: (-raw_scores[i], i))
    ce_rank = {idx: rank for rank, idx in enumerate(ce_order, 1)}

    scored: list[tuple[bool, float, float, int, dict[str, Any]]] = []
    for idx, (hit, ce_score) in enumerate(zip(hits, raw_scores)):
        text = str(hit.get("text") or "")
        is_low = bool(low_info_fn(text)) if low_info_fn is not None else False
        r1 = idx + 1
        r2 = ce_rank[idx]
        fused_rrf = (stage1_weight / (rrf_k + r1)) + (ce_weight / (rrf_k + r2))
        item = dict(hit)
        item["rerank_score"] = round(ce_score, 4)
        # Sort key: substantive slides first, then fused RRF score desc, then raw CE score desc.
        scored.append((is_low, -fused_rrf, -ce_score, idx, item))

    scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    final_items = [t[4] for t in (scored[:top_k] if top_k else scored)]
    for idx, item in enumerate(final_items, 1):
        item["number"] = idx

    record_span_metric("candidates", len(hits))
    record_span_metric("returned", len(final_items))
    return final_items
