"""Search whole questions and obvious subquestions while diversifying passages."""

import re
from pathlib import Path

from qdrant_client import models

from index_chunks import COLLECTION
from course_routing import extract_course_from_question, hybrid_rerank_points, infer_course_route, normalize_course_code
from observability import traced
from reranker import rerank_hits


def subqueries(question):
    # Only split obvious independent interrogative clauses; retain the full question.
    clauses = re.split(
        r"\?\s+(?=(?:what|which|how|why|when|where)\b)|,?\s+and\s+(?=(?:what|which|how|why|when|where)\b)", question, flags=re.I)
    pieces = [part.strip(" ,?") for part in clauses if part.strip(" ,?")]
    return [question] + pieces if len(pieces) > 1 else [question]


def signature(text):
    return set(re.findall(r"[\w]+", text.casefold()))


def near_duplicate(a, b, *, same_file: bool = False):
    if not a or not b:
        return False
    inter = len(a & b)
    union = len(a | b)
    jaccard = (inter / union) if union else 0.0
    if same_file:
        # Preserve incremental build slides within the same PDF (e.g. p.21 vs p.22).
        return jaccard >= 0.92
    if jaccard >= 0.80:
        return True
    smaller = min(len(a), len(b))
    # Overlap coefficient catches .pdf vs .pptx copies where one format omits headers/footers.
    return smaller >= 10 and (inter / smaller) >= 0.88


def canonical_slide_key(payload):
    """Normalize (course, stem, unit_number) so .pdf/.pptx/annotated copies share one key."""
    rel = str(payload.get("relative_path") or "").strip()
    if not rel:
        return None
    course = str(payload.get("course") or "").upper()
    unit = payload.get("unit_number")
    stem = Path(rel).stem.casefold()
    # Strip common export suffixes & separators so 'L1+-+Introduction.pdf' == 'L1 - Introduction.pdf'
    # and 'Lecture06_Relations_halffull.pptx' == 'Lecture06_Relations.pdf'.
    stem = re.sub(r"(?:_?halffull|_?full|_?annotated|_?slides?)$", "", stem)
    stem = re.sub(r"[^a-z0-9]+", "", stem)
    if not stem:
        return None
    return (course, stem, int(unit) if unit is not None else None)


def low_information(text):
    """Identify common title, reading-list, and outline chunks with little usable text."""
    clean = re.sub(r"https?://\S+", " ", text).strip()
    words = re.findall(r"[A-Za-z]+", clean)
    if len(words) < 12 and not re.search(r"[=≤≥<>]", clean):
        return True
    if re.match(r"\s*(?:reading|end\s+of\s+file)\b", clean, re.I):
        return True
    if len(re.findall(r"\b\d+\s*\.\s*[A-Za-z]", clean)) >= 4 and not re.search(r"[=≤≥]", clean):
        return True
    return False


@traced("query_embedding")
def embed_query(embedding, query):
    return next(embedding.query_embed(query)).tolist()


@traced("vector_search")
def query_index(client, vector, course_filter, candidate_limit):
    return client.query_points(collection_name=COLLECTION, query=vector, query_filter=course_filter,
                               limit=candidate_limit, with_payload=True).points


@traced("retrieval")
def search(client, embedding, question, course, limit, auto_route=True, hybrid_rerank=True, route_info=None, reranker=None, course_values=None):
    queries = subqueries(question)
    effective_course = normalize_course_code(course) or None
    route_meta = {
        "requested_course": effective_course,
        "routed_course": effective_course,
        "route_mode": "explicit" if effective_course else "unfiltered",
        "top_courses": [],
    }
    if effective_course is None and auto_route:
        extracted = extract_course_from_question(question)
        if extracted:
            effective_course = normalize_course_code(extracted) or extracted
            route_meta.update(routed_course=effective_course,
                              route_mode="extracted_from_question")

    if effective_course:
        raw_values = list(dict.fromkeys(course_values)) if course_values else [effective_course]
        if len(raw_values) > 1:
            course_filter = models.Filter(must=[models.FieldCondition(
                key="course", match=models.MatchAny(any=raw_values))])
        else:
            course_filter = models.Filter(must=[models.FieldCondition(
                key="course", match=models.MatchValue(value=raw_values[0]))])
    else:
        course_filter = None
    candidate_limit = max(30, limit * 4)
    pools = []
    for query in queries:
        vector = embed_query(embedding, query)
        points = query_index(client, vector, course_filter, candidate_limit)
        if hybrid_rerank:
            points = hybrid_rerank_points(
                query, points, low_info_fn=low_information)
        else:
            points = sorted(points, key=lambda point: low_information(
                point.payload.get("text", "")))
        pools.append(points)

    # Tier 2/3: When no course was specified, inspect top candidates to soft-boost a dominant course
    # without hard-discarding strong cross-course matches (e.g., ODEs taught in both MA1521 and MA3220).
    if effective_course is None and auto_route and pools:
        inferred = infer_course_route(pools[0], low_info_fn=low_information)
        route_meta.update(inferred)
        if inferred["route_mode"] == "auto_routed" and inferred["routed_course"]:
            routed = inferred["routed_course"]
            boosted_pools = []
            for pool in pools:
                top_non_routed = [pt for pt in pool if normalize_course_code(
                    (pt.payload or {}).get("course")) != routed]
                routed_pts = [pt for pt in pool if normalize_course_code(
                    (pt.payload or {}).get("course")) == routed]
                # Keep routed course hits first, followed by top cross-course hits as fallback diversity.
                if len(routed_pts) >= 2 and inferred.get("confidence", 0.0) >= 0.65:
                    boosted_pools.append(routed_pts + top_non_routed)
                else:
                    boosted_pools.append(pool)
            pools = boosted_pools

    if route_info is not None:
        route_info.clear()
        route_info.update(route_meta)

    chosen, seen_ids = [], set()
    # Track (signature, relative_path) per asset_type so same-file incremental slides
    # use strict dedup while cross-file (.pdf vs .pptx) copies use overlap dedup.
    signatures_by_type: dict[str, list[tuple[set[str], str]]] = {}
    # Map canonical_slide_key -> index in `chosen` so a .pdf copy can upgrade an earlier .pptx copy.
    slide_index_by_type: dict[str, dict[tuple, int]] = {}
    pool_target = max(limit + 5, 12) if reranker is not None else limit

    def _is_pdf(path_str: str) -> bool:
        return path_str.casefold().endswith(".pdf")

    def take(point):
        identity = str(point.id)
        if identity in seen_ids:
            return False
        payload = point.payload or {}
        asset_type = str(payload.get("asset_type") or "text")
        rel_path = str(payload.get("relative_path") or "")
        sig = signature(payload.get("text", ""))
        existing_sigs = signatures_by_type.setdefault(asset_type, [])
        slide_map = slide_index_by_type.setdefault(asset_type, {})
        slide_key = canonical_slide_key(payload)

        normalized_payload = dict(payload)
        if normalized_payload.get("course"):
            normalized_payload["course"] = normalize_course_code(normalized_payload.get("course"))

        if slide_key is not None and slide_key in slide_map:
            prev_idx = slide_map[slide_key]
            prev_path = str(chosen[prev_idx].get("relative_path") or "")
            # Prefer .pdf over .pptx when both represent the exact same slide
            # (enables View Original Slide and preserves canonical PDF citations).
            if _is_pdf(rel_path) and not _is_pdf(prev_path):
                seen_ids.add(identity)
                chosen[prev_idx] = {
                    "number": chosen[prev_idx]["number"],
                    "score": max(float(chosen[prev_idx].get("score") or 0.0), float(point.score)),
                    **normalized_payload,
                }
            return False

        if any(near_duplicate(sig, existing_sig, same_file=(bool(rel_path) and rel_path == existing_path))
               for existing_sig, existing_path in existing_sigs):
            return False

        seen_ids.add(identity)
        existing_sigs.append((sig, rel_path))
        if slide_key is not None:
            slide_map[slide_key] = len(chosen)
        chosen.append({"number": len(chosen) + 1,
                      "score": point.score, **normalized_payload})
        return True

    # Reserve one distinct result for each subquestion before filling by whole-query rank.
    for pool in pools[1:]:
        if len(chosen) >= pool_target:
            break
        for point in pool:
            if take(point):
                break
    for pool in pools:
        for point in pool:
            if len(chosen) >= pool_target:
                break
            take(point)
        if len(chosen) >= pool_target:
            break

    if reranker is not None and len(chosen) > 1:
        return rerank_hits(
            question,
            chosen,
            reranker=reranker,
            top_k=limit,
            low_info_fn=low_information,
        )
    return chosen[:limit]
