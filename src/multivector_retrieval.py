"""Two-layer Parent-Child / Multi-Vector retrieval: db_vector (Qdrant) -> db_text (SQLite).

Searches child vectors (chunk, sentence, hypothetical question, summary), aggregates
scores per ``parent_id``, hydrates the full original parent text from ``ParentStore``,
and applies the exact same hybrid lexical reranking, 3-tier course soft-boost routing,
low-information demotion, and near-duplicate filtering as ``retrieval_strategy.search()``.
"""

from types import SimpleNamespace
from typing import Any

from qdrant_client import models

from course_routing import extract_course_from_question, hybrid_rerank_points, infer_course_route
from observability import traced
from parent_store import ParentStore
from retrieval_strategy import embed_query, low_information, near_duplicate, signature, subqueries


def _aggregate_children_to_parents(
    child_points: list[Any],
    parent_store: ParentStore,
    multi_hit_bonus: float = 0.015,
) -> list[SimpleNamespace]:
    """Collapse multiple child vectors per parent_id into hydrated parent candidate points."""
    best_by_parent: dict[str, dict[str, Any]] = {}
    for pt in child_points:
        payload = pt.payload or {}
        pid = str(payload.get("parent_id") or payload.get("chunk_id") or pt.id)
        score = float(getattr(pt, "score", 0.0) or 0.0)
        rep_type = str(payload.get("rep_type") or "chunk")
        entry = best_by_parent.get(pid)
        if entry is None:
            best_by_parent[pid] = {
                "max_score": score,
                "matched_rep_type": rep_type,
                "rep_types": {rep_type},
                "hits": 1,
            }
        else:
            entry["hits"] += 1
            entry["rep_types"].add(rep_type)
            if score > entry["max_score"]:
                entry["max_score"] = score
                entry["matched_rep_type"] = rep_type

    hydrated = parent_store.get_parents(list(best_by_parent.keys()))
    parent_points: list[SimpleNamespace] = []
    for pid, stats in best_by_parent.items():
        parent_payload = hydrated.get(pid)
        if parent_payload is None:
            continue
        # Small bonus when multiple distinct representations (e.g., chunk + sentence) match the same parent
        bonus = multi_hit_bonus if len(stats["rep_types"]) >= 2 else 0.0
        combined_score = min(1.0, stats["max_score"] + bonus)
        payload_with_meta = {
            **parent_payload,
            "matched_rep_type": stats["matched_rep_type"],
            "matched_child_hits": stats["hits"],
        }
        parent_points.append(SimpleNamespace(id=pid, score=combined_score, payload=payload_with_meta))

    parent_points.sort(key=lambda p: p.score, reverse=True)
    return parent_points


@traced("multivector_retrieval")
def search_multivector(
    client: Any,
    parent_store: ParentStore,
    embedding: Any,
    question: str,
    course: str | None,
    limit: int,
    collection: str = "chunks_multivector",
    auto_route: bool = True,
    hybrid_rerank: bool = True,
    route_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Search db_vector child representations, hydrate from db_text, rerank, route, and return top-k parents."""
    queries = subqueries(question)
    effective_course = course.upper() if course else None
    route_meta: dict[str, Any] = {
        "requested_course": effective_course,
        "routed_course": effective_course,
        "route_mode": "explicit" if effective_course else "unfiltered",
        "top_courses": [],
    }
    if effective_course is None and auto_route:
        extracted = extract_course_from_question(question)
        if extracted:
            effective_course = extracted
            route_meta.update(routed_course=extracted, route_mode="extracted_from_question")

    course_filter = (
        models.Filter(must=[models.FieldCondition(key="course", match=models.MatchValue(value=effective_course))])
        if effective_course
        else None
    )
    # Over-fetch child vectors so we still get ~30-40 distinct parent chunks after parent_id aggregation
    child_limit = max(90, limit * 16)
    pools: list[list[Any]] = []
    for query in queries:
        vector = embed_query(embedding, query)
        raw_children = client.query_points(
            collection_name=collection,
            query=vector,
            query_filter=course_filter,
            limit=child_limit,
            with_payload=True,
        ).points
        parent_pts = _aggregate_children_to_parents(raw_children, parent_store)
        if hybrid_rerank:
            parent_pts = hybrid_rerank_points(query, parent_pts, low_info_fn=low_information)
        else:
            parent_pts = sorted(parent_pts, key=lambda p: low_information(p.payload.get("text", "")))
        pools.append(parent_pts)

    if effective_course is None and auto_route and pools:
        inferred = infer_course_route(pools[0], low_info_fn=low_information)
        route_meta.update(inferred)
        if inferred["route_mode"] == "auto_routed" and inferred["routed_course"]:
            routed = inferred["routed_course"]
            boosted_pools = []
            for pool in pools:
                top_non_routed = [pt for pt in pool if (pt.payload or {}).get("course", "").upper() != routed]
                routed_pts = [pt for pt in pool if (pt.payload or {}).get("course", "").upper() == routed]
                if len(routed_pts) >= 2 and inferred.get("confidence", 0.0) >= 0.65:
                    boosted_pools.append(routed_pts + top_non_routed)
                else:
                    boosted_pools.append(pool)
            pools = boosted_pools

    if route_info is not None:
        route_info.clear()
        route_info.update(route_meta)

    chosen: list[dict[str, Any]] = []
    signatures: list[set[str]] = []
    seen_ids: set[str] = set()

    def take(point: Any) -> bool:
        identity = str(point.id)
        sig = signature(point.payload.get("text", ""))
        if identity in seen_ids or any(near_duplicate(sig, existing) for existing in signatures):
            return False
        seen_ids.add(identity)
        signatures.append(sig)
        chosen.append({"number": len(chosen) + 1, "score": point.score, **point.payload})
        return True

    for pool in pools[1:]:
        if len(chosen) >= limit:
            break
        for point in pool:
            if take(point):
                break
    for pool in pools:
        for point in pool:
            if len(chosen) >= limit:
                return chosen
            take(point)
    return chosen
