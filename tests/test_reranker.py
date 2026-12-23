"""Unit and live ONNX tests for Stage 2 cross-encoder reranking and cross-format slide dedup."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from reranker import load_cross_encoder, rerank_hits
from retrieval_strategy import canonical_slide_key, low_information, near_duplicate, search, signature


class _FakeReranker:
    def __init__(self, scores_or_fn):
        self._scores_or_fn = scores_or_fn

    def rerank(self, _query: str, docs: list[str]):
        if callable(self._scores_or_fn):
            return iter(self._scores_or_fn(doc) for doc in docs)
        return iter(self._scores_or_fn)


class _BrokenReranker:
    def rerank(self, _query: str, _docs: list[str]):
        raise RuntimeError("onnx crash")


class _Vec(list):
    def tolist(self):
        return list(self)


class _FakeEmbedder:
    def query_embed(self, _q: str):
        yield _Vec([1.0, 0.0])


class _FakeQdrant:
    def __init__(self, points):
        self._points = points

    def query_points(self, **_kwargs):
        return SimpleNamespace(points=self._points)


class RerankerAndDedupTests(unittest.TestCase):
    def test_rerank_hits_promotes_best_passage_and_preserves_biencoder_score(self) -> None:
        hits = [
            {"number": 1, "score": 0.88, "text": "Outline: 1. Intro 2. Cache 3. Pipelining 4. Summary"},
            {"number": 2, "score": 0.85, "text": "Direct-mapped caches and set-associative caches are introduced as part of the memory hierarchy in lecture twenty-two."},
            {"number": 3, "score": 0.79, "text": "A cache hit requires the valid bit to be 1 and the stored tag to match the address tag."},
        ]
        # Suppose cross-encoder gives hit 3 the highest relevance
        ranked = rerank_hits(
            "What conditions must hold for a cache hit?",
            hits,
            reranker=_FakeReranker([2.0, 0.5, 8.7]),
            top_k=2,
            low_info_fn=low_information,
        )
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["number"], 1)
        self.assertEqual(ranked[0]["score"], 0.79, "Bi-encoder cosine score must stay untouched for guardrails")
        self.assertEqual(ranked[0]["rerank_score"], 8.7)
        self.assertIn("valid bit", ranked[0]["text"])
        # Low-info outline slide must stay below substantive hit 2 even with higher raw CE score
        self.assertIn("Direct-mapped caches", ranked[1]["text"])

    def test_rerank_hits_graceful_fallback_on_none_or_error(self) -> None:
        hits = [
            {"number": 1, "score": 0.81, "text": "Passage A"},
            {"number": 2, "score": 0.77, "text": "Passage B"},
        ]
        self.assertEqual([h["text"] for h in rerank_hits("q", hits, reranker=None, top_k=2)], ["Passage A", "Passage B"])
        self.assertEqual(
            [h["text"] for h in rerank_hits("q", hits, reranker=_BrokenReranker(), top_k=2)],
            ["Passage A", "Passage B"],
        )

    def test_cross_format_slide_dedup_collapses_pdf_pptx_and_keeps_figures(self) -> None:
        self.assertEqual(
            canonical_slide_key({"course": "CS2106", "relative_path": "Y2S1/CS2106/Annotated Slides/L1+-+Introduction.pdf", "unit_number": 33}),
            canonical_slide_key({"course": "CS2106", "relative_path": "Y2S1/CS2106/Lecture Slides/L1 - Introduction.pdf", "unit_number": 33}),
        )
        self.assertEqual(
            canonical_slide_key({"course": "CS1231S", "relative_path": "Y1S1/CS1231S/Lecture slides (PDF)/Lecture06_Relations.pdf", "unit_number": 24}),
            canonical_slide_key({"course": "CS1231S", "relative_path": "Y1S1/CS1231S/Lecture slides (PPT)/Lecture06_Relations_halffull.pptx", "unit_number": 24}),
        )

        # Overlap coefficient catches PDF with footer vs PPTX without footer
        pdf_sig = signature("CS2105 Lecture 4 Reliable Data Transfer service model uses rdt_send udt_send rdt_rcv deliver_data © CS2105 slide 21")
        pptx_sig = signature("Reliable Data Transfer service model uses rdt_send udt_send rdt_rcv deliver_data")
        self.assertTrue(near_duplicate(pdf_sig, pptx_sig))

        # Integration with search(): deduplicates PDF+PPTX duplicate text while keeping image asset + reranking
        points = [
            SimpleNamespace(id="1", score=0.88, payload={
                "course": "CS2100", "relative_path": "Y1S2/CS2100/Lect22_Cache1_full.pdf",
                "unit_type": "page", "unit_number": 28, "asset_type": "text",
                "text": "General introduction mentioning cache memory hierarchy and associativity concepts in computers.",
            }),
            SimpleNamespace(id="2", score=0.87, payload={
                "course": "CS2100", "relative_path": "Y1S2/CS2100/Lect22_Cache1_full.pptx",
                "unit_type": "slide", "unit_number": 28, "asset_type": "text",
                "text": "General introduction mentioning cache memory hierarchy and associativity concepts in computers.",
            }),
            SimpleNamespace(id="3", score=0.84, payload={
                "course": "CS2100", "relative_path": "Y1S2/CS2100/Lect22_Cache1_full.pdf",
                "unit_type": "page", "unit_number": 28, "asset_type": "image",
                "caption": "Direct-mapped cache diagram", "text": "Figure: Direct-mapped cache diagram",
            }),
            SimpleNamespace(id="4", score=0.80, payload={
                "course": "CS2100", "relative_path": "Y1S2/CS2100/Lect22_Cache1_full.pdf",
                "unit_type": "page", "unit_number": 29, "asset_type": "text",
                "text": "For a direct-mapped cache hit, the valid bit must be true and the stored tag must match.",
            }),
        ]
        # After dedup, 3 candidates remain (id 1, id 3 image, id 4); reranker promotes id 4 to #1
        results = search(
            _FakeQdrant(points),
            _FakeEmbedder(),
            "What conditions must hold for a cache hit?",
            course="CS2100",
            limit=3,
            auto_route=False,
            hybrid_rerank=False,
            reranker=_FakeReranker(lambda doc: 9.5 if "valid bit" in doc else 0.2),
        )
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["unit_number"], 29)
        self.assertEqual(results[0]["score"], 0.80)
        self.assertEqual(results[0]["rerank_score"], 9.5)
        self.assertTrue(any(r.get("asset_type") == "image" for r in results))

    def test_live_onnx_cross_encoder_promotes_exact_definition(self) -> None:
        ce = load_cross_encoder()
        hits = [
            {"number": 1, "score": 0.88, "text": "In this lecture we introduce balanced binary search trees such as AVL trees and Red-Black trees."},
            {"number": 2, "score": 0.82, "text": "An AVL tree satisfies the height-balance invariant: for every node v, |v.left.height - v.right.height| <= 1."},
        ]
        ranked = rerank_hits("What is the height-balance invariant of an AVL tree?", hits, reranker=ce, top_k=2)
        self.assertIn("|v.left.height - v.right.height| <= 1", ranked[0]["text"])
        self.assertEqual(ranked[0]["score"], 0.82)
        self.assertGreater(ranked[0]["rerank_score"], ranked[1]["rerank_score"])

        # Verify FastAPI serializer preserves rerank_score on SourceItem
        from api.routes_chat import _serialize_source
        serialized = _serialize_source({**ranked[0], "course": "CS2040C", "relative_path": "avl.pdf", "unit_type": "page", "unit_number": 22})
        self.assertEqual(serialized.score, 0.82)
        self.assertEqual(serialized.rerank_score, ranked[0]["rerank_score"])

    def test_ood_short_circuit_skips_cross_encoder_for_low_biencoder_scores(self) -> None:
        called = False

        class _SpyReranker:
            def rerank(self, _query: str, _docs: list[str]):
                nonlocal called
                called = True
                return iter([1.0, 2.0])

        ood_hits = [
            {"number": 1, "score": 0.42, "text": "Unrelated slide A about course syllabus."},
            {"number": 2, "score": 0.39, "text": "Unrelated slide B about lab grading."},
        ]
        out = rerank_hits("What is the height of the Eiffel Tower?", ood_hits, reranker=_SpyReranker(), top_k=2)
        self.assertFalse(called, "Cross-encoder must be skipped when max bi-encoder score < 0.55")
        self.assertEqual([h["score"] for h in out], [0.42, 0.39])

    def test_same_file_incremental_slides_kept_and_pdf_preferred_over_pptx(self) -> None:
        # 1. Incremental build slides in same PDF (p.21 subset of p.22) must NOT be collapsed
        p21 = signature("AVL tree node v is height balanced when left and right subtrees differ in height")
        p22 = signature("AVL tree node v is height balanced when left and right subtrees differ in height by at most one and every node satisfies invariant")
        self.assertTrue(near_duplicate(p21, p22, same_file=False))
        self.assertFalse(near_duplicate(p21, p22, same_file=True))

        # 2. When .pptx arrives before .pdf for the same canonical_slide_key, .pdf upgrades the slot
        points = [
            SimpleNamespace(id="pptx-18", score=0.86, payload={
                "course": "CS2100",
                "relative_path": "Y1S2/CS2100/Lecture Slides/Lect21_Pipelining2_full.pptx",
                "unit_type": "slide",
                "unit_number": 18,
                "asset_type": "text",
                "text": "Forwarding routes computed results directly from later pipeline stages to resolve RAW data hazards.",
            }),
            SimpleNamespace(id="pdf-18", score=0.84, payload={
                "course": "CS2100",
                "relative_path": "Y1S2/CS2100/Lecture Slides/Lect21_Pipelining2_full.pdf",
                "unit_type": "page",
                "unit_number": 18,
                "asset_type": "text",
                "text": "Forwarding routes computed results directly from later pipeline stages to resolve RAW data hazards.",
            }),
        ]
        results = search(
            _FakeQdrant(points),
            _FakeEmbedder(),
            "How does forwarding resolve RAW data hazards?",
            course="CS2100",
            limit=3,
            auto_route=False,
            hybrid_rerank=False,
            reranker=None,
        )
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["relative_path"].endswith(".pdf"))
        self.assertEqual(results[0]["score"], 0.86)


if __name__ == "__main__":
    unittest.main()
