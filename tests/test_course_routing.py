"""Unit tests for 3-tier course routing, hybrid reranking, and unfiltered guardrails."""

import unittest
from types import SimpleNamespace

from course_routing import extract_course_from_question, hybrid_rerank_points, infer_course_route
from guardrails import GuardrailAuditLog, check_retrieval_guardrails


def _pt(pid, course, score, text):
    return SimpleNamespace(id=pid, score=score, payload={"course": course, "text": text})


class CourseRoutingTests(unittest.TestCase):
    def test_tier1_extracts_single_explicit_course_code(self):
        self.assertEqual(extract_course_from_question("In CS2040C, what is Big O notation?"), "CS2040C")
        self.assertEqual(extract_course_from_question("Explain MA3220 standard linear ODE form."), "MA3220")
        self.assertIsNone(extract_course_from_question("What is Big O notation?"))
        # Ambiguous when two different course codes appear
        self.assertIsNone(extract_course_from_question("Compare CS2040C and CS3230 definitions of Big O."))

    def test_tier2_routes_confidently_when_one_course_dominates(self):
        pts = [
            _pt(1, "CS3235", 0.85, "Unrelated security mention of TCP."),
            _pt(2, "CS2105", 0.83, "TCP provides reliable transfer and flow control."),
            _pt(3, "CS2105", 0.82, "UDP provides unreliable transfer and no congestion control."),
            _pt(4, "CS2105", 0.80, "Transport layer TCP vs UDP comparison."),
            _pt(5, "CS2105", 0.79, "CS2105 transport layer protocols."),
        ]
        route = infer_course_route(pts)
        self.assertEqual(route["route_mode"], "auto_routed")
        self.assertEqual(route["routed_course"], "CS2105")
        self.assertGreaterEqual(route["confidence"], 0.55)

    def test_tier3_preserves_multi_course_when_ambiguous(self):
        pts = [
            _pt(1, "CS2040C", 0.84, "Big O notation upper bound."),
            _pt(2, "CS3230", 0.83, "Asymptotic complexity Big O."),
            _pt(3, "CS2040C", 0.81, "Big O example."),
            _pt(4, "CS3230", 0.80, "Big O theorem."),
        ]
        route = infer_course_route(pts)
        self.assertEqual(route["route_mode"], "multi_course")
        self.assertIsNone(route["routed_course"])

    def test_hybrid_rerank_promotes_exact_domain_match_over_slightly_higher_dense_distractor(self):
        q = "How do you negate the statement that John is 6 feet tall and weighs at least 200 pounds?"
        pts = [
            _pt(1, "GEX1014", 0.657, "A general essay about height, weight, and physical fitness norms."),
            _pt(2, "CS1231S", 0.648, "Write negations: John is 6 feet tall and he weighs at least 200 pounds. John is not 6 feet tall or he weighs less than 200 pounds."),
        ]
        reranked = hybrid_rerank_points(q, pts)
        self.assertEqual(reranked[0].id, 2)

    def test_unfiltered_relevance_guardrail_blocks_borderline_zero_overlap_and_logs_routing(self):
        audit = GuardrailAuditLog(persist=False)
        hits = [{"number": 1, "score": 0.69, "course": "CS2040C", "relative_path": "slides.pdf",
                 "text": "Binary search tree insertion takes O(h) time where h is height."}]
        route_info = {"requested_course": None, "routed_course": "CS2040C", "route_mode": "auto_routed", "confidence": 0.8}
        gate = check_retrieval_guardrails("How do I bake sourdough bread at home?", hits, audit=audit, route_info=route_info)
        self.assertFalse(gate["allowed"])
        self.assertEqual(gate["answer_kind"], "low_relevance_abstention")
        self.assertTrue(any(e["guardrail"] == "course_router" for e in audit.events))
        self.assertTrue(any(e["guardrail"] == "relevance_threshold" and e["action"] == "block" for e in audit.events))

    def test_course_normalization_merges_annotated_variants_in_counts_routing_and_filter(self):
        from api.state import RagState
        from course_routing import normalize_course_code
        from retrieval_strategy import search

        class _Vec(list):
            def tolist(self):
                return list(self)

        class _FakeEmbedding:
            def query_embed(self, _q):
                yield _Vec([1.0, 0.0])

        self.assertEqual(normalize_course_code("CS2100 (LabTA)"), "CS2100")
        self.assertEqual(normalize_course_code("CS2102 (Tentative)"), "CS2102")
        self.assertEqual(normalize_course_code("MA2104 (Tentative)"), "MA2104")
        self.assertEqual(normalize_course_code("GESS1025 (Tentative)"), "GESS1025")
        self.assertEqual(normalize_course_code("CS2103T"), "CS2103T")
        self.assertEqual(normalize_course_code(""), "")

        class _FacetClient:
            def __init__(self):
                self.last_filter = None
                self.facet_calls = 0
                self.raw_hits = [
                    SimpleNamespace(value="CS2100", count=2301),
                    SimpleNamespace(value="CS2100 (LabTA)", count=29),
                    SimpleNamespace(value="CS2102 (Tentative)", count=181),
                    SimpleNamespace(value="MA2104", count=500),
                    SimpleNamespace(value="MA2104 (Tentative)", count=40),
                ]

            def facet(self, _collection, key="course", limit=500, exact=True):
                self.facet_calls += 1
                return SimpleNamespace(hits=list(self.raw_hits))

            def query_points(self, **kwargs):
                self.last_filter = kwargs.get("query_filter")
                return SimpleNamespace(points=[
                    _pt("lab-1", "CS2100 (LabTA)", 0.89, "Lab TA notes on MIPS direct-mapped cache bit indexing and valid bits."),
                ])

        client = _FacetClient()
        state = RagState(
            embedding=_FakeEmbedding(),
            client=client,
            checkpoint={"processed": 3051},
            collection="chunks",
            storage_mode="local",
            startup_seconds=0.01,
        )

        # 1. Counts & aliases merge annotated variants AND hit in-memory cache (1 facet call total)
        self.assertEqual(state.course_counts(), {"CS2100": 2330, "CS2102": 181, "MA2104": 540})
        self.assertEqual(state.resolve_course_values("CS2100"), ["CS2100", "CS2100 (LabTA)"])
        self.assertEqual(state.resolve_course_values("CS2102"), ["CS2102 (Tentative)"])
        self.assertEqual(client.facet_calls, 1, "Repeated reads must hit in-memory facet cache")

        # 1b. Any write lock (upload/delete) auto-invalidates the cache
        with state.lock.write():
            client.raw_hits.append(SimpleNamespace(value="CS9999", count=10))
        self.assertEqual(state.course_counts()["CS9999"], 10)
        self.assertEqual(client.facet_calls, 2, "Write lock must auto-invalidate course facet cache")

        # 2. Filtered search uses MatchAny across merged raw course values and normalizes hit course badge
        hits = search(
            client,
            _FakeEmbedding(),
            "Explain MIPS cache indexing",
            "CS2100",
            3,
            auto_route=False,
            course_values=state.resolve_course_values("CS2100"),
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["course"], "CS2100")
        cond = client.last_filter.must[0]
        self.assertEqual(set(cond.match.any), {"CS2100", "CS2100 (LabTA)"})

        # 3. Tier 2 routing combines CS2100 + CS2100 (LabTA) votes as CS2100
        pts = [
            _pt("1", "CS2100", 0.88, "Direct-mapped cache valid bit and tag matching in computer organization."),
            _pt("2", "CS2100 (LabTA)", 0.85, "Lab TA guide to cache index bits and byte offset calculations in MIPS."),
            _pt("3", "CS2100", 0.83, "Pipeline forwarding resolves read-after-write data hazards in five-stage MIPS."),
        ]
        routed = infer_course_route(pts)
        self.assertEqual(routed["route_mode"], "auto_routed")
        self.assertEqual(routed["routed_course"], "CS2100")


if __name__ == "__main__":
    unittest.main()
