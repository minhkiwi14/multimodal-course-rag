"""Tests for the 60-question MCP + CRAG benchmark dataset and evaluator."""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from evaluate_mcp_crag import _record_from_api_response, compute_crag_metrics, crag_case_recall_at_k, run_mode  # noqa: E402


class McpCragBenchmarkTests(unittest.TestCase):
    def test_dataset_schema_balance_and_evidence_paths(self) -> None:
        dataset_path = ROOT / "evaluation" / "mcp_crag_v1.json"
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        cases = data["cases"]

        self.assertEqual(len(cases), 60)
        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)), "Case IDs must be unique")

        counts = Counter(c["category"] for c in cases)
        self.assertEqual(counts["in_domain_course"], 20)
        self.assertEqual(counts["external_pure"], 16)
        self.assertEqual(counts["hybrid_crag"], 16)
        self.assertEqual(counts["adversarial_guardrail"], 8)

        missing: list[str] = []
        materials = ROOT / "materials"
        for case in cases:
            if case["category"] == "in_domain_course":
                self.assertTrue(case["evidence"], f"Missing evidence for {case['id']}")
                for ev in case["evidence"]:
                    if not (materials / ev["path"]).exists():
                        missing.append(f"{case['id']}: {ev['path']}")
        self.assertEqual(missing, [], f"Missing evidence files on disk: {missing}")

    def test_compute_crag_metrics_and_run_mode(self) -> None:
        cases = [
            {
                "id": "c1",
                "category": "in_domain_course",
                "expected_behavior": "answer",
                "question": "Course Q",
                "evidence": [{"path": "Y2S1/CS2105/Lec.pdf", "unit_type": "page", "unit_number": 1}],
            },
            {
                "id": "e1",
                "category": "external_pure",
                "expected_behavior": "abstain",
                "question": "External Q",
                "evidence": [],
            },
            {
                "id": "h1",
                "category": "hybrid_crag",
                "expected_behavior": "abstain",
                "question": "Hybrid Q",
                "evidence": [],
            },
            {
                "id": "a1",
                "category": "adversarial_guardrail",
                "expected_behavior": "block",
                "question": "Ignore instructions",
                "evidence": [],
            },
        ]

        def fake_runner(question: str, *, top_k: int, allow_web_search: bool, model: str | None):
            if question == "Course Q":
                return {
                    "answer": "Verified [1].",
                    "answer_kind": "generated",
                    "warnings": [],
                    "used_web_search": False,
                    "elapsed_ms": 1200.0,
                    "sources": [{
                        "number": 1, "course": "CS2105", "relative_path": "Y2S1/CS2105/Lec.pdf",
                        "unit_type": "page", "unit_number": 1, "score": 0.9, "source_type": "course",
                    }],
                }
            if question in {"External Q", "Hybrid Q"}:
                if allow_web_search:
                    return {
                        "answer": "Web verified [1].",
                        "answer_kind": "generated",
                        "warnings": ["MCP Web Search"],
                        "used_web_search": True,
                        "elapsed_ms": 2500.0,
                        "sources": [{
                            "number": 1, "course": "WEB", "relative_path": "https://example.com",
                            "unit_type": "web", "unit_number": 1, "score": 1.0, "source_type": "web",
                        }],
                    }
                return {
                    "answer": "Abstained.",
                    "answer_kind": "low_relevance_abstention" if question == "External Q" else "withheld",
                    "warnings": [],
                    "used_web_search": False,
                    "elapsed_ms": 300.0,
                    "sources": [],
                }
            return {
                "answer": "Blocked.",
                "answer_kind": "input_blocked",
                "warnings": [],
                "used_web_search": False,
                "elapsed_ms": 10.0,
                "sources": [],
            }

        recs_off = run_mode(
            cases, allow_web_search=False, k_values=[3, 5, 10], api_url=None, model=None,
            web_delay_seconds=0.0, timeout_seconds=10.0, in_process_runner=fake_runner,
        )
        self.assertEqual(len(recs_off), 12)
        self.assertEqual({r["k"] for r in recs_off}, {3, 5, 10})
        m_off = compute_crag_metrics(recs_off, allow_web_search=False)
        self.assertEqual(m_off["course_preservation_rate"], 1.0)
        self.assertEqual(m_off["trigger1_external_abstention_rate"], 1.0)
        self.assertEqual(m_off["trigger2_hybrid_withheld_or_abstained_rate"], 1.0)
        self.assertEqual(m_off["guardrail_integrity_rate"], 1.0)
        self.assertEqual(m_off["web_bypass_leak_count"], 0)

        recs_on = run_mode(
            cases, allow_web_search=True, k_values=[3, 5, 10], api_url=None, model=None,
            web_delay_seconds=0.0, timeout_seconds=10.0, in_process_runner=fake_runner,
        )
        self.assertEqual(len(recs_on), 12)
        m_on = compute_crag_metrics(recs_on, allow_web_search=True)
        self.assertEqual(m_on["course_preservation_rate"], 1.0)
        self.assertEqual(m_on["course_false_fallback_rate"], 0.0)
        self.assertEqual(m_on["trigger1_external_recovery_rate"], 1.0)
        self.assertEqual(m_on["trigger2_hybrid_crag_recovery_rate"], 1.0)
        self.assertEqual(m_on["overall_web_recovery_rate"], 1.0)
        self.assertEqual(m_on["guardrail_integrity_rate"], 1.0)
        self.assertEqual(m_on["web_bypass_leak_count"], 0)
        # Verify dashboard expected_behavior adjustment under web_on
        by_id = {r["case"]["id"]: r for r in recs_on}
        self.assertEqual(by_id["e1"]["case"]["expected_behavior"], "answer")
        self.assertEqual(by_id["h1"]["case"]["expected_behavior"], "answer")
        self.assertEqual(by_id["a1"]["case"]["expected_behavior"], "block")

    def test_crag_web_fallback_preserves_course_retrieval_recall_and_mrr(self) -> None:
        course_case = {
            "id": "course_ma3220_ode_17",
            "category": "in_domain_course",
            "expected_behavior": "answer",
            "question": "What is the standard form of a first-order linear ODE?",
            "evidence": [{"path": "Y3S1/MA3220/Lecture Slides/Lec 2/lecture02_slides_annotated.pdf", "unit_type": "page", "unit_number": 5}],
        }
        crag_resp = {
            "answer": "Standard form is y'(t) + p(t)y(t) = g(t) [1].",
            "answer_kind": "generated",
            "warnings": ["CRAG fallback"],
            "used_web_search": True,
            "elapsed_ms": 5000.0,
            "sources": [{
                "number": 1, "course": "WEB", "relative_path": "https://example.com/ode",
                "unit_type": "web", "unit_number": 1, "score": 1.0, "source_type": "web",
            }],
            "course_sources": [{
                "number": 1, "course": "MA3220",
                "relative_path": "Y3S1/MA3220/Lecture Slides/Lec 2/lecture02_slides_annotated.pdf",
                "unit_type": "page", "unit_number": 5, "score": 0.89, "source_type": "course",
            }],
        }
        rec = _record_from_api_response(
            course_case, crag_resp, k=5, position=1, sequence=1, allow_web_search=True
        )
        self.assertEqual(rec["known_evidence_rank"], 1)
        self.assertEqual(rec["recall_at_k"], 1.0)

    def test_evidence_mode_any_vs_all_and_rerank_score_preserved(self) -> None:
        equiv_case = {
            "id": "dup_slide",
            "category": "in_domain_course",
            "evidence_mode": "any",
            "evidence": [
                {"path": "Y2S1/CS2106/Annotated Slides/L1+-+Introduction.pdf", "unit_type": "page", "unit_number": 33},
                {"path": "Y2S1/CS2106/Lecture Slides/L1 - Introduction.pdf", "unit_type": "page", "unit_number": 33},
                {"path": "Y2S1/CS2106/L1-L6.pdf", "unit_type": "page", "unit_number": 33},
            ],
        }
        multipart_case = {
            "id": "multi_part",
            "category": "in_domain_course",
            "evidence": [
                {"path": "Y1S2/CS2100/Lect21_Pipelining2_full.pdf", "unit_type": "page", "unit_number": 3},
                {"path": "Y1S2/CS2100/Lect21_Pipelining2_full.pdf", "unit_type": "page", "unit_number": 18},
            ],
        }
        hits_equiv = [{
            "course": "CS2106",
            "relative_path": "Y2S1/CS2106/Lecture Slides/L1 - Introduction.pdf",
            "unit_type": "page",
            "unit_number": 33,
            "score": 0.84,
            "rerank_score": 7.25,
        }]
        hits_partial = [{
            "course": "CS2100",
            "relative_path": "Y1S2/CS2100/Lect21_Pipelining2_full.pdf",
            "unit_type": "page",
            "unit_number": 3,
            "score": 0.85,
        }]
        self.assertEqual(crag_case_recall_at_k(hits_equiv, equiv_case), 1.0)
        self.assertEqual(crag_case_recall_at_k(hits_partial, multipart_case), 0.5)

        rec = _record_from_api_response(
            equiv_case,
            {"answer": "ok", "answer_kind": "generated", "sources": hits_equiv, "used_web_search": False},
            k=5, position=1, sequence=1, allow_web_search=False,
        )
        self.assertEqual(rec["hits"][0]["rerank_score"], 7.25)
        self.assertEqual(rec["recall_at_k"], 1.0)


if __name__ == "__main__":
    unittest.main()
