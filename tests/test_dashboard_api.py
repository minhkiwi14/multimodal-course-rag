"""Tests for Phase 3A: read-only Evaluation, Latency Trace, and Guardrail Dashboard API."""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api.config import Settings
from api.server import create_app


def _write_run(base: Path, run_id: str, mode: str, records: list[dict], stage_summary: dict | None = None) -> None:
    folder = base / "top_k_balanced" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_id": "course_starter_v1",
        "mode": mode,
        "auto_route": mode == "unfiltered",
        "hybrid_rerank": mode == "unfiltered",
        "model": "qwen2.5:7b",
        "verifier_model": "qwen2.5:7b",
        "status": "complete",
        "k_values": [3, 5],
        "records": records,
    }
    (folder / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    if stage_summary is not None:
        (folder / "stage_latency_summary.json").write_text(json.dumps(stage_summary), encoding="utf-8")


class DashboardApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.exp_dir = Path(self.tmp.name) / "experiments"
        self.traces_dir = self.exp_dir / "traces"
        self.logs_file = self.exp_dir / "logs" / "guardrails.jsonl"
        self.traces_dir.mkdir(parents=True)
        self.logs_file.parent.mkdir(parents=True)

        evidence = [
            {"path": "Y2S1/CS2040C/L03a.pdf", "unit_type": "page", "unit_number": 21},
            {"path": "Y2S1/CS2040C/L03a.pdf", "unit_type": "page", "unit_number": 22},
        ]
        hit21 = {"relative_path": "Y2S1/CS2040C/L03a.pdf", "unit_type": "page", "unit_number": 21}
        hit22 = {"relative_path": "Y2S1/CS2040C/L03a.pdf", "unit_type": "page", "unit_number": 22}

        # Run A (baseline): k=3 finds 1/2 evidence pages (recall=0.5, withheld, 10s)
        _write_run(
            self.exp_dir,
            "20261210T010000_000000Z",
            "course",
            [
                {
                    "case": {"id": "q1", "course": "CS2040C", "question": "What is Big O?", "evidence": evidence},
                    "k": 3,
                    "position": 1,
                    "hits": [hit21],
                    "known_evidence_rank": 1,
                    "retrieval_seconds": 0.8,
                    "answer_seconds": 10.0,
                    "answer_kind": "withheld",
                    "answer": "Withheld",
                    "warnings": ["Unconfirmed"],
                }
            ],
            stage_summary={"by_k": {"3": {"metrics": {"local_chat_ms": {"mean": 4500.0}, "retrieval_ms": {"mean": 800.0}}}}},
        )

        # Run B (candidate): k=3 finds 2/2 evidence pages (recall=1.0, generated, 4s)
        _write_run(
            self.exp_dir,
            "20261211T020000_000000Z",
            "unfiltered",
            [
                {
                    "case": {"id": "q1", "course": "CS2040C", "question": "What is Big O?", "evidence": evidence},
                    "k": 3,
                    "position": 1,
                    "hits": [hit21, hit22],
                    "known_evidence_rank": 1,
                    "retrieval_seconds": 0.4,
                    "answer_seconds": 4.0,
                    "answer_kind": "generated",
                    "answer": "Big O is an asymptotic upper bound [1].",
                    "route_info": {"route_mode": "auto_routed", "routed_course": "CS2040C"},
                    "warnings": [],
                }
            ],
        )

        # One trace JSON
        trace_payload = {
            "trace_id": "trace1234abcd",
            "status": "ok",
            "spans": [
                {"span_id": "s1", "parent_span_id": None, "name": "retrieval", "started_at_utc": "2026-12-15T01:00:00Z", "duration_ms": 250.5, "status": "ok"},
                {"span_id": "s2", "parent_span_id": "s1", "name": "vector_search", "duration_ms": 120.2, "status": "ok"},
                {"span_id": "s3", "parent_span_id": None, "name": "local_chat", "duration_ms": 1800.0, "status": "ok", "metrics": {"ttft_ms": 310.0}},
            ],
        }
        (self.traces_dir / "20261215T010000_000000Z_trace1234abcd.json").write_text(json.dumps(trace_payload), encoding="utf-8")

        # Guardrail JSONL events
        events = [
            {"timestamp_utc": "2026-12-15T01:00:00Z", "layer": "input", "guardrail": "prompt_injection_input", "action": "block", "reason": "instruction_override", "details": {}},
            {"timestamp_utc": "2026-12-15T01:01:00Z", "layer": "input", "guardrail": "pii_redaction", "action": "redact", "reason": "masked_pii", "details": {"kinds": ["email:1"]}},
            {"timestamp_utc": "2026-12-15T01:02:00Z", "layer": "retrieval", "guardrail": "course_router", "action": "route", "reason": "auto_routed", "details": {"routed_course": "CS2040C"}},
        ]
        self.logs_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _client(self) -> TestClient:
        # Dashboard endpoints work even when warmup_on_startup=False (no Qdrant/Ollama needed!)
        settings = Settings(
            _env_file=None,
            experiments_dir=self.exp_dir,
            traces_dir=self.traces_dir,
            guardrails_log_file=self.logs_file,
            warmup_on_startup=False,
        )
        return TestClient(create_app(settings))

    def test_runs_list_detail_recall_and_diff(self):
        with self._client() as client:
            runs = client.get("/api/dashboard/runs").json()["runs"]
            self.assertEqual(len(runs), 2)
            # Sorted newest first: Run B then Run A
            self.assertEqual(runs[0]["run_id"], "20261211T020000_000000Z")
            self.assertEqual(runs[0]["by_k"][0]["recall_at_k"], 1.0)
            self.assertEqual(runs[0]["by_k"][0]["mrr_at_k"], 1.0)
            self.assertEqual(runs[1]["by_k"][0]["recall_at_k"], 0.5)
            self.assertEqual(runs[1]["by_k"][0]["stage_means_ms"]["local_chat"], 4500.0)

            detail = client.get("/api/dashboard/runs/20261211T020000_000000Z").json()
            self.assertEqual(detail["cases"][0]["routed_course"], "CS2040C")
            self.assertEqual(detail["cases"][0]["recall_at_k"], 1.0)

            diff = client.get("/api/dashboard/diff", params={"run_a": "20261210T010000_000000Z", "run_b": "20261211T020000_000000Z"}).json()
            self.assertEqual(diff["delta_delivered_rate"], 1.0)
            self.assertEqual(diff["delta_answer_median_s"], -6.0)
            self.assertEqual(diff["cases"][0]["kind_a"], "withheld")
            self.assertEqual(diff["cases"][0]["kind_b"], "generated")

            # Security & 404 checks
            self.assertEqual(client.get("/api/dashboard/runs/nonexistent").status_code, 404)
            self.assertEqual(client.get("/api/dashboard/runs/..evil").status_code, 404)

    def test_traces_and_guardrails_endpoints(self):
        with self._client() as client:
            traces = client.get("/api/dashboard/traces").json()
            self.assertEqual(traces["total_traces"], 1)
            self.assertEqual(traces["traces"][0]["trace_id"], "trace1234abcd")
            self.assertEqual(traces["traces"][0]["total_root_ms"], 2050.5)
            self.assertEqual(traces["stage_mean_ms"]["vector_search"], 120.2)

            detail = client.get("/api/dashboard/traces/trace1234abcd").json()
            self.assertEqual(len(detail["spans"]), 3)
            self.assertEqual(detail["spans"][2]["metrics"]["ttft_ms"], 310.0)
            self.assertEqual(client.get("/api/dashboard/traces/missing").status_code, 404)

            gr_all = client.get("/api/dashboard/guardrails").json()
            self.assertEqual(gr_all["total_events"], 3)
            self.assertEqual(gr_all["by_layer"]["input"], 2)
            self.assertEqual(gr_all["by_action"]["block"], 1)

            gr_filtered = client.get("/api/dashboard/guardrails", params={"layer": "input", "action": "block"}).json()
            self.assertEqual(len(gr_filtered["recent_events"]), 1)
            self.assertEqual(gr_filtered["recent_events"][0]["reason"], "instruction_override")


class RealArtifactsDashboardTests(unittest.TestCase):
    """Read-only smoke test over the real experiments/ folder (never writes or loads Qdrant)."""

    def test_real_experiments_runs_traces_and_guardrails_parse_cleanly(self):
        settings = Settings(_env_file=None, warmup_on_startup=False)
        with TestClient(create_app(settings)) as client:
            runs = client.get("/api/dashboard/runs").json()["runs"]
            self.assertGreaterEqual(len(runs), 2)
            # Every run has valid by_k metrics including recall_at_k and mrr_at_k
            for run in runs:
                self.assertTrue(run["by_k"])
            # Diff the two latest real runs
            diff = client.get("/api/dashboard/diff", params={"run_a": runs[1]["run_id"], "run_b": runs[0]["run_id"]})
            self.assertEqual(diff.status_code, 200)
            self.assertGreater(len(diff.json()["cases"]), 0)

            traces = client.get("/api/dashboard/traces").json()
            self.assertGreater(traces["total_traces"], 0)

            guardrails = client.get("/api/dashboard/guardrails").json()
            self.assertGreater(guardrails["total_events"], 0)


if __name__ == "__main__":
    unittest.main()
