"""Tests for the FastAPI backend core (Phase 0).

All tests inject a fake RAG state and a mocked Ollama transport, so they never load
the 56k-point index, ONNX weights, or a live LLM. One optional integration test
exercises the real index when RAG_API_INTEGRATION=1.
"""

import os
import threading
import time
import unittest
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from api.config import Settings
from api.ollama import OllamaProbe
from api.server import create_app
from api.state import RagState, ReadWriteLock


class FakeQdrant:
    def __init__(self, points=3, courses=None):
        self.points = points
        self.courses = courses or {"CS2105": 2, "CS2040C": 1}
        self.closed = False

    def count(self, collection, exact=True):
        if self.closed:
            raise RuntimeError("client closed")
        return SimpleNamespace(count=self.points)

    def facet(self, collection, key, limit, exact=True):
        return SimpleNamespace(hits=[SimpleNamespace(value=c, count=n) for c, n in self.courses.items()])

    def close(self):
        self.closed = True


def fake_state(points=3, expected=3, courses=None):
    return RagState(embedding=object(), client=FakeQdrant(points, courses), checkpoint={"processed": expected},
                    collection="chunks", storage_mode="local", startup_seconds=0.01)


def ollama_transport(models=("qwen2.5:7b",), fail=False):
    def handler(request: httpx.Request) -> httpx.Response:
        if fail:
            raise httpx.ConnectError("refused", request=request)
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": name} for name in models]})
    return httpx.MockTransport(handler)


def build_client(state=None, factory=None, models=("qwen2.5:7b",), ollama_fail=False, **settings_overrides):
    settings = Settings(_env_file=None, **settings_overrides)
    probe = OllamaProbe(settings.ollama_base_url,
                        transport=ollama_transport(models, ollama_fail))
    factory = factory or (
        lambda _settings: state if state is not None else fake_state())
    return TestClient(create_app(settings, state_factory=factory, ollama_probe=probe))


class HealthEndpointTests(unittest.TestCase):
    def test_liveness_never_depends_on_index(self):
        with self.assertLogs("api", level="ERROR"):
            with build_client(factory=lambda s: (_ for _ in ()).throw(RuntimeError("boom"))) as client:
                response = client.get("/api/health/live")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "alive"})

    def test_health_ok_when_index_and_models_ready(self):
        with build_client() as client:
            body = client.get("/api/health").json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["index"], {"status": "ok", "storage_mode": "local", "points": 3,
                                         "expected_points": 3, "startup_seconds": 0.01, "detail": None})
        self.assertEqual(body["ollama"]["missing_models"], [])

    def test_health_degraded_but_200_when_ollama_unreachable(self):
        with build_client(ollama_fail=True) as client:
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "degraded")
        self.assertEqual(response.json()["ollama"]["status"], "unavailable")
        self.assertIn("Cannot reach Ollama",
                      response.json()["ollama"]["detail"])

    def test_health_reports_missing_models(self):
        with build_client(models=("qwen2.5:3b",), default_model="qwen2.5:7b", verifier_model="qwen2.5:7b") as client:
            body = client.get("/api/health").json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["ollama"]["missing_models"], ["qwen2.5:7b"])

    def test_health_degraded_when_point_count_drifts(self):
        with build_client(state=fake_state(points=2, expected=3)) as client:
            body = client.get("/api/health").json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["index"]["status"], "degraded")

    def test_startup_failure_keeps_server_up_and_returns_503(self):
        def broken(_settings):
            raise RuntimeError(
                "Embedding model does not match the index manifest")
        with self.assertLogs("api", level="ERROR") as logs:
            with build_client(factory=broken) as client:
                response = client.get("/api/health")
        self.assertIn("Failed to initialise RAG state", logs.output[0])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "unavailable")
        self.assertIn("does not match the index manifest",
                      response.json()["index"]["detail"])

    def test_warmup_disabled_reports_unavailable(self):
        calls = []
        with build_client(factory=lambda s: calls.append(s), warmup_on_startup=False) as client:
            response = client.get("/api/health")
        self.assertEqual(calls, [])
        self.assertEqual(response.status_code, 503)
        self.assertIn("Warm-up disabled", response.json()["index"]["detail"])


class CoursesEndpointTests(unittest.TestCase):
    def test_courses_sorted_with_totals(self):
        state = fake_state(courses={"MA3220": 5, "CS2105": 2, "CS2040C": 1})
        with build_client(state=state) as client:
            body = client.get("/api/courses").json()
        self.assertEqual(body["total_courses"], 3)
        self.assertEqual(body["total_chunks"], 8)
        self.assertEqual([c["course"] for c in body["courses"]], [
                         "CS2040C", "CS2105", "MA3220"])

    def test_courses_503_when_index_unavailable(self):
        with build_client(warmup_on_startup=False) as client:
            response = client.get("/api/courses")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Warm-up disabled", response.json()["detail"])


class AppBehaviourTests(unittest.TestCase):
    def test_request_id_is_echoed_or_generated_with_timing(self):
        with build_client() as client:
            echoed = client.get("/api/health/live",
                                headers={"X-Request-ID": "abc123"})
            generated = client.get("/api/health/live")
        self.assertEqual(echoed.headers["X-Request-ID"], "abc123")
        self.assertEqual(len(generated.headers["X-Request-ID"]), 32)
        self.assertGreaterEqual(
            float(generated.headers["X-Process-Time-Ms"]), 0)

    def test_cors_allows_vite_dev_origin_only(self):
        preflight = {"Access-Control-Request-Method": "GET"}
        with build_client() as client:
            allowed = client.options(
                "/api/health", headers={"Origin": "http://localhost:5173", **preflight})
            denied = client.options(
                "/api/health", headers={"Origin": "http://evil.example", **preflight})
        self.assertEqual(allowed.headers.get(
            "access-control-allow-origin"), "http://localhost:5173")
        self.assertNotIn("access-control-allow-origin", denied.headers)

    def test_state_is_closed_on_shutdown(self):
        state = fake_state()
        with build_client(state=state) as client:
            client.get("/api/health/live")
            self.assertFalse(state.client.closed)
        self.assertTrue(state.client.closed)

    def test_openapi_contract_lists_endpoints(self):
        with build_client() as client:
            paths = client.get("/api/openapi.json").json()["paths"]
        self.assertTrue({"/api/health", "/api/health/live",
                        "/api/courses"} <= set(paths))


class SettingsTests(unittest.TestCase):
    def test_env_overrides_and_qdrant_url_alias(self):
        keys = {"RAG_PORT": "9001", "QDRANT_URL": "http://localhost:6333",
                "RAG_WARMUP_ON_STARTUP": "false"}
        previous = {k: os.environ.get(k) for k in keys}
        os.environ.update(keys)
        try:
            settings = Settings(_env_file=None)
        finally:
            for key, value in previous.items():
                os.environ.pop(
                    key, None) if value is None else os.environ.__setitem__(key, value)
        self.assertEqual(settings.port, 9001)
        self.assertEqual(settings.qdrant_url, "http://localhost:6333")
        self.assertFalse(settings.warmup_on_startup)
        self.assertEqual(Settings(_env_file=None).host, "127.0.0.1")

    def test_invalid_port_rejected(self):
        with self.assertRaises(ValueError):
            Settings(_env_file=None, port=70000)


class ReadWriteLockTests(unittest.TestCase):
    def test_readers_share_access(self):
        lock, inside, peak = ReadWriteLock(), [0], [0]
        guard = threading.Lock()

        def reader():
            with lock.read():
                with guard:
                    inside[0] += 1
                    peak[0] = max(peak[0], inside[0])
                time.sleep(0.05)
                with guard:
                    inside[0] -= 1

        threads = [threading.Thread(target=reader) for _ in range(4)]
        [t.start() for t in threads]
        [t.join(2) for t in threads]
        self.assertGreater(peak[0], 1)

    def test_writer_is_exclusive_and_preferred(self):
        lock, events = ReadWriteLock(), []
        reader_entered = threading.Event()

        def first_reader():
            with lock.read():
                reader_entered.set()
                time.sleep(0.1)
                events.append("reader1-done")

        def writer():
            with lock.write():
                events.append("writer")

        def late_reader():
            with lock.read():
                events.append("reader2")

        t1 = threading.Thread(target=first_reader)
        t1.start()
        reader_entered.wait(1)
        t2 = threading.Thread(target=writer)
        t2.start()
        time.sleep(0.02)  # writer is now waiting
        t3 = threading.Thread(target=late_reader)
        t3.start()
        for thread in (t1, t2, t3):
            thread.join(2)
        # Writer waits for the active reader, and the late reader waits for the writer.
        self.assertEqual(events, ["reader1-done", "writer", "reader2"])


@unittest.skipUnless(os.environ.get("RAG_API_INTEGRATION") == "1", "set RAG_API_INTEGRATION=1 to load the real index")
class RealIndexIntegrationTests(unittest.TestCase):
    def test_real_index_health_and_courses(self):
        settings = Settings(_env_file=None)
        probe = OllamaProbe(settings.ollama_base_url,
                            transport=ollama_transport())
        with TestClient(create_app(settings, ollama_probe=probe)) as client:
            health = client.get("/api/health").json()
            courses = client.get("/api/courses").json()
        self.assertEqual(health["index"]["status"], "ok")
        self.assertEqual(health["index"]["points"],
                         health["index"]["expected_points"])
        self.assertEqual(courses["total_chunks"], health["index"]["points"])
        self.assertGreater(courses["total_courses"], 10)


if __name__ == "__main__":
    unittest.main()
