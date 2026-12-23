"""Tests for Phase 1: live incremental ingestion engine and FastAPI ingestion routes.

Uses a real in-memory Qdrant collection (``QdrantClient(":memory:")``) and a
temporary directory so the production 56,245-point index is never modified.
"""

import io
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from api.config import Settings
from api.ollama import OllamaProbe
from api.server import create_app
from api.state import RagState
from index_chunks import COLLECTION, DIMENSIONS, write_json
from ingest_incremental import IngestMetadata, IngestionError, sanitize_filename


class WordTokenizer:
    """Simple deterministic tokenizer: 1 word = 1 token (lets tests trigger >512 splits easily)."""

    def encode(self, text: str):
        return SimpleNamespace(ids=text.split())


class FakeEmbedding:
    """Deterministic 384-d embedder with an attached tokenizer."""

    def __init__(self) -> None:
        self.tokenizer = WordTokenizer()

    def embed(self, texts, batch_size=16):
        for text in texts:
            vec = [0.0] * DIMENSIONS
            vec[hash(text) % DIMENSIONS] = 1.0
            yield vec


def build_memory_state(index_dir: Path) -> RagState:
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=DIMENSIONS, distance=models.Distance.COSINE),
    )
    checkpoint = {"processed": 0, "truncated": 0, "complete": True}
    write_json(index_dir / "checkpoint.json", checkpoint)
    return RagState(
        embedding=FakeEmbedding(),
        client=client,
        checkpoint=checkpoint,
        collection=COLLECTION,
        storage_mode="local",
        startup_seconds=0.01,
    )


def mock_ollama() -> OllamaProbe:
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200, json={"models": [{"name": "qwen2.5:7b"}]})
    )
    return OllamaProbe("http://127.0.0.1:11434", transport=transport)


def wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/ingest/jobs/{job_id}").json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def make_docx_bytes(paragraph_text: str) -> bytes:
    buf = io.BytesIO()
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{paragraph_text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return buf.getvalue()


def make_pptx_bytes(slides_text: list[str]) -> bytes:
    buf = io.BytesIO()
    p_ns = "http://schemas.openxmlformats.org/presentationml/2006/main"
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    sld_ids = "".join(
        f'<p:sldId id="{256 + i}" r:id="rId{i + 1}"/>' for i in range(len(slides_text)))
    rels = "".join(
        f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i + 1}.xml"/>'
        for i in range(len(slides_text))
    )
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(
            "ppt/presentation.xml",
            f'<p:presentation xmlns:p="{p_ns}" xmlns:r="{r_ns}"><p:sldIdLst>{sld_ids}</p:sldIdLst></p:presentation>',
        )
        archive.writestr(
            "ppt/_rels/presentation.xml.rels",
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>',
        )
        for i, text in enumerate(slides_text, 1):
            archive.writestr(
                f"ppt/slides/slide{i}.xml",
                f'<p:sld xmlns:p="{p_ns}" xmlns:a="{a_ns}"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>',
            )
    return buf.getvalue()


class ValidationTests(unittest.TestCase):
    def test_sanitize_filename_blocks_traversal_and_bad_extensions(self):
        self.assertEqual(sanitize_filename(
            "../../notes/lec 1.pdf"), "lec 1.pdf")
        self.assertEqual(sanitize_filename(
            "slides@v2!.pptx"), "slides_v2.pptx")
        for bad in ("", "malware.exe", "script.py", "..", ".hidden"):
            with self.assertRaises(IngestionError):
                sanitize_filename(bad)

    def test_metadata_normalization_and_validation(self):
        meta = IngestMetadata(course="cs2040c", year="y2",
                              semester="s1", doc_type="Lecture").normalized()
        self.assertEqual((meta.course, meta.year, meta.semester,
                         meta.doc_type), ("CS2040C", "Y2", "S1", "lecture"))
        for bad in (
            IngestMetadata(course="X"),
            IngestMetadata(course="../bad"),
            IngestMetadata(course="CS2040C", year="2026"),
            IngestMetadata(course="CS2040C", semester="FALL"),
            IngestMetadata(course="CS2040C", doc_type="exam_leak"),
        ):
            with self.assertRaises(IngestionError):
                bad.normalized()


class IngestionApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.index_dir = self.root / "index"
        self.uploads_dir = self.root / "uploads"
        self.index_dir.mkdir()
        self.uploads_dir.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _client(self, max_upload_mb: int = 50, warmup: bool = True) -> TestClient:
        settings = Settings(
            _env_file=None,
            index_dir=self.index_dir,
            uploads_dir=self.uploads_dir,
            max_upload_mb=max_upload_mb,
            warmup_on_startup=warmup,
        )
        return TestClient(
            create_app(
                settings,
                state_factory=lambda s: build_memory_state(s.index_dir),
                ollama_probe=mock_ollama(),
            )
        )

    def test_upload_markdown_end_to_end_and_delete(self):
        content = b"# Big O Notes\n\nT(n) = O(f(n)) if there exist positive constants c and n0.\n"
        with self._client() as client:
            resp = client.post(
                "/api/ingest/upload",
                files={"file": ("big_o_notes.md", content, "text/markdown")},
                data={"course": "CS2040C", "year": "Y2",
                      "semester": "S1", "doc_type": "notes"},
            )
            self.assertEqual(resp.status_code, 202)
            accepted = resp.json()
            self.assertEqual(accepted["course"], "CS2040C")
            self.assertEqual(accepted["relative_path"],
                             "uploads/CS2040C/big_o_notes.md")

            job = wait_for_job(client, accepted["job_id"])
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["step"], "completed")
            self.assertEqual(job["progress"], 1.0)
            self.assertEqual(job["result"]["chunks_created"], 1)
            file_id = job["result"]["file_id"]

            # Health, courses, and corpus all reflect the new vector and matching checkpoint.
            health = client.get("/api/health").json()
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["index"]["points"], 1)
            self.assertEqual(health["index"]["expected_points"], 1)

            corpus = client.get("/api/ingest/corpus").json()
            self.assertEqual(corpus["total_chunks"], 1)
            self.assertEqual(corpus["uploaded_files_count"], 1)
            self.assertEqual(corpus["uploaded_files"][0]["file_id"], file_id)

            # Checkpoint on disk was updated atomically.
            ckpt = json.loads(
                (self.index_dir / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(ckpt["processed"], 1)

            # Delete removes vector, manifest record, and stored file cleanly.
            deleted = client.delete(f"/api/ingest/files/{file_id}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(deleted.json()["vectors_removed"], 1)
            self.assertEqual(client.get(
                "/api/ingest/corpus").json()["total_chunks"], 0)
            self.assertEqual(client.get("/api/health").json()
                             ["index"]["points"], 0)
            self.assertFalse(
                (self.uploads_dir / "CS2040C" / "big_o_notes.md").exists())

            # Deleting again returns 404.
            self.assertEqual(client.delete(
                f"/api/ingest/files/{file_id}").status_code, 404)

    def test_stage2_token_safety_splitting_on_dense_chunk(self):
        # 600 short 1-char words = 1,199 chars (fits 1,200-char Stage-1 chunk) but 600 > 512 tokens!
        dense_text = (" ".join(["x"] * 600)).encode("utf-8")
        with self._client() as client:
            resp = client.post(
                "/api/ingest/upload",
                files={"file": ("dense_math.txt", dense_text, "text/plain")},
                data={"course": "MA1521"},
            )
            self.assertEqual(resp.status_code, 202)
            job = wait_for_job(client, resp.json()["job_id"])
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["result"]["split_chunks"], 1)
            self.assertGreaterEqual(job["result"]["chunks_created"], 2)

    def test_docx_and_pptx_ingestion_with_empty_slide_warning(self):
        docx_bytes = make_docx_bytes(
            "TCP provides reliable data transfer and congestion control.")
        pptx_bytes = make_pptx_bytes(
            ["Slide 1: Eigenvalues satisfy Av = lambda v.", "   "])
        with self._client() as client:
            r1 = client.post(
                "/api/ingest/upload",
                files={"file": (
                    "net.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
                data={"course": "CS2105", "doc_type": "lecture"},
            )
            r2 = client.post(
                "/api/ingest/upload",
                files={"file": (
                    "eigen.pptx", pptx_bytes, "application/vnd.openxmlformats-officedocument.presentationml.presentation")},
                data={"course": "MA1522", "doc_type": "lecture"},
            )
            j1 = wait_for_job(client, r1.json()["job_id"])
            j2 = wait_for_job(client, r2.json()["job_id"])
            self.assertEqual(j1["status"], "completed")
            self.assertEqual(j2["status"], "completed")
            self.assertEqual(j2["result"]["empty_units"], 1)
            self.assertTrue(any("empty" in w.lower()
                            for w in j2["result"]["warnings"]))
            self.assertEqual(
                len(client.get("/api/ingest/jobs").json()["jobs"]), 2)

    def test_duplicate_rejected_unless_replace_true(self):
        v1 = b"Version 1 of cache notes: valid bit and tag must match."
        v2 = b"Version 2 of cache notes: valid bit and tag must match in direct-mapped cache."
        with self._client() as client:
            r1 = client.post(
                "/api/ingest/upload", files={"file": ("cache.txt", v1)}, data={"course": "CS2100"})
            wait_for_job(client, r1.json()["job_id"])

            # Same filename without replace -> 409 Conflict
            dup = client.post(
                "/api/ingest/upload", files={"file": ("cache.txt", v2)}, data={"course": "CS2100"})
            self.assertEqual(dup.status_code, 409)

            # With replace=true -> replaces cleanly with zero orphan vectors
            rep = client.post(
                "/api/ingest/upload",
                files={"file": ("cache.txt", v2)},
                data={"course": "CS2100", "replace": "true"},
            )
            self.assertEqual(rep.status_code, 202)
            j_rep = wait_for_job(client, rep.json()["job_id"])
            self.assertEqual(j_rep["status"], "completed")
            corpus = client.get("/api/ingest/corpus").json()
            self.assertEqual(corpus["total_chunks"], 1)
            self.assertEqual(corpus["uploaded_files_count"], 1)

    def test_error_handling_validation_size_empty_and_503(self):
        with self._client(max_upload_mb=1) as client:
            # Unsupported extension -> 400
            bad_ext = client.post(
                "/api/ingest/upload", files={"file": ("a.exe", b"mz")}, data={"course": "CS2040C"})
            self.assertEqual(bad_ext.status_code, 400)

            # Empty file -> 400
            empty = client.post(
                "/api/ingest/upload", files={"file": ("empty.txt", b"")}, data={"course": "CS2040C"})
            self.assertEqual(empty.status_code, 400)

            # Oversized (> 1 MB) -> 413
            big = client.post(
                "/api/ingest/upload",
                files={"file": ("huge.txt", b"a" * (1024 * 1024 + 10))},
                data={"course": "CS2040C"},
            )
            self.assertEqual(big.status_code, 413)

            # Whitespace-only file -> accepted then fails cleanly in background job
            with self.assertLogs("api.jobs", level="WARNING"):
                blank = client.post(
                    "/api/ingest/upload", files={"file": ("blank.txt", b"   \n\t ")}, data={"course": "CS2040C"})
                self.assertEqual(blank.status_code, 202)
                j_blank = wait_for_job(client, blank.json()["job_id"])
            self.assertEqual(j_blank["status"], "failed")
            self.assertIn("No extractable text", j_blank["error"])

            # Unknown job ID -> 404
            self.assertEqual(client.get(
                "/api/ingest/jobs/doesnotexist").status_code, 404)

        # Index unavailable -> 503
        with self._client(warmup=False) as down:
            resp = down.post(
                "/api/ingest/upload", files={"file": ("a.txt", b"hello")}, data={"course": "CS2040C"})
            self.assertEqual(resp.status_code, 503)


if __name__ == "__main__":
    unittest.main()
