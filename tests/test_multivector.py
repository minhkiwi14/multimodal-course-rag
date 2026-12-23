"""Unit tests for ParentStore (db_text), contextual metadata augmentation, and multi-vector retrieval."""

import tempfile
import unittest
from pathlib import Path

from qdrant_client import QdrantClient, models

from index_chunks import DIMENSIONS, point_id
from multivector import (
    build_child_representations,
    build_contextual_header,
    extract_heading,
    split_sentences,
    strip_trailing_page_footer,
)
from multivector_retrieval import search_multivector
from parent_store import ParentStore


class _Vec(list):
    def tolist(self):
        return list(self)


class KeywordEmbedding:
    """Deterministic 384-d embedder that maps domain keywords to distinct axes."""

    AXES = ("tcp", "udp", "flow", "congestion", "bleu", "precision", "avl", "balance")

    def _encode(self, text: str) -> _Vec:
        vec = _Vec([0.0] * DIMENSIONS)
        low = text.casefold()
        for idx, kw in enumerate(self.AXES):
            if kw in low:
                vec[idx] = 1.0
        if not any(vec):
            vec[DIMENSIONS - 1] = 1.0
        return vec

    def query_embed(self, query: str):
        yield self._encode(query)

    def embed(self, texts, batch_size=16):
        for t in texts:
            yield self._encode(t)


class MultivectorUnitTests(unittest.TestCase):
    def test_footer_stripping_heading_and_contextual_header(self):
        raw = "Transport Layer Protocols: TCP/UDP\n• TCP provides reliable transfer.\n• UDP is unreliable.\n15"
        self.assertEqual(
            strip_trailing_page_footer(raw),
            "Transport Layer Protocols: TCP/UDP\n• TCP provides reliable transfer.\n• UDP is unreliable.",
        )
        self.assertEqual(extract_heading(raw), "Transport Layer Protocols: TCP/UDP")
        header = build_contextual_header({
            "course": "CS2105",
            "relative_path": "Y2S1/CS2105/Lecture Slides/Lec_2&3_Application__Layer.pdf",
            "unit_type": "page",
            "unit_number": 15,
            "text": raw,
        })
        self.assertIn("Course: CS2105", header)
        self.assertIn("Page 15", header)
        self.assertIn("Topic: Transport Layer Protocols: TCP/UDP", header)

    def test_split_sentences_and_child_representations(self):
        parent = {
            "chunk_id": "p1",
            "course": "CS2105",
            "relative_path": "Y2S1/CS2105/Lec2.pdf",
            "unit_type": "page",
            "unit_number": 15,
            "text": (
                "Transport Layer Protocols.\n"
                "TCP provides reliable data transfer and flow control.\n"
                "TCP also implements congestion control when the network is overloaded.\n"
                "UDP provides unreliable data transfer without flow or congestion control.\n"
                "15"
            ),
        }
        sents = split_sentences(parent["text"], max_sentences=6)
        self.assertGreaterEqual(len(sents), 3)
        children = build_child_representations(
            parent,
            use_contextual_header=True,
            include_sentences=True,
            questions=["How do TCP and UDP differ?"],
            summary="Summary of TCP and UDP transport services.",
        )
        rep_types = [c["rep_type"] for c in children]
        self.assertIn("chunk", rep_types)
        self.assertIn("sentence", rep_types)
        self.assertIn("question", rep_types)
        self.assertIn("summary", rep_types)
        self.assertTrue(all(c["parent_id"] == "p1" for c in children))
        self.assertTrue(all("Course: CS2105" in c["embed_text"] for c in children))

    def test_parent_store_roundtrip_and_multivector_hydration(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "parents.sqlite"
            parents = [
                {
                    "chunk_id": "p_tcp",
                    "course": "CS2105",
                    "relative_path": "Y2S1/CS2105/Lec2.pdf",
                    "unit_type": "page",
                    "unit_number": 15,
                    "asset_type": "text",
                    "text": "TCP provides reliable transfer and flow control. Congestion control throttles the sender. UDP lacks both.",
                },
                {
                    "chunk_id": "p_bleu",
                    "course": "CS4248",
                    "relative_path": "Y4S1/CS4248/12. MT.pdf",
                    "unit_type": "page",
                    "unit_number": 44,
                    "asset_type": "image",
                    "asset_path": "processed/assets/CS4248/bleu_fig1.png",
                    "caption": "BLEU precision formula figure",
                    "text": "BLEU is a precision-oriented machine translation evaluation metric computed over a corpus.",
                },
            ]
            emb = KeywordEmbedding()
            client = QdrantClient(":memory:")
            collection = "chunks_multivector"
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE),
            )
            with ParentStore(db_path) as store:
                self.assertEqual(store.upsert_parents(parents), 2)
                self.assertEqual(store.count(), 2)
                fetched = store.get_parents(["p_bleu"])
                self.assertEqual(fetched["p_bleu"]["asset_type"], "image")
                self.assertEqual(fetched["p_bleu"]["caption"], "BLEU precision formula figure")

                # Index child vectors (chunk + sentences) into Qdrant db_vector
                q_points = []
                for p in parents:
                    for child in build_child_representations(p, use_contextual_header=True, include_sentences=True):
                        vec = emb._encode(child["embed_text"])
                        payload = {k: v for k, v in child.items() if k != "embed_text"}
                        q_points.append(models.PointStruct(id=point_id(child["child_id"]), vector=vec, payload=payload))
                client.upsert(collection_name=collection, points=q_points, wait=True)

                route_info = {}
                hits = search_multivector(
                    client,
                    store,
                    emb,
                    "What is BLEU precision?",
                    course=None,
                    limit=2,
                    collection=collection,
                    route_info=route_info,
                )
                self.assertGreaterEqual(len(hits), 1)
                # Top hit hydrated full parent text & asset metadata from SQLite db_text
                self.assertEqual(hits[0]["chunk_id"], "p_bleu")
                self.assertEqual(hits[0]["asset_type"], "image")
                self.assertEqual(hits[0]["caption"], "BLEU precision formula figure")
                self.assertIn("matched_rep_type", hits[0])
            client.close()


if __name__ == "__main__":
    unittest.main()
