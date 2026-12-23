import json
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient

import index_chunks


class IndexTests(unittest.TestCase):
    def test_id_stable_and_batches(self):
        self.assertEqual(index_chunks.point_id("abc"), index_chunks.point_id("abc"))
        self.assertNotEqual(index_chunks.point_id("abc"), index_chunks.point_id("def"))
        self.assertEqual(list(index_chunks.batches(iter(range(5)), 2)), [[0, 1], [2, 3], [4]])

    def test_checkpoint_retries_a_temporary_file_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            with patch.object(index_chunks.os, "replace", side_effect=[PermissionError("locked"), None]) as replace, patch.object(index_chunks.time, "sleep") as sleep:
                index_chunks.write_json(path, {"processed": 5})
                self.assertEqual(replace.call_count, 2)
                sleep.assert_called_once()

    def test_index_preserves_metadata_and_can_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "chunks.jsonl"
            record = {"chunk_id": "sample", "text": "The derivative of x squared is 2x.",
                      "relative_path": "Y1S1/MA1234/lecture.pdf", "course": "MA1234",
                      "unit_type": "page", "unit_number": 4}
            source.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with patch.object(index_chunks, "INPUT", source), patch.object(index_chunks, "INDEX", root / "index"), patch.object(sys, "argv", ["index_chunks.py", "--batch-size", "1"]):
                index_chunks.main()
                index_chunks.main()
                with closing(QdrantClient(path=str(root / "index" / "qdrant"))) as client:
                    points = client.retrieve("chunks", [index_chunks.point_id("sample")], with_payload=True, with_vectors=True)
                    self.assertEqual(client.count("chunks", exact=True).count, 1)
                    self.assertEqual(points[0].payload["unit_number"], 4)
                    self.assertEqual(points[0].payload["text"], record["text"])
                    self.assertEqual(len(points[0].vector), 384)
                source.write_text(json.dumps({**record, "text": "changed"}) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "different input"):
                    index_chunks.main()

    def test_token_counts_are_not_padded_to_batch_length(self):
        from fastembed import TextEmbedding
        from tokenizers import Tokenizer
        model = TextEmbedding(model_name=index_chunks.MODEL, cache_dir=str(index_chunks.CACHE), threads=1, local_files_only=True)
        tokenizer = Tokenizer.from_str(model.model.tokenizer.to_str())
        tokenizer.no_truncation()
        tokenizer.no_padding()
        lengths = [len(result.ids) for result in tokenizer.encode_batch(["short", "longer text " * 100])]
        self.assertLess(lengths[0], lengths[1])

    def test_index_rejects_oversized_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "chunks.jsonl"
            source.write_text(json.dumps({"chunk_id": "too-long", "relative_path": "test.pdf", "text": "word " * 600}) + "\n", encoding="utf-8")
            with patch.object(index_chunks, "INPUT", source), patch.object(index_chunks, "INDEX", root / "index"), patch.object(sys, "argv", ["index_chunks.py"]):
                with self.assertRaisesRegex(ValueError, "exceeding the model token limit"):
                    index_chunks.main()


if __name__ == "__main__":
    unittest.main()
