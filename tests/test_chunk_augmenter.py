"""Unit tests for LLM chunk augmentation (hypothetical questions + summary) and caching."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chunk_augmenter import AugmentationCache, augment_chunk
from multivector import build_child_representations


class ChunkAugmenterTests(unittest.TestCase):
    def test_augment_chunk_parses_structured_json_and_caches(self):
        record = {
            "chunk_id": "c_avl_22",
            "course": "CS2040C",
            "relative_path": "Y2S1/CS2040C/L06a.pdf",
            "unit_type": "page",
            "unit_number": 22,
            "text": (
                "AVL Trees: A node v is height-balanced if |v.left.height - v.right.height| <= 1. "
                "A binary search tree is height-balanced if every node satisfies this invariant."
            ),
        }
        fake_response = json.dumps({
            "summary": "An AVL tree is a binary search tree where every node has left and right subtree heights differing by at most 1.",
            "questions": [
                "What is the height-balance invariant of an AVL tree?",
                "When is a node considered height-balanced in an AVL tree?",
                "What is the height-balance invariant of an AVL tree?",  # duplicate should be deduped
                "How does an AVL tree ensure balance across all nodes?",
            ],
        })
        with tempfile.TemporaryDirectory() as tmp:
            with AugmentationCache(Path(tmp) / "aug.sqlite") as cache:
                with patch("chunk_augmenter.local_chat", return_value=fake_response) as mock_chat:
                    r1 = augment_chunk(record, model_name="qwen2.5:7b", k_questions=3, cache=cache)
                    self.assertFalse(r1["cached"])
                    self.assertEqual(len(r1["questions"]), 3)
                    self.assertIn("AVL tree", r1["summary"])
                    self.assertEqual(mock_chat.call_count, 1)

                    # Second call hits SQLite cache with 0 LLM calls
                    r2 = augment_chunk(record, model_name="qwen2.5:7b", k_questions=3, cache=cache)
                    self.assertTrue(r2["cached"])
                    self.assertEqual(r2["questions"], r1["questions"])
                    self.assertEqual(r2["summary"], r1["summary"])
                    self.assertEqual(mock_chat.call_count, 1)

                # Feeds cleanly into build_child_representations
                children = build_child_representations(
                    record,
                    use_contextual_header=False,
                    include_sentences=True,
                    questions=r1["questions"],
                    summary=r1["summary"],
                )
                rep_types = [c["rep_type"] for c in children]
                self.assertEqual(rep_types.count("question"), 3)
                self.assertEqual(rep_types.count("summary"), 1)
                self.assertTrue(all(c["parent_id"] == "c_avl_22" for c in children))

    def test_skips_low_info_and_handles_invalid_json_gracefully(self):
        title_chunk = {"chunk_id": "t1", "course": "CS2040C", "text": "Lecture 3: Big O"}
        with patch("chunk_augmenter.local_chat") as mock_chat:
            res = augment_chunk(title_chunk)
            self.assertTrue(res["skipped"])
            self.assertEqual(mock_chat.call_count, 0)

        normal = {
            "chunk_id": "c2",
            "course": "CS2105",
            "text": "TCP provides reliable data transfer, flow control, and congestion control over IP networks.",
        }
        with patch("chunk_augmenter.local_chat", return_value="not valid json"), \
             self.assertLogs("chunk_augmenter", level="WARNING"):
            res = augment_chunk(normal)
            self.assertEqual(res["summary"], "")
            self.assertEqual(res["questions"], [])
            self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
