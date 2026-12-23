import unittest
from pathlib import Path

from fastembed import TextEmbedding
from tokenizers import Tokenizer

from inventory_materials import classify
from prepare_index_chunks import CACHE, MODEL, split_chunk, token_safe_parts


class InventoryRuleTests(unittest.TestCase):
    def test_explicit_noise_and_course_materials(self):
        cases = {
            "Y4S1/CS4243/Labs/data/dtd/labels/train.txt": "exclude",
            "Y2S1/CS2040C/Assignments/googletest-abcdef/docs/guide.md": "exclude",
            "Y4S1/CS4243/Labs/segment-anything-2/README.md": "exclude",
            "Y4S1/CS4248/Project/outputs/train.txt": "exclude",
            "Y1S1/GEA1000/Data - Chapter 1 Technical Videos/notes.pdf": "include",
            "Y1S1/CS1231S/Tutorials/solution.pdf": "include",
            "Y1S1/CS1231S/Past Papers/exam.pdf": "defer",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(classify(Path(path))["decision"], expected)


class TokenSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = TextEmbedding(model_name=MODEL, cache_dir=str(CACHE), threads=1, local_files_only=True)
        cls.tokenizer = Tokenizer.from_str(model.model.tokenizer.to_str())
        cls.tokenizer.no_truncation()
        cls.tokenizer.no_padding()

    def test_splits_preserve_all_text_offsets_and_metadata(self):
        text = ("漢é x_12345 = a + b! " * 400)
        record = {"chunk_id": "original", "start_char": 73, "end_char": 73 + len(text),
                  "unit_number": 12, "course": "CS4243", "relative_path": "Y4S1/CS4243/a.pdf", "text": text}
        chunks = list(split_chunk(record, self.tokenizer))
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(c["text"] for c in chunks), text)
        self.assertEqual(chunks, list(split_chunk(record, self.tokenizer)))
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        for chunk in chunks:
            self.assertLessEqual(len(self.tokenizer.encode(chunk["text"]).ids), 512)
            self.assertEqual(chunk["text"], text[chunk["start_char"] - 73:chunk["end_char"] - 73])
            self.assertEqual((chunk["course"], chunk["unit_number"], chunk["parent_chunk_id"]), ("CS4243", 12, "original"))
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left["end_char"], right["start_char"])

    def test_short_chunk_is_unchanged(self):
        record = {"chunk_id": "a", "start_char": 0, "end_char": 5, "text": "Hello"}
        self.assertEqual(list(split_chunk(record, self.tokenizer)), [record])


if __name__ == "__main__":
    unittest.main()
