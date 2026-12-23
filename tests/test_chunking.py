import unittest

from chunk_materials import make_chunks, spans


class ChunkingTests(unittest.TestCase):
    def test_length_coverage_and_overlap(self):
        text = "Alpha beta gamma delta epsilon zeta. " * 12
        pieces = list(spans(text, 50, 10))
        self.assertEqual(pieces[0][0], 0)
        self.assertEqual(pieces[-1][1], len(text))
        for start, end in pieces:
            self.assertLessEqual(end - start, 50)
        for previous, current in zip(pieces, pieces[1:]):
            self.assertEqual(previous[1] - current[0], 10)

    def test_unbroken_text_and_high_overlap_make_progress(self):
        pieces = list(spans("x" * 201, 20, 19))
        self.assertEqual(pieces[-1][1], 201)
        self.assertTrue(all(a[0] < b[0] for a, b in zip(pieces, pieces[1:])))

    def test_metadata_offsets_and_stable_ids(self):
        record = {"relative_path": "Y1S1/CS1234/notes.pdf", "course": "CS1234",
                  "unit_type": "page", "unit_number": 7, "text": "é abc " * 20}
        chunks = list(make_chunks(record, 25, 5))
        self.assertEqual(chunks, list(make_chunks(record, 25, 5)))
        self.assertEqual(len({c["chunk_id"] for c in chunks}), len(chunks))
        for chunk in chunks:
            self.assertEqual(chunk["course"], "CS1234")
            self.assertEqual(chunk["unit_number"], 7)
            self.assertEqual(chunk["text"], record["text"][chunk["start_char"]:chunk["end_char"]])

    def test_invalid_settings(self):
        for size, overlap in [(0, 0), (10, -1), (10, 10)]:
            with self.assertRaises(ValueError):
                list(spans("text", size, overlap))


if __name__ == "__main__":
    unittest.main()
