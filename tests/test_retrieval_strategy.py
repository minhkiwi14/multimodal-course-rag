"""Tests for retrieval diversity and conservative case-identifier handling."""

import unittest
from types import SimpleNamespace

from ask_materials import identifier_abstention, missing_identifiers
from retrieval_strategy import low_information, near_duplicate, search, signature, subqueries


class Vector:
    def tolist(self):
        return [0.1]


class Embedding:
    def query_embed(self, query):
        yield Vector()


class Client:
    def query_points(self, **kwargs):
        return SimpleNamespace(points=[
            SimpleNamespace(id=1, score=.9, payload={"text": "same words on this exact repeated slide"}),
            SimpleNamespace(id=2, score=.8, payload={"text": "same words on this exact repeated slide"}),
            SimpleNamespace(id=3, score=.7, payload={"text": "another different evidence passage"})])


class RetrievalStrategyTests(unittest.TestCase):
    def test_subquestions_preserve_whole_and_split_interrogatives(self):
        query = "What is A, and how is B used?"
        self.assertEqual(subqueries(query), [query, "What is A", "how is B used"])
        self.assertEqual(subqueries("What are A and B?"), ["What are A and B?"])

    def test_duplicates_are_skipped_without_renumbering_gaps(self):
        self.assertTrue(near_duplicate(signature("Same slide words"), signature("same slide words")))
        self.assertFalse(near_duplicate(signature("Same slide words"), signature("Different other words")))
        hits = search(Client(), Embedding(), "What is it?", None, 5)
        self.assertEqual([x["number"] for x in hits], [1, 2])
        self.assertEqual(hits[1]["text"], "another different evidence passage")

    def test_missing_identifiers_use_only_retrieved_text(self):
        q = "What value was recorded for TRACE-CASE-X7?"
        self.assertEqual(missing_identifiers(q, [{"text": "Another case was 42."}]), ["TRACE-CASE-X7"])
        self.assertIn("retrieved passages", identifier_abstention(q, [{"text": "Another case was 42."}]))
        self.assertIsNone(identifier_abstention(q, [{"text": "trace-case-x7 value 3"}]))
        self.assertEqual(missing_identifiers("What does T(n) = O(f(n)) mean?", []), [])
        self.assertEqual(missing_identifiers("What is host host.example.invalid?", []), ["host.example.invalid"])

    def test_titles_and_reading_lists_are_deprioritized(self):
        self.assertTrue(low_information("First order equations"))
        self.assertTrue(low_information("Reading 72 Lecture Cache Large and Fast Exploiting Memory Hierarchy Chapter 7 Sections 1 and 2"))
        self.assertTrue(low_information("Lecture 22 1.Introduction 2.Cache 3.Mapping 4.Reading"))
        self.assertFalse(low_information("A cache hit occurs when the valid bit is true and the stored tag matches the memory address."))
        self.assertFalse(low_information("f(x) = x + 1"))


if __name__ == "__main__":
    unittest.main()
