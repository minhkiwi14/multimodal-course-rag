import unittest
import io
import json
from unittest.mock import patch

from citation_verifier import (review_issues, validate_review, verify_individual,
                               split_claim_sentences, fallback_evidence_window, unsupported_explicit_measurements)
from citation_utils import citation_numbers


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.answer = "The example is linear [1]."
        self.sources = [{"number": 1, "text": "The running time is linear."}, {"number": 2, "text": "The running time is quadratic."}]

    def claim(self, **changes):
        return {"answer_span": self.answer, "citations": [1], "verdict": "supported", "source_number": 1,
                "evidence_quote": "running time is linear", "reason": "Matching source", **changes}

    def test_exact_quote_and_valid_citation(self):
        result = validate_review({"claims": [self.claim()]}, self.answer, self.sources)
        self.assertEqual(result[0]["validation_errors"], [])

    def test_invented_quote_and_wrong_citation_are_flagged(self):
        result = validate_review({"claims": [self.claim(citations=[2], source_number=2, evidence_quote="invented quote")]}, self.answer, self.sources)
        self.assertGreaterEqual(len(result[0]["validation_errors"]), 2)

    def test_uncited_claim_and_empty_report(self):
        uncited = self.claim(answer_span="Uncited claim.", citations=[], verdict="uncited", source_number=0, evidence_quote="")
        self.assertEqual(validate_review({"claims": [uncited]}, "Uncited claim.", self.sources)[0]["validation_errors"], [])
        self.assertEqual(validate_review({"claims": []}, self.answer, self.sources), [])

    def test_grouped_and_adjacent_citations(self):
        self.assertEqual(citation_numbers("Claim [1, 3, 4][5] and [ 2 ]."), {1, 2, 3, 4, 5})
        self.assertEqual(citation_numbers("Malformed [1,] and [text]"), set())
        answer = "Both claims [1, 2]."
        claim = self.claim(answer_span=answer, citations=[1, 2])
        result = validate_review({"claims": [claim]}, answer, self.sources)[0]
        self.assertEqual(result["validation_errors"], [])

    def test_whitespace_difference_is_not_mismatch(self):
        sources = [{"number": 1, "text": "First line\nSecond\tline"}]
        claim = self.claim(evidence_quote="First line Second line")
        result = validate_review({"claims": [claim]}, self.answer, sources)[0]
        self.assertEqual(result["evidence_match"], "whitespace_normalized")
        self.assertEqual(result["validation_errors"], [])

    def test_merged_sources_are_distinguished_from_whitespace(self):
        sources = [{"number": 1, "text": "First source contains a long unique statement."},
                   {"number": 2, "text": "Second source has another long unique statement."}]
        claim = self.claim(evidence_quote="First source contains a long unique statement. Second source has another long unique statement.")
        result = validate_review({"claims": [claim]}, self.answer, sources)[0]
        self.assertEqual(result["evidence_match"], "combined_sources")
        self.assertEqual(result["combined_source_numbers"], [1, 2])
        self.assertIn("supporting quote combines text from different sources", result["validation_errors"])
        claim = self.claim(evidence_quote="First source contains a long unique statement. • Second source has another long unique statement.")
        result = validate_review({"claims": [claim]}, self.answer, sources)[0]
        self.assertEqual(result["evidence_match"], "combined_sources")

    def test_invented_text_is_not_claimed_as_combined(self):
        claim = self.claim(evidence_quote="This fabricated quotation is not in either source.")
        result = validate_review({"claims": [claim]}, self.answer, self.sources)[0]
        self.assertEqual(result["evidence_match"], "not_found")

    def test_review_requires_all_answer_text_and_valid_evidence(self):
        one = validate_review({"claims": [self.claim()]}, self.answer, self.sources)
        self.assertEqual(review_issues(self.answer, {"claims": one, "warnings": []}), [])
        self.assertTrue(review_issues(self.answer + " Another uncited claim.", {"claims": one, "warnings": []}))
        wrong = validate_review({"claims": [self.claim(evidence_quote="not in the source")]}, self.answer, self.sources)
        self.assertTrue(review_issues(self.answer, {"claims": wrong, "warnings": []}))
        self.assertTrue(review_issues(self.answer, {"claims": [], "warnings": []}))

    def test_repeated_citation_spans_are_not_left_uncovered(self):
        answer = "The statement is supported [1].\n\n[1]"
        claims = [{"answer_span": "The statement is supported [1].", "citations": [1], "verdict": "supported", "source_number": 1, "validation_errors": []},
                  {"answer_span": "[1]", "citations": [1], "verdict": "supported", "source_number": 1, "validation_errors": []}]
        self.assertNotIn("Verifier did not cover the entire answer.", review_issues(answer, {"claims": claims, "warnings": []}))
        self.assertIn("Verifier did not cover the entire answer.", review_issues(answer + " New claim.", {"claims": claims, "warnings": []}))

    def test_a_single_passage_cannot_prove_evidence_is_insufficient(self):
        answer = "The evidence is insufficient to answer this question. [1]"
        claim = {"answer_span": answer, "citations": [1], "verdict": "supported", "source_number": 1, "validation_errors": []}
        self.assertTrue(review_issues(answer, {"claims": [claim], "warnings": []}))

    def test_incomplete_fragment_is_not_a_complete_answer(self):
        answer = "• where the value is x [1]."
        claim = {"answer_span": answer, "citations": [1], "verdict": "supported", "source_number": 1, "validation_errors": []}
        self.assertTrue(review_issues(answer, {"claims": [claim], "warnings": []}))
        answer = "The course passages do not provide sufficient evidence to define the topic. [1]"
        claim["answer_span"] = answer
        self.assertTrue(review_issues(answer, {"claims": [claim], "warnings": []}))

    def test_grouped_citations_are_reviewed_against_each_source(self):
        answer = "The result is linear [1, 2]."
        sources = [{"number": 1, "text": "The result is linear."}, {"number": 2, "text": "The result is quadratic."}]
        def response(request, timeout):
            body = json.loads(request.data)
            supported = "linear." in body["messages"][1]["content"].split("NUMBERED PASSAGE LINES:")[1]
            decision = {"verdict": "supported" if supported else "unsupported", "evidence_line": 1 if supported else 0}
            return io.BytesIO(json.dumps({"message": {"content": json.dumps(decision)}, "done_reason": "stop"}).encode())
        with patch("citation_verifier.urllib.request.urlopen", side_effect=response) as mocked:
            review = verify_individual(answer, sources, "model")
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual([claim["verdict"] for claim in review["claims"]], ["supported", "unsupported"])
        self.assertTrue(review_issues(answer, review))

    def test_numbered_list_marker_stays_with_claim(self):
        answer = "1. BLEU uses precision [1].\n2. It is computed over a corpus [1]."
        self.assertEqual(split_claim_sentences(answer), ["1. BLEU uses precision [1].", "2. It is computed over a corpus [1]."])

    def test_fallback_evidence_is_contiguous_and_requires_overlap(self):
        lines = ["Introduction", "The standard first-order linear differential equation", "is", "dy/dt + p(t)y = g(t).", "Other material"]
        quote = fallback_evidence_window(lines, "The standard form of a linear differential equation is dy/dt + p(t)y = g(t) [1].")
        self.assertIn("dy/dt + p(t)y = g(t)", quote)
        self.assertIn(quote, "\n".join(lines))
        self.assertEqual(fallback_evidence_window(lines, "The answer is a banana [1]."), "")

    def test_wrong_angle_is_not_validated_from_unrelated_decimal(self):
        source = "The coefficient is 0.30. The angle is 22 degrees."
        self.assertEqual(unsupported_explicit_measurements("The angle is 30 degrees [1].", source), ["30"])
        self.assertEqual(unsupported_explicit_measurements("The angle is 22 degrees [1].", source), [])

    def test_supported_model_verdict_without_line_uses_only_cited_window(self):
        answer = "A linear differential equation is dy/dt + p(t)y = g(t) [1]."
        source = [{"number": 1, "text": "The first order linear differential equation is shown below.\nThe equation is\ndy/dt + p(t)y = g(t)."}]
        result = {"message": {"content": json.dumps({"verdict": "supported", "evidence_line": 0})}, "done_reason": "stop"}
        with patch("citation_verifier.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(result).encode())):
            review = verify_individual(answer, source, "model")
        self.assertEqual(review_issues(answer, review), [])
        self.assertIn("lexical overlap", review["claims"][0]["reason"])

    def test_lettered_list_markers_do_not_become_claims(self):
        answer = "a. First fact [1].\nb. Second fact [2]."
        self.assertEqual(split_claim_sentences(answer), ["a. First fact [1].", "b. Second fact [2]."])

    def test_title_only_evidence_is_not_accepted(self):
        answer = "The cache contains the requested value [1]."
        source = [{"number": 1, "text": "Reading 72"}]
        result = {"message": {"content": json.dumps({"verdict": "supported", "evidence_line": 1})}, "done_reason": "stop"}
        with patch("citation_verifier.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(result).encode())):
            review = verify_individual(answer, source, "model")
        self.assertTrue(review_issues(answer, review))

    def test_short_heading_can_use_contiguous_informative_context(self):
        answer = "Both conditions must hold for a cache hit [1]."
        text = "Direct mapped cache has an index and several distinct blocks in memory.\nCache hit:\nValid[index] = TRUE\nTag[index] = Tag[address]"
        source = [{"number": 1, "text": text}]
        result = {"message": {"content": json.dumps({"verdict": "supported", "evidence_line": 2})}, "done_reason": "stop"}
        with patch("citation_verifier.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(result).encode())):
            review = verify_individual(answer, source, "model")
        self.assertEqual(review_issues(answer, review), [])
        self.assertIn("Valid[index] = TRUE", review["claims"][0]["evidence_quote"])

    def test_verified_claim_cache_skips_duplicate_pass2_call(self):
        sources = [{"number": 1, "text": "TCP provides reliable data transfer."},
                   {"number": 2, "text": "UDP does not provide flow control."}]
        def response(request, timeout):
            body = json.loads(request.data)
            supported = "TCP provides reliable" in body["messages"][1]["content"] or "UDP does not provide" in body["messages"][1]["content"] and "UDP provides flow" not in body["messages"][1]["content"]
            decision = {"verdict": "supported" if supported else "unsupported", "evidence_line": 1 if supported else 0}
            return io.BytesIO(json.dumps({"message": {"content": json.dumps(decision)}, "done_reason": "stop"}).encode())
        cache = {}
        with patch("citation_verifier.urllib.request.urlopen", side_effect=response) as mocked:
            first = verify_individual("TCP provides reliable data transfer [1]. UDP provides flow control [2].", sources, "model", verified_cache=cache)
            second = verify_individual("TCP provides reliable data transfer [1]. UDP does not provide flow control [2].", sources, "model", verified_cache=cache)
        self.assertEqual(first["claims"][0]["verdict"], "supported")
        self.assertEqual(first["claims"][1]["verdict"], "unsupported")
        self.assertEqual([c["verdict"] for c in second["claims"]], ["supported", "supported"])
        # Pass 1 made 2 calls; Pass 2 reused sentence 1 from cache and only made 1 call!
        self.assertEqual(mocked.call_count, 3)


if __name__ == "__main__":
    unittest.main()
