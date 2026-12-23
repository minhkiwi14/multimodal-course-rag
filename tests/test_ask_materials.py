import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import ask_materials


class AskTests(unittest.TestCase):
    def test_source_labels_and_citation_validation(self):
        sources = [{"number": 1, "course": "CS1234", "relative_path": "Y1S1/CS1234/slide.pdf", "unit_type": "page", "unit_number": 3}]
        self.assertIn("page 3", ask_materials.source_label(sources[0]))
        self.assertEqual(ask_materials.citation_warnings("Supported claim [1].", sources), [])
        self.assertTrue(ask_materials.citation_warnings("Unknown [9].", sources))
        self.assertTrue(ask_materials.citation_warnings("No citations.", sources))
        self.assertEqual(ask_materials.citation_warnings("Supported [1, 1].", sources), [])
        self.assertTrue(ask_materials.citation_warnings("Unknown [1, 9].", sources))

    def test_generate_uses_local_endpoint_and_evidence(self):
        response = io.BytesIO(json.dumps({"message": {"content": "A definition [1]."}, "done_reason": "stop"}).encode())
        sources = [{"number": 1, "course": "CS1234", "relative_path": "notes.pdf", "unit_type": "page", "unit_number": 3, "text": "A definition."}]
        with patch("ask_materials.urllib.request.urlopen", return_value=response) as urlopen:
            answer = ask_materials.generate("What is it?", sources, "local-model")
        self.assertEqual(answer, "A definition [1].")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        request_body = json.loads(request.data)
        self.assertIn("A definition.", request_body["messages"][1]["content"])
        self.assertNotIn("notes.pdf", request_body["messages"][1]["content"])
        self.assertIn("[1]", request_body["messages"][1]["content"])

    def test_retry_receives_answer_and_preserves_first_when_retry_has_no_valid_citations(self):
        sources = [{"number": 1, "text": "Definition.", "relative_path": "notes.pdf"}]
        progress = unittest.mock.Mock()
        with patch("ask_materials.generate", side_effect=["Original uncited answer.", "Unrelated retry."]) as generate:
            result = ask_materials.answer_with_citation_retry("Original question?", sources, "model", progress)
        self.assertEqual(result, "Original uncited answer.")
        self.assertEqual(generate.call_args.kwargs["prior_answer"], "Original uncited answer.")
        self.assertIn("Original question?", generate.call_args.args[3])

    def test_retry_accepts_valid_citation(self):
        sources = [{"number": 1, "text": "Definition."}]
        with patch("ask_materials.generate", side_effect=["Uncited", "Supported [1]."]):
            result = ask_materials.answer_with_citation_retry("Question?", sources, "model", unittest.mock.Mock())
        self.assertEqual(result, "Supported [1].")

    def test_retry_failure_does_not_lose_original_answer(self):
        sources = [{"number": 1, "text": "Definition."}]
        with patch("ask_materials.generate", side_effect=["First answer", RuntimeError("retry failed")]):
            result = ask_materials.answer_with_citation_retry("Question?", sources, "model", unittest.mock.Mock())
        self.assertEqual(result, "First answer")

    def test_incomplete_generation_retries_once_with_more_budget_and_same_sources(self):
        source = [{"number": 4, "text": "Evidence."}]
        trace = []
        with patch("ask_materials.generate", side_effect=[ask_materials.IncompleteGenerationError("length"), "Complete [4]."]) as generate:
            answer = ask_materials.generate_with_recovery("Question?", source, "model", unittest.mock.Mock(), trace=trace)
        self.assertEqual(answer, "Complete [4].")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args.args[1], source)
        self.assertEqual(generate.call_args.kwargs["max_output_tokens"], 1024)
        self.assertEqual(trace[0]["reason"], "length")

    def test_empty_generation_retry_stays_bounded_and_does_not_catch_other_errors(self):
        with patch("ask_materials.generate", side_effect=[ask_materials.IncompleteGenerationError("empty"), ask_materials.IncompleteGenerationError("empty")]) as generate:
            with self.assertRaises(ask_materials.IncompleteGenerationError):
                ask_materials.generate_with_recovery("Question?", [], "model", unittest.mock.Mock())
        self.assertEqual(generate.call_count, 2)
        with patch("ask_materials.generate", side_effect=RuntimeError("service unavailable")) as generate:
            with self.assertRaisesRegex(RuntimeError, "service unavailable"):
                ask_materials.generate_with_recovery("Question?", [], "model", unittest.mock.Mock())
        self.assertEqual(generate.call_count, 1)

    def test_repeat_token_http_error_retries_without_repetitive_draft(self):
        response = io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}')
        error = urllib.error.HTTPError("http://localhost", 500, "failure", {}, response)
        with patch("ask_materials.urllib.request.urlopen", side_effect=error):
            with self.assertRaises(ask_materials.IncompleteGenerationError) as caught:
                ask_materials.local_chat({})
        self.assertEqual(caught.exception.reason, "repeat")
        with patch("ask_materials.generate", side_effect=[ask_materials.IncompleteGenerationError("repeat"), "Answer [1]."]) as generate:
            result = ask_materials.generate_with_recovery("Question?", [], "model", unittest.mock.Mock(), "Repair", prior_answer="repetitive draft")
        self.assertEqual(result, "Answer [1].")
        self.assertIsNone(generate.call_args.kwargs["prior_answer"])
        self.assertNotIn("Repair", generate.call_args.args[3])
        self.assertEqual(generate.call_args.kwargs["max_output_tokens"], 1024)

    def test_verification_repairs_then_checks_the_revised_answer(self):
        sources = [{"number": 1, "text": "Evidence."}]
        bad = {"claims": [{"answer_span": "Wrong [1].", "verdict": "unsupported", "validation_errors": []}], "warnings": []}
        good = {"claims": [{"answer_span": "Correct [1].", "verdict": "supported", "citations": [1], "source_number": 1, "validation_errors": []}], "warnings": []}
        with patch("citation_verifier.verify_individual", side_effect=[bad, good]), patch("citation_verifier.question_alignment", return_value="answers"), patch("ask_materials.generate", return_value="Correct [1]."):
            answer, warning = ask_materials.verify_and_repair("Question?", sources, "Wrong [1].", "model", "reviewer", unittest.mock.Mock())
        self.assertEqual(answer, "Correct [1].")
        self.assertIsNone(warning)

    def test_off_topic_answer_is_not_accepted_despite_supported_citation(self):
        sources = [{"number": 1, "text": "Related evidence."}]
        review = {"claims": [{"answer_span": "Off topic [1].", "verdict": "supported", "citations": [1], "source_number": 1, "validation_errors": []}], "warnings": []}
        with patch("citation_verifier.verify_individual", return_value=review), patch("citation_verifier.question_alignment", return_value="irrelevant"), patch("ask_materials.generate", return_value="Off topic [1]."):
            answer, warning = ask_materials.verify_and_repair("Actual question?", sources, "Off topic [1].", "model", "reviewer", unittest.mock.Mock())
        self.assertIsNone(answer)
        self.assertIn("irrelevant", warning)

    def test_explicit_conjoined_source_can_override_relevance_rejection_with_warning(self):
        source = [{"number": 1, "text": "( Valid[index] = TRUE ) AND ( Tag[index] = Tag[address] )"}]
        answer = "The valid bit is TRUE and the tag matches the address [1]."
        review = {"claims": [{"answer_span": answer, "verdict": "supported", "citations": [1], "source_number": 1, "validation_errors": []}], "warnings": []}
        with patch("citation_verifier.verify_individual", return_value=review), patch("citation_verifier.question_alignment", return_value="irrelevant"):
            result, warning = ask_materials.verify_and_repair("What conditions must hold?", source, answer, "model", "reviewer", unittest.mock.Mock())
        self.assertEqual(result, answer)
        self.assertIn("reviewer disagreed", warning)

    def test_focus_does_not_discard_the_only_matching_identifier(self):
        sources = [{"number": 1, "text": "General source text."}, {"number": 2, "text": "Record TRACE-CASE-X7 contains the requested value."}]
        with patch("ask_materials.focus_sources", return_value=[sources[0]]), \
             patch("ask_materials.answer_with_citation_retry", return_value="Answer [2].") as generate, \
             patch("ask_materials.verify_and_repair", return_value=("Answer [2].", None)):
            result = ask_materials.answer_from_sources("What value is in TRACE-CASE-X7?", sources, "model", "reviewer", unittest.mock.Mock(), min_score=None)
        self.assertEqual(generate.call_args.args[1], sources)
        self.assertEqual(result["answer_kind"], "generated")

    def test_context_cap_preserves_a_late_identifier(self):
        sources = [{"number": i, "text": "General passage."} for i in range(1, 7)]
        sources[-1]["text"] = "Record TRACE-CASE-X7 contains the requested value."
        with patch("ask_materials.focus_sources", side_effect=lambda q, s: s), \
             patch("ask_materials.answer_with_citation_retry", return_value="Answer [6].") as generate, \
             patch("ask_materials.verify_and_repair", return_value=("Answer [6].", None)):
            ask_materials.answer_from_sources("What value is in TRACE-CASE-X7?", sources, "model", "reviewer", unittest.mock.Mock(), min_score=None)
        self.assertEqual(len(generate.call_args.args[1]), 6)

    def test_focused_passage_uses_local_number_and_restores_source_citation(self):
        sources = [{"number": 1, "text": "Other passage."}, {"number": 5, "text": "The useful source passage."}]
        with patch("ask_materials.focus_sources", return_value=[sources[1]]), \
             patch("ask_materials.answer_with_citation_retry", return_value="Useful fact [1].") as generate, \
             patch("ask_materials.verify_and_repair", return_value=("Useful fact [1].", None)) as verify:
            result = ask_materials.answer_from_sources("What is useful?", sources, "model", "reviewer", unittest.mock.Mock())
        self.assertEqual(generate.call_args.args[1][0]["number"], 1)
        self.assertEqual(verify.call_args.args[1][0]["number"], 1)
        self.assertEqual(result["answer"], "Useful fact [5].")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(ask_materials.remap_citations("Both [1, 2][1].", {1: 5, 2: 3}), "Both [5, 3][5].")

    def test_single_source_label_is_normalized_before_verification(self):
        source = [{"number": 1, "text": "Valid and tag must match."}]
        self.assertEqual(ask_materials.normalize_single_source_citations("Both conditions [2].", source), "Both conditions [1].")
        self.assertEqual(ask_materials.normalize_single_source_citations("Array x[2] is indexed [2].", source), "Array x[2] is indexed [1].")
        self.assertEqual(ask_materials.normalize_single_source_citations("Claims [2].", source * 2), "Claims [2].")
        with patch("ask_materials.generate", return_value="Both conditions [2]."):
            answer = ask_materials.answer_with_citation_retry("Conditions?", source, "model", unittest.mock.Mock())
        self.assertEqual(answer, "Both conditions [1].")

    def test_verification_failure_withholds_unverified_answer(self):
        with patch("citation_verifier.verify_individual", side_effect=RuntimeError("unavailable")):
            answer, warning = ask_materials.verify_and_repair("Question?", [], "Claim [1].", "model", "reviewer", unittest.mock.Mock())
        self.assertIsNone(answer)
        self.assertIn("unavailable", warning)

    def test_failed_verification_withholds_unverified_answer_and_lists_source(self):
        text = "Sample Topic Definition (Formal)\nA definition is here.\nAnother condition applies.\nExample:\nUnrelated."
        source = {"number": 3, "course": "CS1234", "relative_path": "Y1S1/CS1234/notes.pdf", "unit_type": "page", "unit_number": 8, "text": text}
        output = io.StringIO()
        with patch("sys.argv", ["ask_materials.py", "What is Sample Topic?"]), patch("sys.stdout", output), \
             patch("ask_materials.retrieve", return_value=[source]), \
             patch("ask_materials.generate", return_value="Unverified [1]."), \
             patch("ask_materials.verify_and_repair", return_value=(None, "Verifier could not confirm.")):
            ask_materials.main()
        self.assertIn("I could not verify the answer against the retrieved passages.", output.getvalue())
        self.assertIn("page 8", output.getvalue())
        self.assertNotIn("Unverified", output.getvalue())

    def test_unavailable_model_has_actionable_error(self):
        with patch("ask_materials.urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            with self.assertRaisesRegex(RuntimeError, "Cannot reach the local Ollama service"):
                ask_materials.generate("question", [], "model")

    def test_incomplete_index_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "checkpoint.json").write_text('{"complete": false}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                ask_materials.check_index(path, None)

    def test_unified_context_window_prevents_runner_reloads(self):
        self.assertEqual(ask_materials.DEFAULT_NUM_CTX, 4096)
        sources = [{"number": 1, "text": "A definition."}]
        response = lambda content: io.BytesIO(json.dumps({"message": {"content": content}, "done_reason": "stop"}).encode())
        with patch("ask_materials.urllib.request.urlopen", return_value=response("Answer [1].")) as gen_call:
            ask_materials.generate("Question?", sources, "model")
        self.assertEqual(json.loads(gen_call.call_args.args[0].data)["options"]["num_ctx"], 4096)

    def test_streaming_local_chat_records_ttft_and_enforces_length_guard(self):
        from observability import TraceSession
        chunks = [
            json.dumps({"message": {"content": "Supported "}, "done": False}).encode() + b"\n",
            json.dumps({"message": {"content": "claim [1]."}, "done": True, "done_reason": "stop"}).encode() + b"\n",
        ]
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            with TraceSession(enabled=True, output_dir=Path(directory)):
                with patch("ask_materials.urllib.request.urlopen", return_value=io.BytesIO(b"".join(chunks))) as call:
                    result = ask_materials.local_chat({"model": "m", "stream": False}, on_token=seen.append)
            trace = json.loads(next(Path(directory).glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual(result, "Supported claim [1].")
        self.assertEqual(seen, ["Supported ", "claim [1]."])
        self.assertTrue(json.loads(call.call_args.args[0].data)["stream"])
        self.assertEqual(trace["spans"][0]["metrics"]["streamed_chunks"], 2)
        self.assertGreaterEqual(trace["spans"][0]["metrics"]["ttft_ms"], 0)
        truncated = io.BytesIO(json.dumps({"message": {"content": "Partial"}, "done": True, "done_reason": "length"}).encode() + b"\n")
        with patch("ask_materials.urllib.request.urlopen", return_value=truncated):
            with self.assertRaises(ask_materials.IncompleteGenerationError):
                ask_materials.local_chat({"model": "m"}, on_token=lambda _: None)

    def test_sources_print_before_generation_and_verified_cache_ignores_withheld(self):
        source = {"number": 1, "course": "CS2040C", "relative_path": "Y2S1/CS2040C/slides.pdf", "unit_type": "page", "unit_number": 21, "score": 0.9, "text": "Definition."}
        events = []
        class TrackingOut(io.StringIO):
            def write(self, s):
                if "Retrieved sources:" in s:
                    events.append("sources")
                return super().write(s)
        def fake_answer(*args, **kwargs):
            events.append("answer")
            return {"answer": "Verified [1].", "answer_kind": "generated", "warnings": [], "verification_enabled": True}
        with tempfile.TemporaryDirectory() as directory:
            cache_file = Path(directory) / "cache.json"
            out1 = TrackingOut()
            with patch.object(ask_materials, "ANSWER_CACHE_FILE", cache_file), \
                 patch("guardrails.GUARDRAIL_LOG_FILE", Path(directory) / "audit.jsonl"), \
                 patch("sys.argv", ["ask_materials.py", "What is a definition?", "--cache", "--no-stream"]), \
                 patch("sys.stdout", out1), \
                 patch("ask_materials.retrieve", return_value=[source]), \
                 patch("ask_materials.answer_from_sources", side_effect=fake_answer) as mocked_ans:
                ask_materials.main()
            self.assertEqual(events, ["sources", "answer"])
            self.assertEqual(mocked_ans.call_count, 1)
            out2 = io.StringIO()
            with patch.object(ask_materials, "ANSWER_CACHE_FILE", cache_file), \
                 patch("guardrails.GUARDRAIL_LOG_FILE", Path(directory) / "audit.jsonl"), \
                 patch("sys.argv", ["ask_materials.py", "What is a definition?", "--cache", "--no-stream"]), \
                 patch("sys.stdout", out2), \
                 patch("ask_materials.retrieve", return_value=[source]), \
                 patch("ask_materials.answer_from_sources", side_effect=AssertionError("should hit cache")):
                ask_materials.main()
            self.assertIn("Verified [1].", out2.getvalue())
            # Withheld responses must never be cached.
            cache_file2 = Path(directory) / "cache2.json"
            ask_materials.save_cached_answer("k", {"answer": "Withheld", "answer_kind": "withheld", "warnings": []}, cache_file2)
            self.assertFalse(cache_file2.exists())


if __name__ == "__main__":
    unittest.main()
