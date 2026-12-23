import unittest
from unittest.mock import patch

from claim_evidence_selection import select_evidence_span, selected_span_retry


class ClaimEvidenceSelectionTests(unittest.TestCase):
    def test_exact_offsets_preserve_multiline_source(self):
        text = 'A heading\r\nThe blue cache block stores the data.\r\nThe valid bit is required.\r\nUnrelated line.'
        span = select_evidence_span(text, 'The valid bit and cache block store the data [1].')
        self.assertIsNotNone(span)
        self.assertEqual(text[span['source_char_start']:span['source_char_end']], span['text'])
        self.assertIn('valid bit', span['text'])
        self.assertIn('cache block', span['text'])

    def test_following_context_is_kept_after_best_match(self):
        text = 'The blue cache block stores the data.\nA qualifying exception follows.\nMore surrounding context.'
        span = select_evidence_span(text, 'The blue cache block stores the data [1].')
        self.assertIn('A qualifying exception follows.', span['text'])
        self.assertEqual(text[span['source_char_start']:span['source_char_end']], span['text'])

    def test_line_numbers_count_blank_lines(self):
        text = 'Heading\n\nThe cache tag identifies the memory block.\nFurther context.'
        span = select_evidence_span(text, 'The cache tag identifies the memory block [1].')
        self.assertEqual(span['source_line_start'], 3)
        self.assertEqual(span['source_line_end'], 4)

    def test_acceptance_requires_both_span_judgments_and_exact_citation(self):
        text = 'The valid cache bit and the stored tag both must match before a cache hit.'
        source = {'number': 1, 'text': text, 'start_char': 20}
        original = {'verdict': 'unclear', 'operational_accept': False}
        answer = 'The valid cache bit and stored tag must match for a cache hit [1].'
        with patch('claim_evidence_selection.judge_span', return_value={'verdict': 'supported'}):
            good = selected_span_retry(answer, source, {'nli_label': 'entailment'}, original,
                                       lambda *_: {'nli_label': 'entailment'}, 'model')
            bad = selected_span_retry(answer, source, {'nli_label': 'entailment'}, original,
                                      lambda *_: {'nli_label': 'contradiction'}, 'model')
            uncited = selected_span_retry(answer.replace('[1]', '[2]'), source, {'nli_label': 'entailment'}, original,
                                          lambda *_: {'nli_label': 'entailment'}, 'model')
        self.assertTrue(good['operational_accept'])
        self.assertEqual(good['selected_span']['unit_char_start'], 20)
        self.assertFalse(bad['operational_accept'])
        self.assertFalse(uncited['operational_accept'])
        self.assertFalse(original['operational_accept'])

    def test_no_override_for_full_passage_nonentailment(self):
        with patch('claim_evidence_selection.judge_span') as reviewer:
            result = selected_span_retry('A claim [1].', {'number': 1, 'text': 'text'},
                                         {'nli_label': 'neutral'}, {'verdict': 'unclear', 'operational_accept': False}, None, 'model')
        reviewer.assert_not_called()
        self.assertFalse(result['operational_accept'])


if __name__ == '__main__': unittest.main()
