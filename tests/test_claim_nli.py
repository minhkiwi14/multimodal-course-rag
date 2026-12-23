import unittest
from types import SimpleNamespace

import numpy as np

from evaluate_claim_nli import infer, summarize


class ClaimNLITests(unittest.TestCase):
    def test_pair_order_citation_removal_and_label_mapping(self):
        class Tokenizer:
            def encode(self, premise, hypothesis):
                self.pair = (premise, hypothesis)
                return SimpleNamespace(ids=[1, 2, 3], attention_mask=[1, 1, 1])
        class Session:
            def run(self, _, inputs):
                self.inputs = inputs
                return [np.array([[0.0, 4.0, -1.0]])]
        tokenizer, session = Tokenizer(), Session()
        result = infer(session, tokenizer, 'Passage text.', 'A claim [1].',
                       {'0': 'contradiction', '1': 'entailment', '2': 'neutral'}, 512)
        self.assertEqual(tokenizer.pair, ('Passage text.', 'A claim .'))
        self.assertEqual(result['verdict'], 'supported')
        self.assertEqual(result['nli_label'], 'entailment')
        self.assertEqual(session.inputs['input_ids'].shape, (1, 3))

    def test_long_inputs_fail_instead_of_silent_truncation(self):
        class Tokenizer:
            def encode(self, *_):
                return SimpleNamespace(ids=[1] * 513, attention_mask=[1] * 513)
        with self.assertRaisesRegex(ValueError, 'no truncation'):
            infer(None, Tokenizer(), 'passage', 'claim', {}, 512)

    def test_errors_do_not_count_as_correct(self):
        summary = summarize([{'gold': 'supported', 'verdict': 'error'},
                             {'gold': 'unsupported', 'verdict': 'supported', 'nli_label': 'entailment'}])
        self.assertEqual(summary['errors'], 1)
        self.assertEqual(summary['false_support'], 1)
        self.assertEqual(summary['accuracy_counting_errors_as_incorrect'], 0)


if __name__ == '__main__':
    unittest.main()
