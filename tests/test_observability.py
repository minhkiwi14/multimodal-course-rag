import json
import tempfile
import csv
from unittest.mock import patch
import unittest
from pathlib import Path
from observability import TraceSession, traced
from evaluate_top_k import metrics
from evaluate_balanced_top_k import balanced_orders


class ObservabilityTests(unittest.TestCase):
    def test_nested_spans_redact_content_and_record_errors(self):
        @traced('inner')
        def inner(text):
            raise ValueError(text)
        @traced('outer')
        def outer(text):
            return inner(text)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                with TraceSession(enabled=True, output_dir=Path(directory)):
                    outer('private example')
            data = json.loads(next(Path(directory).glob('*.json')).read_text(encoding='utf-8'))
            self.assertNotIn('private example', json.dumps(data))
            self.assertEqual(data['status'], 'error')
            self.assertEqual([x['name'] for x in data['spans']], ['outer', 'inner'])
            self.assertEqual(data['spans'][1]['parent_span_id'], data['spans'][0]['span_id'])
            self.assertEqual(data['spans'][1]['error_type'], 'ValueError')
            self.assertGreaterEqual(data['spans'][1]['duration_ms'], 0)

    def test_explicit_content_capture(self):
        @traced('stage')
        def stage(text):
            return text.upper()
        with tempfile.TemporaryDirectory() as directory:
            with TraceSession(enabled=True, capture_content=True, output_dir=Path(directory)):
                stage('hello')
            data = json.loads(next(Path(directory).glob('*.json')).read_text(encoding='utf-8'))
            self.assertEqual(data['spans'][0]['input']['text'], 'hello')
            self.assertEqual(data['spans'][0]['output'], 'HELLO')

    def test_balanced_order_and_checkpoint(self):
        orders = balanced_orders([3, 5, 10], 12)
        self.assertEqual(len(orders), 12)
        for k in [3, 5, 10]:
            self.assertEqual([sum(order[pos] == k for order in orders) for pos in range(3)], [4, 4, 4])
        @traced('stage')
        def stage(text): return text
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with TraceSession(enabled=True, output_dir=folder / 'finished') as session:
                stage('private')
                session.checkpoint(folder / 'checkpoint.json')
                saved = json.loads((folder / 'checkpoint.json').read_text(encoding='utf-8'))
                self.assertEqual(saved['status'], 'running')
                self.assertNotIn('private', json.dumps(saved))
                self.assertEqual(saved['spans'][0]['name'], 'stage')

    def test_offline_extraction_traces_real_work_without_touching_materials(self):
        import extract_materials
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); materials = root / 'materials'; materials.mkdir()
            (materials / 'sample.txt').write_text('A small course note.', encoding='utf-8')
            inventory = root / 'files.csv'
            fields = ['decision','relative_path','year','semester','course','labels','flags']
            with inventory.open('w', encoding='utf-8', newline='') as handle:
                writer=csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
                writer.writerow(dict(decision='include',relative_path='sample.txt',year='1',semester='1',course='CS1000',labels='',flags=''))
            class Quiet:
                def update(self, message): pass
            with patch.object(extract_materials, 'SOURCE', materials), patch.object(extract_materials, 'INVENTORY', inventory), patch.object(extract_materials, 'OUTPUT', root / 'out'):
                with TraceSession(enabled=True, output_dir=root / 'trace'):
                    extract_materials.run_extraction(Quiet())
            data=json.loads(next((root/'trace').glob('*.json')).read_text(encoding='utf-8'))
            self.assertEqual(data['spans'][0]['name'], 'extraction')
            self.assertEqual(data['spans'][0]['status'], 'ok')
            self.assertGreaterEqual(data['spans'][0]['duration_ms'], 0)

    def test_known_hit_and_mrr(self):
        rows = [{'known_evidence_rank': 1}, {'known_evidence_rank': 3}, {'known_evidence_rank': None}]
        self.assertAlmostEqual(metrics(rows, 3)['known_evidence_hit_at_k'], 2/3)
        self.assertAlmostEqual(metrics(rows, 3)['known_evidence_mrr_at_k'], (1+1/3)/3)
        self.assertAlmostEqual(metrics(rows, 1)['known_evidence_hit_at_k'], 1/3)


if __name__ == '__main__':
    unittest.main()
