"""Version page-reviewed labels and create additional development pairs."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / 'evaluation/claim_pairs_development_v2.json'
RUN = ROOT / 'experiments/top_k/20261209T042955_708072Z/results.json'
V3 = ROOT / 'evaluation/claim_pairs_development_v3.json'
EXTRA = ROOT / 'evaluation/claim_pairs_additional_development_v1.json'
SPECS = [
    ('extra_bigo', 'y2s1_big_o_01_paraphrase', 'The slide concludes that 453n - 123 is O(n). [1].', 'The slide concludes that 453n - 123 is O(1). [1].', 'The worked example states O(n), not O(1).'),
    ('extra_eigenspace', 'dev_extra_eigenspace', 'The notes say the eigenspace includes the zero vector. [1].', 'The notes say the eigenspace excludes the zero vector. [1].', 'The eigenspace is described as eigenvectors together with zero.'),
    ('extra_ode', 'dev_extra_linear_ode', 'The slide asks whether the initial value problem has a unique solution. [1].', 'The slide asserts that every initial value problem has a unique solution. [1].', 'The source asks the question for a first-order linear IVP; it does not assert the universal claim.'),
    ('extra_convolution', 'dev_extra_convolution', 'The slide says convolution results across all input channels are summed. [1].', 'The slide says convolution results across input channels are not summed. [1].', 'The slide explicitly states the results are summed.'),
    ('extra_bleu', 'dev_extra_bleu', 'The project document says the BLEU brevity penalty penalizes overly short translations. [1].', 'The project document says the BLEU brevity penalty penalizes overly long translations. [1].', 'The project document names overly short translations.'),
    ('extra_cache', 'dev_extra_cache_write', 'For a write-around miss, the slide says not to load the block into cache and to write directly to main memory. [1].', 'For a write-around miss, the slide says to load the block into cache before writing. [1].', 'The write-around option says not to load the block and to write directly to memory.'),
]


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if V3.exists() or EXTRA.exists():
        raise FileExistsError('Refusing to overwrite versioned evaluation data')
    v2 = json.loads(V2.read_text(encoding='utf-8'))
    reviewed = copy.deepcopy(v2)
    reviewed.update(id='claim_pairs_development_v3', parent_dataset_sha256=file_hash(V2),
                    description='Version 2 labels visually checked against the original PDF pages; no labels changed.',
                    review_limitations='Same assistant authored and reviewed labels; not independent human review. Verifier still receives extracted text, which can differ from the page.')
    source_hashes = {}
    for case in reviewed['cases']:
        source = case['source']; path = ROOT / 'materials' / source['relative_path']
        source_hashes.setdefault(str(path), file_hash(path))
        case['page_review'] = {'method': 'visual rendering of original PDF page', 'reviewer': 'assistant, not independent',
                               'source_file_sha256': source_hashes[str(path)], 'page_index_1based': source['unit_number'],
                               'decision': 'label retained', 'rationale': case['review_note']}
    run = json.loads(RUN.read_text(encoding='utf-8'))['runs'][0]['cases']
    cases = []
    for name, case_id, positive, negative, note in SPECS:
        entry = next(c for c in run if c['case']['id'] == case_id)
        source = copy.deepcopy(next(h for h in entry['hits'] if any(h['relative_path'] == e['path'] and h['unit_number'] == e['unit_number'] and h['unit_type'] == e['unit_type'] for e in entry['case']['evidence'])))
        source['number'] = 1; source['text_sha256'] = hashlib.sha256(source['text'].encode('utf-8')).hexdigest()
        original = ROOT / 'materials' / source['relative_path']
        for suffix, text, gold in [('s', positive, 'supported'), ('u', negative, 'unsupported')]:
            cases.append({'id': name + '_' + suffix, 'course': source['course'], 'claim': text, 'gold': gold,
                          'source': copy.deepcopy(source), 'review_note': note,
                          'page_review': {'method': 'visual rendering of original PDF page', 'reviewer': 'assistant, not independent',
                                          'source_file_sha256': file_hash(original), 'page_index_1based': source['unit_number']},
                          'origin_development_case': case_id})
    data = {'id': 'claim_pairs_additional_development_v1', 'description': 'Twelve new claims from six additional development pages, assistant-authored and visually page-reviewed.',
            'origin_run': str(RUN.relative_to(ROOT)).replace('\\', '/'), 'review_limitations': 'Same assistant authored and reviewed labels; matched pairs share source pages. Development examples are not held out.', 'cases': cases}
    for path, obj in [(V3, reviewed), (EXTRA, data)]:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'Wrote {path}: {len(obj["cases"])} cases', flush=True)


if __name__ == '__main__':
    main()
