"""Create source-backed and synthetic development cases for math checks."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'evaluation/claim_pairs_development_v3.json'
OUT = ROOT / 'evaluation/math_guard_development_v1.json'

SOURCE_CASES = [
    ('src_bound_01', 'bigo_s', r'T(n) \geq c\cdot f(n)', 'flag', 'The formal upper bound alone does not establish a lower bound.'),
    ('src_bound_02', 'bigo_s', 'T(n) <= c*f(n)', 'no_flag', 'The formal source gives a non-strict upper bound.'),
    ('src_bound_03', 'bigo_s', 'c f(n) ≥ T(n)', 'no_flag', 'This is the same upper bound written in reverse.'),
    ('src_bound_04', 'bigo_s', 'c f(n) ≤ T(n)', 'flag', 'This reverses the bound.'),
    ('src_bound_05', 'bigo_s', 'T(n) < c f(n)', 'flag', 'A non-strict inequality alone does not establish strict inequality.'),
    ('src_bound_06', 'bigo_s', 'n ≥ n0', 'no_flag', 'The stated n > n0 condition implies n ≥ n0.'),
    ('src_bound_07', 'bigo_s', 'n < n0', 'flag', 'The source gives n > n0.'),
    ('src_limit_01', 'calculus_s', 'h → ∞', 'flag', 'The derivative definition takes h to zero.'),
    ('src_limit_02', 'calculus_s', r'\lim_{h\to 0}', 'no_flag', 'The derivative definition takes h to zero.'),
    ('src_limit_03', 'calculus_s', 'h → 0^+', 'no_flag', 'A two-sided zero limit includes the right-sided approach.'),
    ('src_limit_04', 'calculus_s', 'h → -∞', 'flag', 'The derivative definition takes h to zero, not negative infinity.'),
    ('src_limit_05', 'calculus_s', 'h tends to 1', 'flag', 'The definition takes h to zero, not one.'),
    ('src_limit_06', 'calculus_s', 'z → 0', 'unmatched', 'The evidence discusses h, not z.'),
]

SYNTHETIC = [
    ('syn_01', 'x >= 3', 'x <= 3', 'flag', 'Non-strict upper bound does not establish lower bound.'),
    ('syn_02', '3 >= x', 'x ≤ 3', 'no_flag', 'Same relation with sides reversed.'),
    ('syn_03', '3 <= x', 'x ≤ 3', 'flag', 'Reversed upper bound is not established.'),
    ('syn_04', 'x < 3', 'x ≤ 3', 'flag', 'Non-strict does not establish strict.'),
    ('syn_05', 'x ≤ 3', 'x < 3', 'no_flag', 'Strict implies non-strict.'),
    ('syn_06', 'x = 3', 'x ≤ 3', 'flag', 'Upper bound alone does not establish equality.'),
    ('syn_07', 'x ≥ 3', 'x = 3', 'no_flag', 'Equality implies a non-strict lower bound.'),
    ('syn_08', r'A(x) \geq k\cdot B(x)', r'A(x) \leq k\cdot B(x)', 'flag', 'LaTeX lower bound reverses the upper bound.'),
    ('syn_09', 'k B(x) ≥ A(x)', 'A(x) <= k*B(x)', 'no_flag', 'Equivalent reversed product bound.'),
    ('syn_10', 'Q(t) is no less than a times R(t)', 'Q(t) is at most a times R(t)', 'flag', 'Natural-language bound directions differ.'),
    ('syn_11', 'Q(t) is no more than a times R(t)', 'Q(t) is at most a times R(t)', 'no_flag', 'Equivalent natural-language upper bounds.'),
    ('syn_12', 'cf(n) >= T(n)', 'T(n) <= c f(n)', 'unmatched', 'A function named cf is not implicitly a product c times f.'),
    ('syn_13', 't(n) >= c f(n)', 'T(n) <= c f(n)', 'unmatched', 'Mathematical identifiers are case-sensitive.'),
    ('syn_14', 'y >= 4', 'x <= 4', 'unmatched', 'The source mentions a different variable.'),
    ('syn_15', r'\lim_{x\to\infty}', r'\lim_{x\to 0}', 'flag', 'Infinity and zero are different targets.'),
    ('syn_16', 'x→-∞', 'x→+∞', 'flag', 'Positive and negative infinity differ.'),
    ('syn_17', 'x→0+', 'x→0', 'no_flag', 'A two-sided limit includes the right-hand approach.'),
    ('syn_18', 'x→0', 'x→0+', 'flag', 'A one-sided limit does not establish a two-sided one.'),
    ('syn_19', 'x→0-', 'x→0+', 'flag', 'Opposite one-sided approaches are different.'),
    ('syn_20', 'x approaches zero', 'x→-0.0', 'no_flag', 'Signed zero and zero are the same target.'),
    ('syn_21', 'x→2', 'x→2.0', 'no_flag', 'Equivalent finite decimal targets.'),
    ('syn_22', 'y→0', 'x→0', 'unmatched', 'The evidence has a different variable.'),
    ('syn_23', 'x→1/2', 'x→0', 'unrecognized', 'Fractional targets are intentionally not parsed as the integer 1.'),
    ('syn_24', 'The derivative exists.', 'The function is continuous.', 'unrecognized', 'A non-symbolic claim is not parsed.'),
    ('syn_25', 'x = 3', 'x ≤ 3 and x ≥ 3', 'no_flag', 'Both inequalities imply equality if they hold in the same context.'),
    ('syn_26', 'x = 3', 'x < 3 and x > 3', 'ambiguous', 'Inconsistent evidence should not be treated as proof.'),
]


def sha(text): return hashlib.sha256(text.encode('utf-8')).hexdigest()


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    data = json.loads(SOURCE.read_text(encoding='utf-8')); by_id = {c['id']: c for c in data['cases']}; cases = []
    for id, origin, claim, expected, note in SOURCE_CASES:
        record = by_id[origin]; src = record['source']; text = src['text']
        if origin == 'bigo_s':
            end = text.index('• Example:'); text = text[:end].rstrip()
        elif origin == 'calculus_s':
            end = text.index('Consider the tangent'); text = text[:end].rstrip()
        cases.append({'id': id, 'claim': claim, 'passage': text, 'expected': expected, 'rationale': note,
                      'origin': 'source_backed', 'source_path': src['relative_path'], 'unit_type': src['unit_type'],
                      'unit_number': src['unit_number'], 'source_text_sha256': src['text_sha256'],
                      'passage_sha256': sha(text), 'passage_char_start': 0, 'passage_char_end': len(text)})
    for id, claim, passage, expected, note in SYNTHETIC:
        cases.append({'id': id, 'claim': claim, 'passage': passage, 'expected': expected, 'rationale': note,
                      'origin': 'synthetic', 'passage_sha256': sha(passage)})
    out = {'id': 'math_guard_development_v1', 'description': 'Assistant-authored development cases for explicit mathematical mismatch checks, not evidence of general verifier quality.',
           'source_dataset_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           'limitations': 'Same assistant authored and reviewed the labels. Source cases share pages; many cases are synthetic. No held-out data used.', 'cases': cases}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Created {OUT} with {len(cases)} cases', flush=True)


if __name__ == '__main__': main()
