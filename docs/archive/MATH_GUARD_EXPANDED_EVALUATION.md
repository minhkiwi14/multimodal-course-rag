# Expanded mathematical-claim checks

`symbolic_claim_guards.py` now recognizes a wider set of simple comparisons and limits:

- Symbolic inequalities (`<`, `≤`, `<=`, `=`, `≥`, `>=`, `>`) and existing natural-language bounds, including a comparison with its operands reversed.
- Strict versus non-strict inequalities, numeric bounds, explicit multiplication, and single-letter implicit coefficients. Mathematical identifier case is preserved; a function named `cf(n)` is not conflated with `c f(n)`.
- Common LaTeX operators (`\leq`, `\geq`, `\to`, `\infty`, `\cdot`), signed infinity, decimal targets and simple one-sided limits. Normalized snippets in issue records are for inspection; the selected source text and offsets remain unchanged.
- Parsing status (`checked`, `unmatched`, `partial`, or `unrecognized`) and ambiguity counts. Compound arithmetic, fractional limit targets and nested expressions are not intentionally parsed. A non-flagged or unrecognized claim is not proven supported.

The checks withhold a previously accepted claim when a recognized comparison or limit target is not established by the cited text. They do not claim the proposition is necessarily false. The experimental comparison applies them both to accepted selected spans and to claims accepted by the original larger-model gate; in the latter case it examines the full cited source. Full-source inspection can encounter unrelated examples or expressions, so any flag still needs context review. Checks are not connected to the main answering pipeline.

The new `evaluation/math_guard_development_v3.json` contains 47 assistant-authored and reviewed check-level cases: 17 based on two previously reviewed course pages and 30 synthetic notation cases. The expected outcomes include mismatches, compatible comparisons, unmatched expressions, unrecognized notation and ambiguous evidence. The set was developed alongside the parser; it is not independent validation.

| Check-level measure | Earlier parser | Expanded parser |
|---|---:|---:|
| Labeled mismatches flagged | 6/19 | 19/19 |
| Compatible cases falsely flagged | 0/16 | 0/16 |
| Compatible cases checked without a flag | Coverage not reported | 16/16 |
| Expected unmatched correctly reported | Coverage not reported | 5/5 |
| Expected unrecognized correctly reported | Coverage not reported | 6/6 |
| Expected ambiguous correctly reported | Coverage not reported | 1/1 |

The earlier parser did not report parsing coverage, and it flagged one fractional-limit case after reading only part of its target; that case is explicitly unrecognized by the expanded parser. The 47-case result includes all outcomes, including unknown and ambiguous, and must not be interpreted as general mathematical accuracy.

In the separate paired larger-model development runs, the additional 12-claim set had 0/6 unsupported claims accepted both before and after the checks, with 1/6 supported claims accepted in each. In the 24-claim set, the unchecked span path accepted 2/12 unsupported and 10/12 supported claims; the checked path accepted 0/12 unsupported and 10/12 supported claims. The two withheld cases were the Big O inequality and derivative limit, one of which had been accepted directly by the original gate. The model's outputs vary between runs; these comparisons use the same within-run model decisions. Counting unclear as incorrect, the 24-case accuracy remained 17/24 before and after the checks.

Check-level results: `experiments/math_guard/20261209T075904_011180Z/results.json`. Larger-model results: `experiments/claim_pairs_stronger/20261209T075916_625684Z/results.json` (additional) and `experiments/claim_pairs_stronger/20261209T075954_174813Z/results.json` (version 3). Records include code and dataset hashes, parsing statuses, decisions and source metadata.

The source-backed cases share pages, and the same assistant authored and reviewed the labels. The parser was adjusted while inspecting these development examples. Results are not evidence of general mathematical reliability; more independently reviewed examples and unrecognized-notation handling are needed. No held-out set was read or used.

Reproduce:

```powershell
python evaluate_math_guard.py --dataset evaluation\math_guard_development_v3.json
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

All commands show progress and write outside `materials/`.
