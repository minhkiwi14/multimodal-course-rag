# Rational identities and domain-condition checks

The experimental guard now recognizes a bounded family of **univariate rational identities** with a linear denominator. For example, it can compare `(x*x-1)/(x-1)` with `x+1` when both the claim and the cited comparison line explicitly say `for real scalar x with x≠1`. It performs exact rational polynomial division only when the denominator is a nonzero constant multiple of `x-a`, both lines contain the same local exclusion `x≠a`, and division leaves zero remainder. Scaled denominators and fractional exclusions are handled within the parser's bounds. The shared exclusions are recorded for review.

The guard can use the same limited equivalence for symbolic limit targets when both contexts provide the matching exclusion. Missing, different, negated, disjunctive or contradictory conditions do not authorize cancellation. A condition on a different line is not assumed to apply. Unknown domains and nonmatching expressions remain unmatched or ambiguous rather than being declared false.

The implementation in `safe_math_expressions.py` uses bounded syntax trees and exact rational arithmetic; it does not execute document text. Its supported rational cancellation is intentionally narrow: it does not prove arbitrary multivariate rational identities, factor arbitrary symbolic denominators, infer general positivity conditions, or resolve every domain and scoping convention. Applying a textual qualifier by line is not formal scope analysis. A non-flagged, unmatched, ambiguous or unrecognized case is not proof of support; unrecognized cases still rely on the existing model decision. These checks remain experimental and are not connected to the main answering pipeline.

`evaluation/math_guard_development_v9.json` contains 149 assistant-authored and reviewed development cases: 23 based on two previously reviewed course pages and 126 synthetic cases. Version 9 adds rational comparisons and targets with valid, missing, wrong, negated, disjunctive and conflicting domain conditions. The same assistant developed the checks and labels; this is not an independent evaluation.

| Check-level outcome | Previous parser | Expanded parser |
|---|---:|---:|
| Labeled mismatches flagged | 42/44 | 44/44 |
| Compatible cases falsely flagged | 0/50 | 0/50 |
| Compatible cases checked without a flag | 43/50 | 50/50 |
| All labeled outcomes matched, including unresolved cases | 140/149 | 149/149 |

The expected outcomes include 37 unmatched, 8 unrecognized, 8 ambiguous and 2 partial cases. These development-tuned results do not establish general mathematical reliability. The previous parser and its separate dependency are preserved under `evaluation/baselines/`. Per-case results, source metadata and hashes are in `experiments/math_guard/20261209T084906_559858Z/results.json`.

The larger-NLI regression was also rerun. In the 12-claim additional set, both unchecked and checked span paths accepted 2/6 supported and 0/6 unsupported claims. In the 24-claim set, the unchecked span path accepted 8/12 supported and 2/12 unsupported claims; the checked path accepted 8/12 supported and 0/12 unsupported. The two blocked claims were the prior Big O and derivative-limit mismatches, which became unclear. These small, previously inspected sets do not establish zero false-support risk, and model decisions may vary between runs. Results: `experiments/claim_pairs_stronger/20261209T084938_730348Z/results.json` and `experiments/claim_pairs_stronger/20261209T085024_579893Z/results.json`.

No held-out set or labels were read or used. Independent label review and unseen examples are needed before considering use in normal answering.

Reproduce:

```powershell
python evaluate_math_guard.py --dataset evaluation\math_guard_development_v9.json
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

The commands show progress and write outside `materials/`.
