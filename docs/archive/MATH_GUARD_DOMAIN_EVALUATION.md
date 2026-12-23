# Symbolic targets, implicit multiplication and scoped domain checks

The experimental guard now recognizes bounded symbolic limit targets such as `x→a` and `x→a+1`. It compares equivalent supported forms and can detect a provably nonzero constant difference, such as `a+1` versus `a`. Different symbols such as `a` and `b` may have equal values, so the check reports ambiguity rather than asserting a mismatch. Variable-denominator targets remain ambiguous without a matching explicit domain condition.

`safe_math_expressions.py` supports selected unambiguous implicit products, including `2x`, `2(x+1)`, `2f(x)` and adjacent grouped factors such as `(x+1)(x-1)`. A name followed by parentheses, such as `x(y+1)`, can mean a function call and is not automatically treated as multiplication. Calls of a function result such as `f(x)(y)` remain unsupported. Expressions are parsed into bounded syntax trees and never executed.

The domain-dependent extension is intentionally narrow. It can simplify `x/x` and `x^0` when **both** the claim and cited comparison line explicitly state the same nonzero scalar condition, for example `for nonzero scalar x`. It does not infer the condition from ordinary `x ≠ 0` without the scalar qualifier, transfer a condition across lines, simplify arbitrary rational identities, or assume a condition stated only in one side. Negated or explicitly inconsistent qualifiers are not used. Shared assumptions are recorded in the inspection. This is pattern-based scope handling, not formal semantic analysis; complicated wording and context can still be misread. Unknown, unmatched, ambiguous, partial and non-flagged cases are not proof of support, and unrecognized cases still rely on the existing model decision. The checks remain experimental and are not enabled in the main answering pipeline.

The versioned `evaluation/math_guard_development_v8.json` has 125 assistant-authored and reviewed development cases: 21 are based on two previously reviewed course pages and 104 are synthetic. The same assistant designed the parser and labels while inspecting these development cases; this is not an independent accuracy estimate.

| Check-level outcome | Previous parser | Expanded parser |
|---|---:|---:|
| Labeled mismatches flagged | 37/42 | 42/42 |
| Compatible cases falsely flagged | 0/43 | 0/43 |
| Compatible cases checked without a flag | 32/43 | 43/43 |
| All expected outcomes matched, including unresolved cases | 103/125 | 125/125 |

The expected outcomes include 23 unmatched, 8 unrecognized, 7 ambiguous and 2 partial cases. Zero observed errors on this development-tuned set does not establish general correctness. The previous parser and its separate dependency are preserved under `evaluation/baselines/`; the per-case results and hashes are in `experiments/math_guard/20261209T083844_942158Z/results.json`.

The larger-NLI regression was also rerun. On the 12-claim additional set, the unchecked and checked span paths both accepted 2/6 supported and 0/6 unsupported claims. On the 24-claim set, the unchecked span path accepted 8/12 supported and 2/12 unsupported claims, while the checked path accepted 8/12 supported and 0/12 unsupported. The Big O and derivative mismatches became unclear. These are small development sets; model decisions vary between runs and zero observed false support does not establish safety. Results are `experiments/claim_pairs_stronger/20261209T083858_406591Z/results.json` and `experiments/claim_pairs_stronger/20261209T084018_101830Z/results.json`.

No held-out set or labels were read or used. Independent review and broader unseen examples are needed before enabling these checks for normal answering.

Reproduce:

```powershell
python evaluate_math_guard.py --dataset evaluation\math_guard_development_v8.json
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

The commands show progress and write outside `materials/`.
