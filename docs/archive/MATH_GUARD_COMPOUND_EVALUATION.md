# Fractional limits and compound mathematical expressions

The experimental mathematical guard now handles a bounded subset of fractional limits, nested function expressions and compound arithmetic. For example, it compares `1/2` with `0.5` exactly and recognizes simple numeric LaTeX fractions; compares structurally identical terms such as `f(g(x))`; and folds bounded numeric arithmetic such as `3+1` to `4`. It does not assume arbitrary algebraic equivalence: for example, it does not identify `x+y` and `y+x` as equivalent.

`safe_math_expressions.py` parses a restricted Python-style syntax tree without evaluating source text or calling functions from it. It permits named scalar terms, one-argument function notation, basic arithmetic and bounded non-negative integer powers. It rejects attributes, executable-looking constructs, division by zero, unsupported operators and oversized inputs. This is not a general-purpose mathematical proof engine. Nested or compound limit targets such as `(1+1)/4`, symbolic limit targets, complex LaTeX fractions, implicit algebraic transformations and many textbook notations remain unsupported. Mixed claims that are only partly parsed are marked `partial`. A non-flagged, unmatched, partial, ambiguous or unrecognized result is not proof of support; unrecognized cases continue to rely on the existing model decision.

The new `evaluation/math_guard_development_v5.json` has 71 assistant-authored and reviewed development cases: 19 based on two previously reviewed course pages and 52 synthetic cases. It includes the earlier notation cases, simple fractions, nested functions, arithmetic, invalid input and partial-coverage checks. The same assistant designed the parser and labels using these development cases; the set is not independent, and source-backed cases share pages.

| Check-level outcome | Earlier parser | Expanded parser |
|---|---:|---:|
| Labeled mismatches flagged | 19/28 | 28/28 |
| Compatible cases falsely flagged | 0/23 | 0/23 |
| Compatible cases checked without a flag | 16/23 | 23/23 |
| All expected outcome categories matched | 48/71 | 71/71 |

The 71 labeled outcomes include 9 unmatched, 7 unrecognized, 2 ambiguous and 2 partial cases. Perfect agreement on this small, development-tuned set is not an independent estimate of mathematical accuracy. The earlier parser results come from the frozen `evaluation/baselines/symbolic_claim_guards_v2.py`; both versions were evaluated on the same cases. The exact per-case decisions, hashes and source metadata are in `experiments/math_guard/20261209T081557_872541Z/results.json`.

The larger-NLI regression was also rerun using the experimental span path and the expanded guard. On 12 additional claims, it accepted 2/6 supported and 0/6 unsupported claims. On the 24 previously reviewed claims, the same-run unchecked span path accepted 10/12 supported and 2/12 unsupported claims, while the checked path accepted 10/12 supported and 0/12 unsupported; the Big O and derivative mismatches became unclear. These are small development sets, and zero observed false support does not establish reliability. The model outputs may vary across runs. Results: `experiments/claim_pairs_stronger/20261209T081615_233647Z/results.json` and `experiments/claim_pairs_stronger/20261209T081704_443238Z/results.json`.

These checks remain in the experimental evaluation path rather than the main answering pipeline. No held-out set was read or used.

Reproduce:

```powershell
python evaluate_math_guard.py --dataset evaluation\math_guard_development_v5.json
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

The commands show progress and write generated artifacts outside `materials/`.
