# Nested fractions, compound limits and bounded equivalence

The experimental math checks now translate bounded, balanced LaTeX `\frac`, `\dfrac` and `\tfrac` groups, including nested fractions, into expressions handled by the restricted parser. Bounded constant expressions can be compared as limit targets: for example, `(1+1)/4` and `0.5` have the same target. The original extracted source span and offsets are preserved; normalized issue snippets are inspection aids, not literal quotations.

`safe_math_expressions.py` uses Python's syntax-tree parser without evaluating document text. It performs exact rational constant arithmetic and bounded polynomial expansion. It can identify examples such as `x+y` and `y+x`, or `x*(y+1)` and `x*y+x`, as equivalent. Symbolic multiplication order is preserved, and variable denominators are not cancelled: `x*y` and `y*x` remain distinct, as do `x/x` and `1`. Expansion, expression size, coefficients and nesting are bounded. This is a restricted symbolic check, not a general algebra or limit proof system.

Symbolic or domain-dependent targets, many LaTeX constructs, implicit multiplication such as `2(x+1)`, one-sided compound targets, variable-denominator cancellation and many identities remain unsupported. Partial, unrecognized, unmatched or non-flagged cases are not established as supported; the experimental gate may still rely on the existing model decision when the checker cannot decide. Applying checks to a full cited source can mix unrelated contexts and create unnecessary flags. The checks are not connected to the main answering pipeline.

The new `evaluation/math_guard_development_v6.json` contains 95 assistant-authored and reviewed cases: 21 based on two previously reviewed course pages and 74 synthetic cases. The parser and these labels were developed together; they are not an independent assessment.

| Check-level outcome | Previous parser | Expanded parser |
|---|---:|---:|
| Labeled mismatches flagged | 28/37 | 37/37 |
| Compatible cases falsely flagged | 0/32 | 0/32 |
| Compatible cases checked without a flag | 23/32 | 32/32 |
| All labeled outcomes matched, including unresolved cases | 76/95 | 95/95 |

The labeled outcomes include 13 unmatched, 9 unrecognized, 2 ambiguous and 2 partial cases. These results reflect this small development set, not general mathematical accuracy. The previous version is preserved in `evaluation/baselines/symbolic_claim_guards_v3.py` together with its separate expression-parser snapshot. Per-case outcomes, dataset hash and parser hashes are in `experiments/math_guard/20261209T082400_822038Z/results.json`.

In the separate larger-model regressions, the 12-claim additional set had 2/6 supported claims and 0/6 unsupported claims accepted, with or without the checks. In the 24-claim set, the same-run unchecked span path accepted 8/12 supported and 2/12 unsupported claims; after the checks it accepted 8/12 supported and 0/12 unsupported. The two withheld claims were the previously observed Big O and derivative-limit mismatches. These results are from small development sets, and model decisions can vary between runs. Results: `experiments/claim_pairs_stronger/20261209T082448_145794Z/results.json` and `experiments/claim_pairs_stronger/20261209T082605_777083Z/results.json`.

The parser was designed and adjusted using development examples, and the same assistant authored and reviewed their labels. Neither the held-out set nor its labels were read or used. Independent labels and broader unseen examples are needed before using these checks in normal answering.

Reproduce:

```powershell
python evaluate_math_guard.py --dataset evaluation\math_guard_development_v6.json
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

All commands show progress and write generated artifacts outside `materials/`.
