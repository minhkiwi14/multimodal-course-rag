# Explicit mathematical-claim checks

`symbolic_claim_guards.py` adds two narrow, conservative checks to the experimental exact-span verifier:

- For claims that explicitly use “at least,” “at most,” “no less than,” or “no more than” with a recognized function/product expression, it compares matching expressions and direction with explicit inequalities in the selected passage. An upper bound alone does not establish a lower bound, or vice versa; equality can satisfy both, so the check withholds rather than calling the claim mathematically false.
- For recognized forms such as `h approaches infinity` and `h→0`, it compares explicit limit targets for the same named variable. A different target in the cited span leads to withholding.

The checks operate on a newly accepted exact-span retry, after both local models' checks. When triggered they turn its result into `unclear`, remove its accepted-evidence fields, and retain the exact matched expressions and earlier review for inspection. They do not change decisions made directly by the original larger-model gate and are not enabled in the main answering pipeline. They are pattern checks, not a mathematical proof system: they do not understand arbitrary notation, algebraic equivalence, implicit conditions, or every limit syntax. A claim with unrecognized notation or no detected mismatch is still subject to the model-based decision; the absence of a flag does not establish support. Context, extraction errors, multiple unrelated expressions using the same variable, and valid alternative formulations can cause mistakes or unnecessary withholding.

The evaluation computes the unchecked and checked span results from the same model decisions in each run:

| Measure | Additional, unchecked | Additional, checked | Version 3, unchecked | Version 3, checked |
|---|---:|---:|---:|---:|
| Supported claims accepted | 1/6 | 1/6 | 10/12 | 10/12 |
| Unsupported claims accepted | 0/6 | 0/6 | 2/12 | 0/12 |
| Unclear across all claims | 4/12 | 4/12 | 5/24 | 7/24 |
| Correct, counting unclear/errors as incorrect | 7/12 | 7/12 | 17/24 | 17/24 |

The two changed cases were `bigo_u` and `calculus_u`: the upper-bound passage and zero-limit passage no longer produced an accepted lower-bound or infinity-limit claim. They became `unclear`, not `unsupported`, so accuracy counting abstention as incorrect did not change. No supported accepted case was lost in these particular runs.

Final paired results: `experiments/claim_pairs_stronger/20261209T074032_769258Z/results.json` (additional set) and `experiments/claim_pairs_stronger/20261209T074101_300565Z/results.json` (version 3). Each records the model and code hashes, selected span and source offsets, unguarded and guarded outcomes, and any symbolic issue. The checks were designed after seeing these development cases; this is not independent validation. Labels were assistant-authored and reviewed, and matched cases share passages. Zero observed false support on these small sets does not establish zero risk. No held-out set was read or used.

Reproduce:

```powershell
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

The commands show progress and write outside `materials/`.
