# NLI false-support investigation and experimental gate

The earlier NLI runs incorrectly predicted entailment for six unsupported claims across two development sets. The examples show several failure modes:

- Big O: an upper-bound definition was treated as supporting a lower-bound claim.
- Network and security: properties of TCP or the IPSec example were attributed to UDP or SSH.
- Calculus and friction: the limit direction or assignment of numerical coefficients was changed.
- BLEU: the model treated “overly long” as entailed when the passage said “overly short,” with an entailment score of approximately 0.982.

These scores are not calibrated probabilities of factual correctness. A simple high-confidence threshold cannot catch all of these examples, especially BLEU. The review is relative to each extracted cited passage; unsupported does not always mean the claim is universally false or contradicted.

`guarded_nli_verifier.py` adds an experimental second check: for an NLI entailment prediction, the existing local Qwen citation verifier must also return a complete, mechanically valid supported review before the claim is accepted. NLI-neutral cases are `unclear`, while NLI-contradiction cases are `unsupported`. Disagreement, a missing review, invalid source evidence, model errors or overlong NLI inputs do not produce an accepted claim. A matching quote and model judgments still do not prove entailment. The NLI and Qwen models are different, but neither is ground truth. This single-claim, single-source experiment is not connected to the main answering pipeline.

`evaluate_guarded_nli.py` computes both raw and guarded decisions from the *same* NLI predictions, records the two model outputs and evidence, and reports errors and abstentions separately. The raw NLI result has no citation-verification acceptance rate, so it is compared by semantic verdict rather than presented as a validated citation.

| Set and measure | Raw NLI | Guarded NLI |
|---|---:|---:|
| Additional set: unsupported marked supported | 1/6 | 0/6 |
| Additional set: supported marked supported | 4/6 | 0/6 |
| Additional set: correct, counting unclear/errors as incorrect | 9/12 | 5/12 |
| Additional set: unclear | 0/12 | 6/12 |
| Version 3: unsupported marked supported | 5/12 | 0/12 |
| Version 3: supported marked supported | 8/12 | 4/12 |
| Version 3: correct, counting unclear/errors as incorrect | 15/24 | 10/24 |
| Version 3: unclear | 0/24 | 12/24 |

Across both sets, all six observed NLI false-support predictions became `unclear`, not verified contradictions. The gate accepted only four of 18 supported claims. It also labels two supported cases as contradicted in version 3 and one in the additional set due to the initial NLI decision. This is too conservative to enable for normal answering; accuracy and coverage fell even though observed false support fell. Total recorded per-case time was approximately 5.7 seconds for the additional set and 13.5 seconds for version 3, excluding initialization; timings are machine-specific.

The same assistant authored and reviewed the labels against original pages; they are not independently adjudicated. The version-3 examples informed prior verifier development, and the additional set is also development data. The small, paired samples do not establish generalization or zero false-support risk. No held-out data was read or used.

Results include model digests, code and dataset hashes, source paths and page numbers:

- `experiments/claim_pairs_guarded/20261209T070336_585243Z/results.json` — additional development cases.
- `experiments/claim_pairs_guarded/20261209T070351_479111Z/results.json` — version-3 development cases.

Reproduce in the GPU environment:

```powershell
python evaluate_guarded_nli.py --dataset evaluation\claim_pairs_additional_development_v1.json
python evaluate_guarded_nli.py --dataset evaluation\claim_pairs_development_v3.json
```

The NLI model runs locally on the CPU and the Qwen check uses the local Ollama model; no passage is sent to a hosted service. The commands show progress and preserve the original `materials/` files.
