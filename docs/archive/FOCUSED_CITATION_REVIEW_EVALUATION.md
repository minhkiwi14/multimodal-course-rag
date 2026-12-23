# Focused citation review with larger NLI

The experimental `focused_citation_review.py` retries a claim only when the larger full-passage NLI model predicts entailment and the existing citation gate withholds it. It picks a contiguous source window by lexical overlap, verifies that the window is present in the cited source, and checks the window with the larger NLI model. A second local Qwen citation prompt must support the claim with a mechanically valid quote in that window. The final version also rejects very short non-mathematical selected lines, requires at least two shared content terms, and checks the selected line with NLI. All retry failures preserve the earlier gate decision. Matching terms, quotes, or model predictions do not prove semantic support. The lexical filter can reject valid paraphrases and multi-line evidence.

`evaluate_stronger_claim_verifier.py --focused-review` compares the unchanged larger-model gate and the experimental retry from the same first-pass predictions. Full NLI, citation review, selected window and focused judgments are recorded with provenance. The candidate is not connected to the main answering pipeline.

| Measure | Additional set: existing | Additional set: focused | Version 3: existing | Version 3: focused |
|---|---:|---:|---:|---:|
| Supported claims accepted | 0/6 | 0/6 | 6/12 | 6/12 |
| Unsupported claims accepted | 0/6 | 0/6 | 0/12 | 0/12 |
| Supported claims explicitly rejected | 1/6 | 1/6 | 0/12 | 0/12 |
| Unclear across all claims | 5/12 | 5/12 | 11/24 | 11/24 |
| Correct, counting unclear and errors as incorrect | 6/12 | 6/12 | 13/24 | 13/24 |

The final version therefore did not reduce withholding in these runs. An earlier version that checked the entire window but not the selected line appeared to recover six supported claims across both sets, but also accepted an unsupported Big O lower-bound claim. On inspection the Qwen reviewer often selected an unrelated line even for correctly labeled cases. A subsequent version checked the selected line with NLI and appeared to recover the supported BLEU claim, but the selected line concerned BLEU's history rather than the precision and corpus claim. The final lexical relevance veto rejected that line. Its NLI model had still classified the irrelevant line as entailing the claim, illustrating that the models can agree incorrectly.

Final results: `experiments/claim_pairs_stronger/20261209T072500_180728Z/results.json` (additional) and `experiments/claim_pairs_stronger/20261209T072546_398718Z/results.json` (version 3). The preliminary window-only results are `experiments/claim_pairs_stronger/20261209T071814_740182Z/results.json` and `experiments/claim_pairs_stronger/20261209T071902_477807Z/results.json`. The selected-line-NLI-only version appears at `experiments/claim_pairs_stronger/20261209T072237_199813Z/results.json`.

Labels were authored and reviewed by the same assistant, and source-paired claims are correlated. These development cases have been inspected during verifier design and do not measure unseen generalization. Zero observed false support does not prove safety. No held-out set was read or used. Keep the retry experimental until a better evidence selector and independently reviewed cases improve coverage without accepting unsupported claims.

Reproduce:

```powershell
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --focused-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --focused-review
```

Both commands display progress and write results outside `materials/`.
