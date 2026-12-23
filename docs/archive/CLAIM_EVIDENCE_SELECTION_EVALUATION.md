# Claim-centered evidence selection experiment

`claim_evidence_selection.py` proposes one compact, contiguous span from a cited source using content-term overlap, then includes up to two following nonempty lines for context. The span keeps exact character offsets in the extracted source chunk and, where available, the extracted unit; it also records line numbers and matched terms. The original relative source path and page remain in the evaluation record. The span selector uses no gold labels. Lexical overlap proposes candidates; it does not establish that a claim is supported.

The opt-in `--span-review` experiment retries only claims that the larger full-passage NLI model marked as entailment but the existing larger-model gate withheld. The exact selected span is checked again by the larger NLI model and by the local Qwen citation reviewer. Both must report support before the candidate accepts it. This experiment cites the complete selected span rather than asking the reviewer to select a second line. Model agreement and exact offsets do not prove support. Errors leave the original gate decision intact. The candidate is not used in the main answering pipeline.

The final paired evaluations compare both gates using the same full-passage NLI and initial citation review:

| Measure | Additional set: existing | Additional set: span retry | Version 3: existing | Version 3: span retry |
|---|---:|---:|---:|---:|
| Supported claims accepted | 0/6 | 1/6 | 6/12 | 10/12 |
| Unsupported claims accepted | 0/6 | 0/6 | 0/12 | 2/12 |
| Supported claims explicitly rejected | 1/6 | 1/6 | 0/12 | 0/12 |
| Unclear across all claims | 5/12 | 4/12 | 11/24 | 5/24 |
| Correct, counting unclear and errors as incorrect | 6/12 | 7/12 | 13/24 | 17/24 |

The new accepted supported spans covered the write-around cache example, MAC/encryption properties, 2D convolution, corpus BLEU, and the nonzero eigenvector definition. However, the retry incorrectly accepted an unsupported Big O lower-bound claim from a span that actually contained an upper bound, and an unsupported derivative-limit claim from a span showing the limit approaches zero, not infinity. These are semantic failures even though the spans are traceable and relevant. The candidate must not be enabled for normal answering on this evidence.

An initial version with no following-line context accepted three unsupported version-3 claims; one span stopped before the source's ODE counterexample. The two-line context extension removed that observed false acceptance but did not fix the Big O and derivative failures. This design was adjusted while looking at development errors, so these results are exploratory and not an independent estimate. Source-paired claims are correlated, labels were authored and reviewed by the same assistant, and zero false support on the additional set does not establish safety. No held-out set was read or used.

Final results: `experiments/claim_pairs_stronger/20261209T073312_508489Z/results.json` (additional) and `experiments/claim_pairs_stronger/20261209T073338_161827Z/results.json` (version 3). The earlier no-context runs are `experiments/claim_pairs_stronger/20261209T072927_998396Z/results.json` and `experiments/claim_pairs_stronger/20261209T072958_255376Z/results.json`. Per-case records include selected spans, offset ranges, raw model decisions, model hashes, source paths and pages.

Reproduce:

```powershell
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json --span-review
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json --span-review
```

Both commands show progress and write generated artifacts outside `materials/`.
