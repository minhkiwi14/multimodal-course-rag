# Guarded verifier retry experiment

The prior guarded verifier withheld 14 of 18 supported development claims. A frequent failure was that full-passage NLI predicted entailment but the Qwen citation reviewer rejected or could not verify the claim. Three supported cases were rejected earlier by an NLI contradiction prediction, and additional cases were neutral; the retry does not override those predictions.

`retry_guarded` in `guarded_nli_verifier.py` is an **experimental**, opt-in retry for cases where full-passage NLI predicts entailment but the first citation review withholds support. It asks a differently worded citation reviewer for a supporting line, requires a complete mechanically valid citation review, rejects short non-mathematical lines, and checks the selected quotation with NLI. Failure or disagreement leaves the original verdict unchanged. A valid quotation, model agreement, and the length check do not prove entailment. Model exceptions in the evaluator preserve the original decision and are recorded as retry errors. This experiment remains separate from the main answering pipeline.

The final runs compared the original gate and retry using the same first-pass predictions within each run:

| Measure | Additional set, original | Additional set, retry | Version 3, original | Version 3, retry |
|---|---:|---:|---:|---:|
| Supported accepted | 0/6 | 0/6 | 4/12 | 4/12 |
| Unsupported accepted | 0/6 | 0/6 | 0/12 | 0/12 |
| Supported explicitly rejected | 1/6 | 1/6 | 2/12 | 2/12 |
| Unclear across all cases | 6/12 | 6/12 | 12/24 | 12/24 |
| Correct, counting unclear/error as incorrect | 5/12 | 5/12 | 10/24 | 10/24 |

The retry did not improve supported-claim coverage. The second reviewer often selected an irrelevant or incomplete line. An initial retry without the short-quote check incorrectly accepted the UDP claim using the heading “congestion control”; this was caught in development and is why the short-quote check was added. A later exploratory probe of broader overlapping evidence windows found some supported claims but also predicted entailment for known unsupported Big O, UDP and friction claims; it was not adopted or scored as a final evaluation.

The two final results are `experiments/claim_pairs_guarded/20261209T070839_570129Z/results.json` and `experiments/claim_pairs_guarded/20261209T070903_772036Z/results.json`. Each includes the dataset and model hashes, raw NLI output, original review, alternate review, quote-level model output, verdicts and timing. The unsuccessful initial retry is retained at `experiments/claim_pairs_guarded/20261209T070736_161030Z/results.json`.

These labels were assistant-authored and reviewed and are not independent human gold. Both sets are development data, have correlated paired claims, and have been inspected during verifier design. This experiment cannot establish generalization, and zero false support here does not prove safety. No held-out set was used. The next step is a stronger claim–evidence verifier and independent label adjudication rather than weakening the gate based on these examples.

To reproduce:

```powershell
python evaluate_guarded_nli.py --dataset evaluation\claim_pairs_additional_development_v1.json --retry
python evaluate_guarded_nli.py --dataset evaluation\claim_pairs_development_v3.json --retry
```

Omit `--retry` to run the original gate. These scripts show progress and write outside `materials/`.
