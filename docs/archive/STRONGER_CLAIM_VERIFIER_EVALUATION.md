# Larger local claim–evidence verifier comparison

The candidate replaces the six-layer `cross-encoder/nli-deberta-v3-small` NLI model in the experimental guarded verifier with the twelve-layer `cross-encoder/nli-deberta-v3-base`. Both were evaluated as AVX2-quantized ONNX models on the CPU. The larger architecture is a candidate for improved NLI, not a guarantee that every prediction is better. Its pinned revision and local file hashes are stored in `models/nli_deberta_v3_base/manifest.json`. It was downloaded into the project using `download_stronger_nli.py`; inference is local.

`evaluate_stronger_claim_verifier.py` evaluates each claim with both NLI models and runs one shared Qwen 2.5 7B citation review whenever either model predicts entailment. Each gate uses its own NLI decision but the same citation review, so the comparison is paired with respect to the citation step. As in the existing gate, contradiction produces `unsupported`, neutral produces `unclear`, and entailment requires a complete mechanically valid supported citation review to be accepted. Review errors fail closed and are recorded. Neither gate is connected to the main answering pipeline.

| Development set | Measure | Existing small-model gate | Larger-model gate |
|---|---|---:|---:|
| 12 additional claims | Unsupported claims accepted | 0/6 | 0/6 |
| 12 additional claims | Supported claims withheld | 6/6 | 6/6 |
| 12 additional claims | Supported claims explicitly rejected | 1/6 | 1/6 |
| 12 additional claims | Correct, counting unclear/error as incorrect | 5/12 | 6/12 |
| 24 version-3 claims | Unsupported claims accepted | 0/12 | 0/12 |
| 24 version-3 claims | Supported claims withheld | 8/12 | 6/12 |
| 24 version-3 claims | Supported claims explicitly rejected | 2/12 | 0/12 |
| 24 version-3 claims | Correct, counting unclear/error as incorrect | 10/24 | 13/24 |

The larger-model gate accepted the supported Big O and ODE claims in version 3 that the smaller-model gate withheld. Both gates withheld all six supported additional-set claims. On the additional set, the larger NLI correctly rejected the unsupported BLEU claim, while the shared citation reviewer still withheld the supported BLEU claim. On version 3, some remaining supported claims had NLI entailment but failed the shared citation review, so the citation stage is also a coverage bottleneck.

The larger NLI model alone is not safe to treat as a citation verifier: its raw predictions falsely supported four of 12 unsupported version-3 claims (the small NLI model falsely supported five). On the additional set the raw larger NLI falsely supported zero of six, versus one of six for the smaller model. Both gates happened to accept no unsupported claims in these runs, but zero in a small sample does not establish zero risk. The citation review's matching quotation and model agreement are not proof of entailment.

The comparison runs are `experiments/claim_pairs_stronger/20261209T071304_435804Z/results.json` (additional) and `experiments/claim_pairs_stronger/20261209T071351_468440Z/results.json` (version 3). Results record both NLI scores, the shared review, evidence, verdicts, model and dataset hashes, source paths, pages and per-case elapsed time. The recorded times include both models and the shared reviewer; they do not measure separate system latency.

These are development examples, with matched claims sharing pages, and the labels were authored and reviewed by the same assistant. The version-3 cases have previously informed verifier work. Neither the held-out set nor its labels were used. The two accepted improvements are promising on these examples, but the larger gate still withheld 12 of 18 supported claims across both sets; a larger independently reviewed evaluation is needed before using it in the answer pipeline.

Reproduce after installing the model into this workspace:

```powershell
python download_stronger_nli.py
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_additional_development_v1.json
python evaluate_stronger_claim_verifier.py --dataset evaluation\claim_pairs_development_v3.json
```

The scripts show progress and write generated artifacts outside `materials/`.
