# Claim-level original-page review and local NLI evaluation

The assistant visually inspected the original PDF pages behind the 24 version-2 claims and retained their labels in `evaluation/claim_pairs_development_v3.json`. The original logic claim remains scoped to the slide's negation exercise. A further 12 claims were authored from six different development pages and visually reviewed. See `evaluation/claim_pairs_original_page_review.md` and `evaluation/claim_pairs_additional_development_v1.json` for each claim, review rationale, original relative path, one-based PDF page, original-file hash and extracted-text hash. These reviews were performed by the same assistant that authored the labels; they are not independent human adjudication. Existing datasets were not overwritten and no held-out data was used.

The experimental model is [cross-encoder/nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small), pinned to revision `80dd65bdcda723aee9ed855dc1c3082d8b3e6842` and quantized to ONNX. `download_nli_model.py` downloads its configuration, tokenizer and AVX2 quantized weights to `models/nli_deberta_v3_small/`, with SHA-256 hashes in a manifest. The quantized model is evaluated on CPU using ONNX Runtime. No course text is sent to the model host during inference.

`evaluate_claim_nli.py` supplies the extracted passage as premise and the claim, with its citation marker removed, as hypothesis. It maps the most likely NLI class, entailment, to `supported`; contradiction or neutral maps to `unsupported` for the binary labels. It stores all three scores, the chosen NLI class, source metadata and timings. Inputs longer than the model limit are reported as errors rather than silently truncated. This is a semantic classification experiment: the NLI model does not select or validate citation quotations and is not installed in the answering pipeline.

| Development cases | Measure | Qwen 2.5 7B individual | NLI |
|---|---|---:|---:|
| 12 additional claims | Correct, counting unclear as incorrect | 4/12 | 9/12 |
| 12 additional claims | Unsupported claims marked supported | 0/6 | 1/6 |
| 12 additional claims | Supported claims marked unsupported | 4/6 | 2/6 |
| 12 additional claims | Unclear | 4/12 | 0/12 |
| 24 reviewed version-3 claims | Correct, counting unclear as incorrect | 10/24 | 15/24 |
| 24 reviewed version-3 claims | Unsupported claims marked supported | 1/12 | 5/12 |
| 24 reviewed version-3 claims | Supported claims marked unsupported | 5/12 | 4/12 |
| 24 reviewed version-3 claims | Unclear | 8/24 | 0/24 |

The NLI model incorrectly marked the claim that BLEU's brevity penalty penalizes overly long translations as entailed, although the source says overly short translations. It also missed several unsupported claims in the 24-case set. These false-support errors make it unsuitable as a sole citation verifier. Probabilities are model scores, not proof or calibrated confidence. The model was not tuned on these additional pairs, but their labels and passages were authored and selected during development. The 24 earlier claims were used for verifier development and are not a fresh test. The small, paired samples are not independent; do not generalize these rates to all courses.

The runs and provenance are:

- Additional claims, Qwen: `experiments/claim_pairs/20261209T065911_521818Z/results.json`
- Additional claims, NLI: `experiments/claim_pairs_nli/20261209T065853_357549Z/results.json`
- Version 3, Qwen: `experiments/claim_pairs/20261209T070022_194229Z/results.json`
- Version 3, NLI: `experiments/claim_pairs_nli/20261209T070012_058826Z/results.json`

To repeat the additional-set comparison from the GPU environment:

```powershell
python evaluate_claim_nli.py --dataset evaluation\claim_pairs_additional_development_v1.json
python evaluate_claim_pairs.py --dataset evaluation\claim_pairs_additional_development_v1.json --strategy individual --model qwen2.5:7b
```

Both commands show progress and write results outside `materials/`. Review original pages and independently adjudicate the labels before treating results as gold. A further independently prepared development set and model with stronger mathematical and citation awareness would be needed before considering a pipeline change.
