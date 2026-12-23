# Development evaluation and top-k report

## Scope and method

The current k=10 interactive answering pipeline was evaluated on `evaluation/course_starter_v1.json`: 12 course-filtered development questions, using the indexed course materials, local qwen2.5:7b generator and qwen2.5:7b verifier. No held-out questions or labels were used for this work. The first run was interrupted after eight answers; the remaining four were resumed from the saved retrieved passages across two runtime restarts. Code, index-manifest and model fingerprints matched. The model server and runtime restarted, so this is not a controlled latency benchmark. The virtual environment's Python 3.12.16 base path was updated after the old Codex runtime disappeared; its original configuration was saved in the run folder.

The comparison run is `experiments/top_k/20261209T035312_997363Z/results.json`. It used the same 12 questions, index manifest, and 7B model digest, but included an experimental evidence-ordering change later removed; other relevant code also differs. Consequently, the comparison measures whole pipeline configurations and cannot attribute changes solely to the new Big O path.

## Top-k retrieval

An earlier retrieval-only run on the same 12-question set gave:

| k | Known-page hit | Hit rate | MRR |
|---|---:|---:|---:|
| 1 | 6/12 | 50.0% | 0.500 |
| 3 | 9/12 | 75.0% | 0.611 |
| 5 | 11/12 | 91.7% | 0.644 |
| 10 | 12/12 | 100.0% | 0.658 |

Source: `experiments/top_k/20261208T081252_011533Z/results.json`. The latest k=10 run also measured 12/12 and MRR 0.658. These are known-page hits, not exhaustive recall, precision or proof that every necessary passage was found. The labeled pages are incomplete and k-dependent search is executed independently. A separate earlier answer review at k=5 and k=10 is in `experiments/top_k/20261208T093808_228325Z/review_summary.md`; it is historical and uses different code. There is insufficient comparable current evidence to select a universal best k.

## Answer outcomes and timing

| Measure | Earlier k=10 run | Updated run |
|---|---:|---:|
| Known-page hit@10 | 12/12 | 12/12 |
| Generated answers | 2 | 0 |
| Withheld answers | 10 | 11 |
| Generation errors | 0 | 1 |
| Correct and fully supported delivered answers, provisional review | 2/12 | 0/12 delivered |
| Mean answer-stage elapsed time, all cases | 126.24 s | 119.15 s |
| Mean answer-stage elapsed time, 11 matched non-error cases | 126.15 s | 122.36 s |

In the updated run, 11 withheld responses receive 0 for delivered-answer completeness; the truncated security error is ungraded. No delivered answer was available for citation grading. This does not mean that every withheld draft was false. The updated answer-review CSV and score JSON are stored next to `resumed2_results.json`. Assistant review is provisional, not independent human grading. The lower mean is descriptive only: the earlier and updated pipelines differ; runtime restarts, model warm-up and a shorter error can affect timing.

## Findings

- The development Big O question asks “What does T(n) = O(f(n)) mean in the formal definition of Big O?”, not “What is Big O notation?”. The current `definition_evidence` recognizes a narrower question pattern, so this case did not enter the new source-derived constrained-definition path. Its first draft stated the positivity conditions and upper bound from retrieved source [1] page 21, but the verifier rejected it; the repaired draft omitted explicit positivity and the final answer was withheld. The earlier run delivered a correct, supported Big O answer in 61.74 s; the updated run withheld after 126.44 s. This is a provisional false rejection of the first formal claim based on the saved source text, not a judgment that every draft claim was independently verified.
- The first-order ODE case was generated and judged correct and supported in the earlier run (102.79 s), but withheld in the updated run (98.22 s). Its repair included the equation form in retrieved source [1] page 5, but the verifier rejected the full sentence; additional wording needs source-level review.
- Other examples show different failure modes: an off-topic cache draft, an unsupported physics angle, and a security output-length error. Withholding is sometimes appropriate and sometimes potentially over-conservative; these outputs do not establish a false-rejection rate.
- The prior standalone Big O interactive test did produce the mechanically checked source-derived sentence in 54 s, with a 0.17 ms formal-definition check. That result and the broader development case use different question wording and retrieval settings. The fast path is not a general semantic verifier and the constrained sentence is derived from the source; it should not be presented as independently LLM-verified.

## Observability and next evaluation

`answer_seconds` and `retrieval_seconds` in the results report per-case elapsed time. Only the final two resumed cases have a saved trace under `resumed2_traces/`; the earlier trace sessions were interrupted before their trace files could be written. Trace parent spans include child durations and must not be summed. For a robust top-k decision, run the same current code at candidate k values on a reviewed development set, assess retrieved evidence, answer correctness, citation support, withholding and errors separately, and repeat timing under comparable warm-up conditions. Select a configuration before evaluating an independently reviewed untouched test set.
