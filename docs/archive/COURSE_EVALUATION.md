# Course-material RAG evaluation

`evaluation/course_starter_v1.json` contains 12 development questions from the
six available semester folders, with reference answers and one or more known
supporting PDF pages. I checked a primary source page for each case visually.
Year 3 is represented by two MA3220 questions because the other indexed Year 3
cryptography folder contains notes labeled as a different course. This is a
small, deliberately selected development set, not a random or held-out test set.
The questions were written after inspecting the source materials, so results may
be optimistic. They do not cover every course, unanswerable questions, or
multi-document reasoning.

With the local Ollama service running and `.venv-gpu` active:

```powershell
python evaluate_courses.py
python evaluate_courses.py --retrieve-only
python evaluate_courses.py --mode unfiltered --retrieve-only
```

The default is a course-filtered search with top 5 chunks, using the existing
embedding model and local `qwen2.5:3b` generator. The evaluation generates one
raw answer without the normal answer command's citation-number retry, using
temperature 0, a 4,096-token context, a 512-token output limit, and CPU
generation. This is an explicitly fixed evaluation configuration, not a claim
that it exactly replicates the normal interactive command. Evidence references
and reference answers are never sent to the language model; only the question
and the retrieved chunks are provided. Outputs are stored outside `materials/`
in a timestamped `experiments/course_starter/` folder.

`results.json` records the exact source chunks, ranks, similarity scores,
answers, timing, model digest, and reference data. Retrieval and answer
generation are separate stages. `known_evidence_hit_at_5` is the fraction of
questions for which at least one **pre-labeled** source page appears among the
five returned chunks. `known_evidence_mrr_at_5` averages the reciprocal rank of
the first pre-labeled page, with zero for a miss. Both are page-level, not
chunk-level relevance metrics. The list of relevant pages is incomplete, so a
miss is not necessarily a retrieval failure; other retrieved pages must be
reviewed. A page-level hit also does not prove that the particular chunk
contains enough readable evidence. These measures are not full recall@5,
precision@5, nor accuracy probabilities.

`answer_review.csv` is a manual grading sheet. A reviewer reads the generated
answer and retrieved passages, checks the original source pages, and records:

- Correctness 0: wrong or no useful answer; 1: partially correct or incomplete;
  2: correct and complete for the question. A separate note should describe any
  contradiction or important omission.
- Citation support: `fully`, `partially`, `unsupported`, or `uncited`, assessed
  against the actual retrieved passage numbers and source pages. Answer
  correctness and citation support are separate; a correct answer may lack
  supporting evidence, and a cited answer may be wrong.
- Notes identifying the specific evidence, error, or ambiguity. Blank scores
  remain ungraded; failed or output-limited answers are not silently counted as
  correct.

After review, run `python score_course_review.py <path-to-answer_review.csv>`.
It reports the number graded, score distribution, mean out of two, and fraction
scored 2 **among graded answers**, plus separately reviewed citation-support
counts. A human score from this small set is a
provisional observation, not a population accuracy estimate. The scorer does
not use a language-model judge. The reviewer can revise the CSV and rerun it;
keep a copy or version the review if comparisons matter.

Before tuning a retrieval method on these questions, reserve new questions as a
separate held-out set. To compare filtered and unfiltered retrieval, run both
retrieval-only modes against the same dataset and index, then compare per-case
ranks and manually inspect missed or alternative evidence. For generation
comparisons, preserve the same retrieved passages to separate changes in the
generator from changes in retrieval.

For a separate candidate held-out set with multi-evidence and unanswerable
questions, see `evaluation/heldout_v1/README.md`. Review and freeze its labels
before running it, and keep it out of pipeline tuning.

The original `heldout_v1` results were subsequently used to guide retrieval and
grounding changes, so that set is now development data. Reserve a new,
independently reviewed set for a future final assessment. The development runner
uses the same retrieval strategy and identifier guard as `ask_materials.py`;
its fixed CPU generation settings make comparison with the earlier development
baseline more consistent, though generation is still stochastic in practice.
The quotation guard was first tested by replaying it on a saved completed
development run with `replay_grounding.py`; this preserves the original model
output and does not rerun retrieval or generation. The resulting review should
leave truncated answers ungraded. The runner now applies the same guard during
new evaluations and records the raw answer and guard decision.

To evaluate the current interactive generation and citation-verification path,
run `python evaluate_pipeline.py`. It defaults to the local 7B generator and
reviewer, records output kinds and fingerprints, and prints the run directory.
The older `evaluate_courses.py` runs the earlier trial-generation path instead;
results from the two scripts use different generation behavior and should be
compared as whole configurations. See the review in
`experiments/course_starter/20261208T044846_944346Z/review_summary.md` for the
first current-pipeline run and its limitations.

Development comparison: `evaluation/course_broader_v1.json` has 32 exploratory queries; its 12 paraphrases reuse original case labels and eight additional cases are sourced from indexed passages. Labels are incomplete, and no independence from unseen held-out items is claimed. `evaluate_top_k.py --dataset evaluation/course_broader_v1.json --k 10` measures retrieval only unless `--answers` is supplied. The separate 24-query answer test is recorded in `experiments/top_k/20261209T042851_092432Z/resumed_results.json`; it resumed four cases after a runtime restart and should not be treated as a controlled timing benchmark.
