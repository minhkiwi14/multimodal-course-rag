# Big O: local model and citation review experiment

This is one exploratory evaluation case, stored in
`evaluation/big_o_case.json`. It is outside `materials/` and is not indexed.
Its reference points and human-review rubric are not sent to the generators or
verifier.

Run the experiment after starting the local Ollama service as described in
`ANSWERING.md` and downloading the stronger model once:

```powershell
.\models\ollama-runtime\ollama.exe pull qwen2.5:7b
python experiment_big_o.py
```

The script retrieves five CS2040C passages once and saves their full text,
source metadata, and scores. Both answer models receive exactly that snapshot,
the same question, prompt, temperature, 4,096-token context, and 512-token
output cap. An empty or truncated response is preserved and its `done_reason`
is recorded. Both models and the verifier run on the CPU (`num_gpu=0`) because
the first Vulkan trial produced an empty 7B answer and an unreliable verifier
report. This is an exploratory fallback, not proof of the cause. It then asks the
same 7B model to review each raw answer against those passages. The four views
are: 3B answer alone, 3B answer plus verification report, 7B answer alone, and
7B answer plus verification report. Verification does not rewrite the answer.
The 7B generator and verifier are the same model, so their judgments are not
independent; this is a design limitation.

Each timestamped run in `experiments/big_o/` contains `results.json` and a
`human_review.md` template. Results include raw answers, automatic citation
number warnings, verifier claims, timings, model digests, code hashes, the index
manifest hash, and the shared evidence. The verifier supplies an exact answer
span, cited source numbers, a verdict, and a supporting quote for supported
claims. The code checks whether those spans and quotes actually occur in the
relevant text. Numeric citations can be grouped (`[1, 3]`) or adjacent (`[1][3]`).
Evidence is classified as exact, matched after collapsing whitespace, a detected
combination of two source excerpts, or not found. Whitespace matching does not
change other characters. Combination detection only recognizes two sufficiently
long contiguous excerpts; an unrecognized mismatch is not proof of a combined
quote. Mechanically invalid verifier results are flagged; they are not
automatically corrected. A matching quote does not prove that a claim is
supported, and the verifier can miss claims or make false judgments. When a
claim cites multiple sources, its single evidence quote does not verify every
individual citation; inspect each one separately.

Complete the human review by comparing every claim and citation with the saved
passages and the original course pages. Record omissions, citation swaps,
unsupported claims, and verifier false positives and false negatives. If the
model describes an example as coming from a source, check its numbers exactly.
Do not interpret verifier verdicts or similarity scores as ground truth.

The recorded elapsed times include model loading and local execution. Because
the 3B model runs first and the 7B model is reused for verification, the times
are not a controlled latency benchmark. Repeat runs and vary model order or
control warm-up before drawing a speed conclusion. A single question cannot
establish which system works best across the full course collection.
