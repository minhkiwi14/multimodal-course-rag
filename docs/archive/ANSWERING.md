# Ask questions about the course materials

The question-answering command uses the local Qdrant index, the same embedding
model as indexing, and a local Ollama language model. Retrieved course text is
sent only to the Ollama service at `127.0.0.1:11434`. The default model is
`qwen2.5:3b`; it is a small baseline and can make mistakes.

Start the local service in PowerShell from this folder:

```powershell
$env:OLLAMA_MODELS = (Join-Path (Get-Location) 'models\ollama-models')
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:GGML_VK_VISIBLE_DEVICES = '1'
Start-Process -FilePath '.\models\ollama-runtime\ollama.exe' -ArgumentList 'serve' -WindowStyle Hidden
```

If the model is not already installed, download it once:

```powershell
.\models\ollama-runtime\ollama.exe pull qwen2.5:3b
.\models\ollama-runtime\ollama.exe pull qwen2.5:7b
```

On this computer the environment settings above select the RTX 3060 through
Vulkan. Its installed NVIDIA driver is too old for this Ollama release's CUDA
backend. Adapter numbers can differ on other machines. If the service is
already running, stop it before changing its environment and restarting it.

After activating `.venv-gpu`, ask a question, optionally restricting it to one
course:

```powershell
python ask_materials.py "What is Big O notation?" --course CS2040C
python ask_materials.py "What is Big O notation?" --course CS2040C --model qwen2.5:7b
python ask_materials.py "What is Big O notation?" --course CS2040C --retrieve-only
```

`--retrieve-only` shows the full passages and similarity scores without calling
the generator. `--top-k` controls the number of retrieved passages (1–10), and
`--model` selects a different model already available in Ollama. Run
`python ask_materials.py --help` for options. The command shows progress during
model loading, search, and generation. The local Qdrant database can be opened
by only one process at a time, so wait for indexing to finish before asking.
For the Big O case, the 7B generator produced a cited formal definition in a
local test; the 3B generator may still need the excerpt fallback. Results can
vary, and using the same model to generate and review is not independent review.

Each numbered source includes its relative path and page or slide when available.
The model receives the numbered passage text without filenames or paths; the
terminal still displays full source locations for checking. A citation retry is
given the original question and first answer, and a retry without valid citation
labels does not replace the first answer. Citation-label checks remain mechanical.
The script requests citations in the answer and recognizes individual, adjacent,
and comma-grouped numeric labels. It warns if citation numbers are
absent or unknown. It retries the answer once when this happens. That check
does not prove that a citation supports a claim:
read the cited source and evaluate correctness. A similarity search always
returns nearest passages when the filter matches; a high score is not proof of
relevance, and a low score does not establish that an answer exists. No fixed
relevance threshold is configured.

By default the command reviews the draft with local `qwen2.5:7b`. It reviews each
sentence against each passage it cites. For a supported verdict the reviewer
selects a numbered passage line, and the script extracts that line from the
original passage and checks citation numbers and review coverage. When the
selected line is short, the checker may include contiguous nearby text from the
same informative passage; title-only and reading-list passages remain unsuitable.
A separate model check assesses whether
the answer addresses the question. These model judgments can still be wrong.
Selecting a line does not prove that the line entails the claim. It asks the generator to repair a draft once if the
review flags problems, then checks the revision. If verification fails or
remains incomplete, the command withholds the draft and displays a warning and
the retrieved sources. The reviewer is itself a language model and can miss
errors or reject correct evidence: an accepted answer is not proof of support.
This additional model call may take time; the progress heartbeat continues.
Use `--verifier-model` to choose an installed local model or `--no-verify` to
skip this review. Skipping it can produce unsupported citations. Verification
uses Ollama's configured device; the models must both be installed locally.
Claims that the retrieved evidence is insufficient are treated conservatively:
one cited passage cannot establish absence from all the other passages.

For a simple “what is ...?” or “define ...” question, when a retrieved heading
explicitly names that topic as a definition, the command prioritizes that
passage for generation and verification. The model is asked to restate the
definition and its conditions without adding examples or applications; the
program attaches the selected source number to each generated sentence. Each
sentence still goes through model-based support review. If the model answer cannot be
verified, it can display the definition as a clearly labeled verbatim excerpt
with its source number. The program checks that the excerpt occurs in the
retrieved text; it does not prove that the excerpt is relevant or that the
source extraction accurately preserves formulas. Inspect the original page.
Questions without a matching heading follow the normal multi-passage path.
For mathematical definitions, simple checks also look for omitted function and
constant symbols, a bound, and the positivity condition when present in the
note, and flag some application terms absent from the note. These checks are
heuristics: they can reject a correct paraphrase and do not prove correctness.

Retrieval now searches the complete question and, for clearly separate
interrogative clauses, also searches individual clauses. Near-duplicate text is
filtered to leave room for different evidence; title-only, outline, and reading
list chunks are pushed later when more informative text is available. When one
passage has a clearly stronger lexical match to a single-part question, the
generator is focused on it; ambiguous or multi-part questions retain the full
set. This heuristic can select a passage that lacks the answer, and can miss
evidence needed from multiple passages. Similarity scores from different
queries are not directly comparable, and diversity can remove a useful source.
When one source is focused, it is numbered locally for the model and its
citations are mapped back to the original displayed source number.
For an explicit hyphenated case identifier or hostname missing from all
retrieved passages, the command declines to give a case-specific value and asks
for the record. That is a limited safeguard: a missing identifier might be in
an unretrieved passage, and many unsupported claims do not contain identifiers.
The prompt also asks the model to identify missing inputs, but neither prompting
nor citation-number validation proves that the answer is supported.

An additional quotation check looks for explicit attributions such as “the
passage states” followed by a long quotation. If the quotation does not occur
in a cited retrieved passage after whitespace normalization, the script withholds
the answer and explains why. It may reject a faithful quotation when extraction
differs from the original, and it does not detect all ways of attributing a
quotation. It cannot verify unquoted claims, paraphrases,
equations, or reasoning. Continue to review the cited source pages.

For questions asking for conditions, a conservative check can flag omitted
terms in explicitly conjoined indexed equality conditions. It is not a general
proof that every condition was covered. For a narrow TRUE-and-equal indexed
condition pattern, if a draft explicitly states both conditions and has passed
the source-support checks, the program can retain it despite a negative
relevance-review verdict; it prints a warning about that disagreement. The
development runner records the drafts and verification decisions in its local
results file for inspection.

Verifier changes after the top-k review: numbered list markers stay attached to their factual sentences. If the verifier reports a claim supported but selects no evidence line, it can select a bounded contiguous window in the same cited passage using lexical overlap; this is a locator, not proof of entailment, and the answer carries a warning. Explicit degree values absent from a cited passage are flagged conservatively, including potentially valid calculated values; source-number presence alone does not prove support. Narrow source-backed checks for the complete eigenvalue and formal Big O definition can override an LLM relevance rejection only after citation checks succeed; such answers carry a warning. These checks do not establish general answer correctness and cannot replace human review.

For k=10, generation now limits straightforward single-question context to the first five retrieved candidates before the optional focus step. Explicit comparison markers and independently phrased subquestions retain the broader set. This is a heuristic and may omit evidence ranked 6–10; source identifiers that would otherwise be lost keep the broader set. Search results, metadata and original citation numbers remain available; the source-selection trace records the candidates. The local generator retries an empty or output-limited response once, with a higher token limit for output-limited and repeat-token responses. An incomplete retry is still an error, and all returned drafts undergo the existing verification unless verification is explicitly disabled.

The local generator retries an Ollama HTTP 500 only when the response explicitly reports the token repeat limit. The single retry drops the previous draft, retains the question and source passages, and still goes through verification. Other HTTP failures are not retried under this rule. Big O coverage additionally recognizes a narrow equivalent notation with positive constants written in prose and LaTeX multiplication; it remains a heuristic and emits a warning on relevance override.

The first-order linear ODE relevance exception checks for a matching explicit equation in the answer and its cited passage after citation verification. It warns on reviewer disagreement and does not establish general correctness. Repeat-token retries use a 1024-token output allowance; a retry that is still incomplete is withheld.

The derivative coverage override requires a matching cited difference quotient and an explicit existence condition. If the answer adds a tangent-line claim, its own cited passage must explicitly contain both slope and tangent; this is a conservative text check, not a proof of support. A repeat-token retry now discards the prior draft and long repair feedback, using a fresh concise instruction and at most 1024 output tokens. Subsequent citation and relevance checks still apply.

For derivative questions, the tangent-slope citation check now runs independently of the model relevance verdict. It requires the cited passage to contain both terms, a conservative heuristic which can still reject valid explanations and cannot prove entailment.

For simple questions the context selector retains the first three retrieved candidates and fills the remaining two slots using previously uncovered lexical query terms when available, preserving source order and citation numbers. This is a heuristic, not a relevance label; it can exclude needed passages and the later focus step can narrow the context further. Explicit comparisons and recognized independent subquestions retain broad context. Lettered list markers a–d remain attached to their sentences in claim splitting; a valid split does not prove a claim is supported.
