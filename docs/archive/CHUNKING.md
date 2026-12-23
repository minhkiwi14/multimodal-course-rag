# Text chunking

Run `.\.venv-gpu\Scripts\python.exe chunk_materials.py` after extraction. The default
is a maximum of 1,200 characters per chunk with 150 characters of overlap. To
experiment with another configuration, for example, run
`.\.venv-gpu\Scripts\python.exe chunk_materials.py --size 800 --overlap 100`.
Running again replaces the chunk output and summary.

The command reads `processed/extracted/documents.jsonl` one source unit at a
time and writes `processed/chunks/chunks.jsonl` plus `summary.json`. It never
combines pages or slides, keeping each citation unambiguous. Within a unit it
prefers a nearby space or line break, with a hard character limit for long
unbroken text. Overlap repeats text between adjacent chunks to help preserve
context. These values are an initial baseline, not an optimal configuration;
characters are not model tokens. Short slides can lack adjacent-slide context.

Each chunk retains all source metadata from extraction, including page or slide
number where known, plus a deterministic ID, per-unit chunk index, and start
and end character offsets into the extracted text (end exclusive). Source text
is unchanged. Offsets and IDs can change if extraction, text, or chunk settings
change. Progress appears on the terminal about every 10 seconds, even during a
long operation. No database, embeddings, or retrieval are needed for this step.
