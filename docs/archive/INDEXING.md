# Local embeddings and vector database

This step uses FastEmbed with the English-language `BAAI/bge-small-en-v1.5`
model (384 dimensions) and Qdrant's local on-disk mode. PostgreSQL, MongoDB,
an API key, and a running database server are not required. Model files are
downloaded on first use to `models/fastembed/`; embedding and storage then run
locally and do not send course text to an external API.

Use the same Windows-native `.venv-gpu` Python environment for inventory,
extraction, chunking and indexing. To recreate it, use Windows-native Python
3.12, then install the requirements and DirectML in this order:

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-gpu\Scripts\python.exe -m pip install --force-reinstall --no-deps onnxruntime-directml==1.24.4
```

The final command matters because the standard and DirectML ONNX packages
share the same Python module. `requirements-vector.txt` is retained as an alias
for the combined requirements. Start or resume indexing on this computer with:

```powershell
.\.venv-gpu\Scripts\python.exe index_chunks.py --device directml --gpu-id 1
```

DirectML adapter IDs are machine-specific; adapter 1 was verified to use the
RTX 3060 here. The GPU environment has `onnxruntime-directml==1.24.4` installed
after the standard requirements.
The script refuses GPU mode if the DirectML provider fails to initialize. CPU
and GPU runs use the same model and can resume the same index.

The progress heartbeat reports completed chunks, an approximate remaining
time based on the current rate, the current source path, and the count over
the model's token limit. The estimate can change greatly as document lengths
vary. Adjust `--threads` and `--batch-size` for your computer. The model's
first download and CPU processing can take time.

Each Qdrant point contains a 384-dimensional vector, the complete chunk text,
and all original chunk metadata. The original `chunk_id` is kept in the payload;
a deterministic UUID derived from it is used as Qdrant's point ID. The model
accepts at most 512 tokens. The payload's `embedding_token_count` and
`embedding_truncated` record the count and status. The indexer now refuses any
over-limit input instead of silently embedding only the beginning. Token counts
and character counts are different.

The refined baseline is built from the existing extracted chunks and the
refined inventory using:

```powershell
.\.venv-gpu\Scripts\python.exe prepare_index_chunks.py
.\.venv-gpu\Scripts\python.exe index_chunks.py --device directml --gpu-id 1 --input processed/chunks_refined/chunks.jsonl --index indexes/course_materials_refined
```

Preparation retains only files included by the refined inventory. It recursively
splits oversized text and checks each resulting piece with the actual model
tokenizer. Split pieces retain the source path, course and page or slide, carry
the parent chunk ID and segment index, and use exact character offsets into the
extracted source unit. Their text concatenates to the original chunk; no overlap
is added between the new pieces. The existing extraction is reused only after
checking original inventory sizes and file modification times. These checks
cannot detect an edit that preserves both size and timestamp; run extraction
and chunking again if source files may have changed. Newly included source files
also require a full extraction and chunking run.

The refined database lives under `indexes/course_materials_refined/qdrant/`;
the previous baseline remains under `indexes/course_materials/qdrant/`. The
indexer defaults to the refined input and output paths. The manifest
records the input and model hashes; a checkpoint is updated after each batch.
If the run stops, rerun the same command to resume. Replayed batches use the
same IDs, preventing duplicates. An input or model change is rejected rather
than mixed into the existing index; move the old index to an archive or change
the output directory in the script before building a new one. Qdrant local mode
allows only one process to open this database at a time. The index is marked
complete only after its point count matches the processed chunk count.
Qdrant warns that local mode is not recommended above 20,000 points, so expect
slower queries at this collection's size and consider a server-backed deployment
if performance becomes a problem.

For future retrieval, use the same model and its query embedding method, search
this collection with cosine similarity, and return the stored payload for
citations. Vector similarity alone does not guarantee a relevant or correct
answer; evaluate retrieval against course questions.
