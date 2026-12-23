# Text extraction

Use the project's GPU environment for extraction:

```powershell
.\.venv-gpu\Scripts\python.exe extract_materials.py
```

See `INDEXING.md` for environment setup. Run the inventory first whenever the
source files change. Extraction itself runs on the CPU.

The command prints an initial message and a heartbeat about every 10 seconds,
showing the current file and, when available, page or slide. The same message
may repeat while a large page is being parsed. Errors are saved in the issue
report rather than printed individually during the run.

The extractor processes only inventory rows marked `include`. It writes
`processed/extracted/documents.jsonl`, `issues.jsonl`, and `summary.json`,
replacing the reports on each run. Each text record retains the original path,
year, semester, course, inferred labels and flags, and a unit type and number.
PDF pages and PowerPoint slides are numbered from 1; Word and text documents
have a null number because their rendered pagination cannot be reliably inferred.

PDF text comes from pypdf; PowerPoint and Word text comes from their Office Open
XML files. DOCX body paragraphs and tables are included, but headers, footers,
images, equations, notes and other embedded objects may be missing. PowerPoint
slide text is included, but speaker notes and embedded images are not. TXT and
Markdown must be UTF-8 (or UTF-16 with a byte-order mark). Legacy DOC and PPT,
encrypted documents, and other unreadable files are reported as errors. Empty
pages and slides are reported separately, because they may be blank or require
OCR. No OCR or visual extraction is performed. Review source pages before
relying on the extracted text, especially for formulas, diagrams and reading order.
