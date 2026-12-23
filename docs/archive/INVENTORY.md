# Materials inventory

Run `.\.venv-gpu\Scripts\python.exe inventory_materials.py` from the project directory. The script only
examines paths and file metadata; it does not read, extract, or execute source
contents. It writes `processed/inventory/files.csv` and `summary.json` and
replaces those two reports on each run. Source paths are relative to `materials/`.

The initial policy marks PDF, PowerPoint, Word, plain text, and Markdown files as
extraction candidates. Documents whose paths suggest exams or past papers are
deferred. All other file types and files in common dependency, cache, and build
directories are excluded. Labels such as lecture, tutorial, and solution are
inferred from names and are not verified against contents. A file may have
multiple labels, and a single file may contain both questions and solutions;
these labels alone must not be used to guarantee practice-mode exclusion.
Course and semester are inferred from their directory positions and checked
against naming patterns, not against authoritative course records.

All files found are recorded, including excluded files. Linked directories are
not traversed and are reported in the summary. File access and traversal errors
are reported; an inventory with errors may be incomplete. Inclusion is only a
candidate decision, not a claim that a parser exists or extraction has succeeded.

The refined rules also exclude directories named `data`, `dataset`, `datasets`,
`labels`, `annotations`, `outputs`, and `checkpoints`, common dependency
directories, and identified vendored GoogleTest and Segment Anything 2 trees.
The reason is recorded per file. A folder named `data` can contain legitimate
course material, so review the exclusion report before treating these rules as
final. The matching is based on path components, not the document's content.
To produce the revised inventory without overwriting the original run:

```powershell
.\.venv-gpu\Scripts\python.exe inventory_materials.py --output processed/inventory_refined
```

`prepare_index_chunks.py` uses the original inventory as the record of which
files were covered by the previous extraction. Preserve that inventory while
reusing those extracted files. If source files changed, rerun the inventory,
extraction, and chunking consistently rather than reusing stale outputs.
