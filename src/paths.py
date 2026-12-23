"""Single source of truth for repository root and project file resolution."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
EVAL_DIR = SCRIPTS_DIR / "eval"
BUILDERS_DIR = SCRIPTS_DIR / "builders"
TESTS_DIR = REPO_ROOT / "tests"
DOCS_DIR = REPO_ROOT / "docs"


def resolve_code_file(name: str) -> Path:
    """Locate a project code file across src/, scripts/eval/, scripts/builders/, scripts/, or REPO_ROOT."""
    path = Path(name)
    if path.is_absolute() and path.exists():
        return path
    for base in (REPO_ROOT, SRC_DIR, EVAL_DIR, BUILDERS_DIR, SCRIPTS_DIR):
        candidate = base / name
        if candidate.exists():
            return candidate
    return REPO_ROOT / name
