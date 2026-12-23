"""Compare two local answer models and inspect both with a citation verifier."""

import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from ask_materials import INDEX, OLLAMA_URL, SYSTEM, citation_warnings, prompt_passages, retrieve, source_label
from citation_verifier import verify
from index_chunks import ROOT, sha256_file, write_json
from progress import Progress
from paths import resolve_code_file

CASE = ROOT / "evaluation" / "big_o_case.json"
RUNS = ROOT / "experiments" / "big_o"
MODELS = ("qwen2.5:3b", "qwen2.5:7b")
VERIFIER = "qwen2.5:7b"


def installed_models():
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=15) as response:
        return {model["name"]: model.get("digest") for model in json.load(response)["models"]}


def generate_trial(question, sources, model):
    passages = prompt_passages(sources)
    body = {"model": model, "stream": False, "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 512, "num_gpu": 0},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Question: {question}\n\nCourse passages:\n{passages}"}]}
    request = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    return {"answer": result.get("message", {}).get("content", "").strip(),
            "done_reason": result.get("done_reason"), "output_tokens": result.get("eval_count"),
            "prompt_tokens": result.get("prompt_eval_count")}


def write_review_template(path):
    path.write_text("""# Human review: Big O comparison

Use results.json and check each cited original page. Do not treat the verifier's
judgments as ground truth. Record scores separately for each answer.

| Review item | qwen2.5:3b | qwen2.5:7b |
|---|---|---|
| Correctness (0–2) |  |  |
| Required formal definition present (yes/no) |  |  |
| Distinguishes Big O from worst case (yes/no/not discussed) |  |  |
| All cited claims supported by cited passage (yes/no) |  |  |
| Uncited or unsupported factual claims (count) |  |  |
| Numerical examples faithfully cited (yes/no/not present) |  |  |
| Verifier correctly flagged an unsupported claim (count) |  |  |
| Verifier incorrectly flagged a supported claim (count) |  |  |
| Verifier missed an unsupported claim (count) |  |  |
| Notes and page references |  |  |

Correctness: 0 = major error, 1 = partly correct or incomplete, 2 = correct.
For claim-level counts, identify the claim and citation in notes; also record
claims omitted by the verifier or verifier results marked mechanically invalid.
Generation and verification durations are saved in results.json. This one case
is exploratory; do not generalize the outcome to all courses.
""", encoding="utf-8")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    case = json.loads(CASE.read_text(encoding="utf-8"))
    with Progress("experiment") as progress:
        progress.update("Checking local models and index")
        installed = installed_models()
        missing = sorted(set(MODELS + (VERIFIER,)) - set(installed))
        if missing:
            raise RuntimeError(
                "Local models not installed: " + ", ".join(missing))
        started_at = datetime.now(timezone.utc)
        run_dir = RUNS / started_at.strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir.mkdir(parents=True, exist_ok=False)
        result = {"case": case, "started_at_utc": started_at.isoformat(),
                  "model_digests": {name: installed[name] for name in set(MODELS + (VERIFIER,))},
                  "verifier_model": VERIFIER, "generation_settings": {"temperature": 0, "num_ctx": 4096, "num_predict": 512, "num_gpu": 0},
                  "index_manifest_sha256": sha256_file(INDEX / "manifest.json"),
                  "generation_code_sha256": sha256_file(resolve_code_file("ask_materials.py")),
                  "verifier_code_sha256": sha256_file(resolve_code_file("citation_verifier.py")),
                  "citation_parser_sha256": sha256_file(resolve_code_file("citation_utils.py")),
                  "status": "running", "runs": []}
        result_path = run_dir / "results.json"
        write_review_template(run_dir / "human_review.md")
        write_json(result_path, result)
        try:
            t = time.perf_counter()
            sources = retrieve(
                case["question"], case["course"], case["top_k"], INDEX, progress)
            if not sources:
                raise RuntimeError(
                    "No passages were retrieved for the evaluation case")
            result["retrieval_seconds"] = round(time.perf_counter() - t, 3)
            result["sources"] = sources
            write_json(result_path, result)
            for model in MODELS:
                progress.update(f"Generating raw answer with {model}")
                t = time.perf_counter()
                trial = generate_trial(case["question"], sources, model)
                answer = trial["answer"]
                entry = {"model": model, **trial, "generation_seconds": round(time.perf_counter() - t, 3),
                         "citation_number_warnings": citation_warnings(answer, sources), "verification": None}
                result["runs"].append(entry)
                write_json(result_path, result)
            for entry in result["runs"]:
                progress.update(
                    f"Reviewing {entry['model']} citations with {VERIFIER}")
                t = time.perf_counter()
                if not entry["answer"]:
                    entry["verification"] = {"claims": [], "warnings": [
                        "The generator returned an empty answer."], "raw": None}
                else:
                    try:
                        entry["verification"] = verify(
                            entry["answer"], sources, VERIFIER)
                    except (ValueError, KeyError, RuntimeError) as error:
                        entry["verification"] = {"claims": [], "warnings": [
                            f"Verifier failed: {type(error).__name__}: {error}"], "raw": None}
                entry["verification_seconds"] = round(
                    time.perf_counter() - t, 3)
                write_json(result_path, result)
            has_warnings = any(not entry["answer"] or entry["done_reason"] == "length"
                               or entry["verification"]["warnings"]
                               or any(claim["validation_errors"] for claim in entry["verification"]["claims"])
                               for entry in result["runs"])
            result["status"] = "complete_with_warnings" if has_warnings else "complete"
        except (Exception, KeyboardInterrupt) as error:
            result["status"] = "failed"
            result["error"] = f"{type(error).__name__}: {error}"
            write_json(result_path, result)
            raise
        write_json(result_path, result)
        print(f"Experiment results: {result_path}")
        print(
            f"Retrieved {len(sources)} shared passages in {result['retrieval_seconds']:.1f}s")
        for entry in result["runs"]:
            claims = entry["verification"]["claims"]
            errors = sum(bool(claim["validation_errors"]) for claim in claims)
            print(f"{entry['model']}: generation {entry['generation_seconds']:.1f}s; "
                  f"verification {entry['verification_seconds']:.1f}s; {len(claims)} claims, "
                  f"{errors} with mechanically invalid verifier evidence")
            for warning in entry["verification"]["warnings"]:
                print(f"  Warning: {warning}")
        print("Verifier judgments are not ground truth; manually review claims and source pages.")


if __name__ == "__main__":
    main()
