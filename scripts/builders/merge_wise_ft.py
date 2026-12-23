"""WiSE-FT / Model Soup weight interpolation for embedding models (Wortsman et al., CVPR 2022).

Linearly interpolates weights between a pre-trained base model and a fine-tuned checkpoint:
    theta_soup = (1 - alpha) * theta_base + alpha * theta_ft

This preserves domain-specific retrieval gains while recovering general-domain semantics lost
to catastrophic forgetting during full-weight fine-tuning.

Usage:
    python scripts/builders/merge_wise_ft.py --alpha 0.30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from index_chunks import ROOT, write_json


def interpolate_state_dicts(
    base_state: dict[str, Any],
    ft_state: dict[str, Any],
    alpha: float,
) -> dict[str, Any]:
    """Return ``(1 - alpha) * base + alpha * ft`` for all floating-point tensors.

    Integer tensors / buffers (such as ``position_ids``) are copied unchanged from ``base_state``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if set(base_state.keys()) != set(ft_state.keys()):
        raise ValueError("Base and fine-tuned state_dicts have mismatched keys")

    merged: dict[str, Any] = {}
    for key, base_tensor in base_state.items():
        ft_tensor = ft_state[key]
        if hasattr(base_tensor, "is_floating_point") and base_tensor.is_floating_point():
            merged[key] = ((1.0 - alpha) * base_tensor.float() + alpha * ft_tensor.float()).to(base_tensor.dtype)
        else:
            merged[key] = base_tensor.clone() if hasattr(base_tensor, "clone") else base_tensor
    return merged


def merge_wise_ft(
    base_model_name: str,
    ft_model_dir: Path,
    *,
    alpha: float,
    output_dir: Path,
) -> Path:
    from sentence_transformers import SentenceTransformer

    base_model = SentenceTransformer(base_model_name, device="cpu")
    ft_model = SentenceTransformer(str(ft_model_dir), device="cpu")

    merged_state = interpolate_state_dicts(base_model.state_dict(), ft_model.state_dict(), alpha=alpha)
    base_model.load_state_dict(merged_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(str(output_dir))
    write_json(output_dir / "wise_ft_summary.json", {
        "base_model": base_model_name,
        "finetuned_model": str(ft_model_dir),
        "alpha": alpha,
        "formula": f"(1 - {alpha}) * base + {alpha} * ft",
        "output_dir": str(output_dir),
    })
    return output_dir


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--ft-model", type=Path, default=ROOT / "models" / "bge-small-en-v1.5-nus-ft")
    parser.add_argument("--alpha", type=float, default=0.30, help="Weight on fine-tuned model in [0, 1]")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir = args.output_dir or (ROOT / "models" / f"bge-small-en-v1.5-nus-wise{int(round(args.alpha * 100)):02d}")
    saved = merge_wise_ft(args.base_model, args.ft_model, alpha=args.alpha, output_dir=out_dir)
    print(f"Saved WiSE-FT model (alpha={args.alpha:.2f}) to: {saved}", flush=True)


if __name__ == "__main__":
    main()
