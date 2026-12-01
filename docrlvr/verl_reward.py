"""Custom reward-function entry point for verl.

verl's custom reward interface uses (data_source, solution_str, ground_truth,
extra_info=None). The ground_truth field is a JSON string emitted by this repo's
builder. The function returns a dict containing `score` plus diagnostic fields.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from docrlvr.rewards import score_gpr, score_vpl


def _decode_ground_truth(ground_truth: Any) -> dict[str, Any]:
    if isinstance(ground_truth, dict):
        return ground_truth
    if isinstance(ground_truth, str):
        value = json.loads(ground_truth)
        if isinstance(value, dict):
            return value
    raise ValueError("ground_truth must be a dict or a JSON object string")


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Optional[dict] = None,
) -> dict[str, float]:
    """verl custom reward function for DocRLVR GPR/VPL tasks."""
    gt = _decode_ground_truth(ground_truth)
    task = gt.get("task") or data_source.rsplit("/", 1)[-1].replace("docrlvr_", "")

    if task == "gpr":
        result = score_gpr(solution_str, gt["order"])
    elif task == "vpl":
        if not isinstance(gt.get("answerable"), bool):
            raise ValueError("VPL ground_truth.answerable must be a JSON boolean")
        result = score_vpl(
            solution_str,
            gold_answerable=gt["answerable"],
            gold_page_id=gt.get("page_id"),
            gold_box=gt.get("bbox"),
        )
    else:
        raise ValueError(f"Unknown DocRLVR task in data_source/ground_truth: {task}")

    metrics = {f"{task}_{key}": float(value) for key, value in result.components.items()}
    metrics["score"] = float(result.score)
    metrics["format_valid"] = float(result.format_valid)
    return metrics
