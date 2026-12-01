"""Deterministic answer parsers and verifiable reward functions."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .config import RewardConfig


@dataclass(frozen=True)
class ParsedAnswer:
    think: str
    answer: str


@dataclass(frozen=True)
class RewardResult:
    score: float
    components: dict[str, float]
    format_valid: bool
    parsed_answer: Optional[Any] = None


def extract_think_answer(response: str) -> Optional[ParsedAnswer]:
    """Require exactly one complete think block followed by one answer block.

    The entire decoded completion must follow the paper's requested structure;
    arbitrary text before, between, or after the two blocks is rejected.
    """
    if not isinstance(response, str):
        return None
    if (
        response.count("<think>") != 1
        or response.count("</think>") != 1
        or response.count("<answer>") != 1
        or response.count("</answer>") != 1
    ):
        return None
    match = re.fullmatch(
        r"\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*",
        response,
        flags=re.DOTALL,
    )
    if match is None:
        return None
    return ParsedAnswer(think=match.group(1).strip(), answer=match.group(2).strip())


def parse_gpr_list(answer_text: str, num_pages: int) -> Optional[list[int]]:
    """Parse a complete permutation of visible IDs 1..N.

    The supplement requires a valid list. We operationalize a valid list as
    exactly N unique integer IDs in [1, N], matching the permutation target.
    """
    if num_pages < 2:
        return None
    try:
        value = ast.literal_eval(answer_text)
    except (SyntaxError, ValueError, TypeError):
        return None
    if not isinstance(value, list) or len(value) != num_pages:
        return None
    if any(isinstance(x, bool) or not isinstance(x, int) for x in value):
        return None
    if sorted(value) != list(range(1, num_pages + 1)):
        return None
    return value


def kendall_reward(predicted: Sequence[int], gold: Sequence[int]) -> float:
    """Kendall tau mapped linearly from [-1,1] to [0,1]."""
    if len(predicted) != len(gold) or len(gold) < 2:
        raise ValueError("Kendall reward requires equal-length sequences with N >= 2")
    gold_position = {item: idx for idx, item in enumerate(gold)}
    if len(gold_position) != len(gold) or set(predicted) != set(gold):
        raise ValueError("Kendall reward requires two permutations of the same items")
    concordant = 0
    discordant = 0
    for i in range(len(predicted)):
        for j in range(i + 1, len(predicted)):
            if gold_position[predicted[i]] < gold_position[predicted[j]]:
                concordant += 1
            else:
                discordant += 1
    n = len(gold)
    tau = 2.0 * (concordant - discordant) / (n * (n - 1))
    return 0.5 * (tau + 1.0)


def adjacency_reward(predicted: Sequence[int], gold: Sequence[int]) -> float:
    """Fraction of predicted adjacent transitions that are gold transitions."""
    if len(predicted) != len(gold) or len(gold) < 2:
        raise ValueError("Adjacency reward requires equal-length sequences with N >= 2")
    gold_edges = set(zip(gold[:-1], gold[1:]))
    correct = sum(1 for edge in zip(predicted[:-1], predicted[1:]) if edge in gold_edges)
    return correct / float(len(gold) - 1)


def score_gpr(
    response: str,
    gold_order: Sequence[int],
    config: Optional[RewardConfig] = None,
) -> RewardResult:
    config = config or RewardConfig()
    n = len(gold_order)
    if n < 2 or sorted(gold_order) != list(range(1, n + 1)):
        raise ValueError("GPR ground truth must be a permutation of visible IDs 1..N, N >= 2")

    parsed = extract_think_answer(response)
    if parsed is None:
        return RewardResult(0.0, {"format": 0.0}, False)
    prediction = parse_gpr_list(parsed.answer, n)
    if prediction is None:
        return RewardResult(0.0, {"format": 0.0}, False)

    exact = float(prediction == list(gold_order))
    tau = kendall_reward(prediction, gold_order)
    adjacency = adjacency_reward(prediction, gold_order)
    score = (
        config.gpr_lambda_fmt
        + config.gpr_lambda_em * exact
        + config.gpr_lambda_kendall * tau
        + config.gpr_lambda_adjacency * adjacency
    )
    components = {"format": 1.0, "exact_match": exact, "kendall": tau, "adjacency": adjacency}
    return RewardResult(float(score), components, True, prediction)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant is not allowed: {value}")


def parse_vpl_object(answer_text: str) -> Optional[dict[str, Any]]:
    """Parse the required VPL JSON fields and validate their basic schema."""
    try:
        value = json.loads(
            answer_text,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    required = {"answerable", "page_id", "bbox"}
    if not required.issubset(value):
        return None
    if not isinstance(value["answerable"], bool):
        return None
    if value["page_id"] is not None and not isinstance(value["page_id"], str):
        return None
    bbox = value["bbox"]
    if bbox is not None:
        if not isinstance(bbox, list) or len(bbox) != 4:
            return None
        if any(isinstance(x, bool) or not isinstance(x, int) for x in bbox):
            return None
        if any(x < 0 or x > 1000 for x in bbox):
            return None
    return value


def generalized_iou_xyxy(box_a: Sequence[int | float], box_b: Sequence[int | float]) -> float:
    """Generalized IoU for xyxy boxes; returns -1 for degenerate boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        raise ValueError("Boxes must have four xyxy coordinates")
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    if not all(math.isfinite(v) for v in (ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)):
        raise ValueError("Box coordinates must be finite")
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return -1.0

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return -1.0
    iou = intersection / union

    enclosing_x1, enclosing_y1 = min(ax1, bx1), min(ay1, by1)
    enclosing_x2, enclosing_y2 = max(ax2, bx2), max(ay2, by2)
    enclosing_area = (enclosing_x2 - enclosing_x1) * (enclosing_y2 - enclosing_y1)
    if enclosing_area <= 0.0:
        return -1.0
    return float(iou - (enclosing_area - union) / enclosing_area)


def mapped_giou_reward(predicted_box: Sequence[int], gold_box: Sequence[int]) -> float:
    """Map GIoU from [-1,1] to [0,1], as in Appendix A.4."""
    giou = generalized_iou_xyxy(predicted_box, gold_box)
    return max(0.0, min(1.0, (giou + 1.0) / 2.0))


def score_vpl(
    response: str,
    gold_answerable: bool,
    gold_page_id: Optional[str],
    gold_box: Optional[Sequence[int]],
    config: Optional[RewardConfig] = None,
) -> RewardResult:
    config = config or RewardConfig()
    parsed = extract_think_answer(response)
    if parsed is None:
        return RewardResult(0.0, {"format": 0.0}, False)
    prediction = parse_vpl_object(parsed.answer)
    if prediction is None:
        return RewardResult(0.0, {"format": 0.0}, False)

    if not gold_answerable:
        if gold_page_id is not None or gold_box is not None:
            raise ValueError("Negative VPL ground truth must have null page_id and bbox")
        refusal = float(
            prediction["answerable"] is False
            and prediction["page_id"] is None
            and prediction["bbox"] is None
        )
        score = config.vpl_lambda_fmt + config.vpl_lambda_refusal * refusal
        return RewardResult(float(score), {"format": 1.0, "refusal": refusal}, True, prediction)

    if not isinstance(gold_page_id, str) or not gold_page_id or gold_box is None:
        raise ValueError("Positive VPL ground truth requires a non-empty page_id and bbox")
    if len(gold_box) != 4 or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 1000 for v in gold_box):
        raise ValueError("Positive VPL bbox must contain four integers in [0,1000]")

    answerability = float(prediction["answerable"] is True)
    image_match = float(prediction["page_id"] == gold_page_id)
    box_reward = 0.0
    if image_match and prediction["bbox"] is not None:
        box_reward = mapped_giou_reward(prediction["bbox"], gold_box)

    score = (
        config.vpl_lambda_fmt
        + config.vpl_lambda_answerability * answerability
        + config.vpl_lambda_image * image_match
        + config.vpl_lambda_box * box_reward
    )
    return RewardResult(
        float(score),
        {"format": 1.0, "answerability": answerability, "image": image_match, "box_giou_mapped": box_reward},
        True,
        prediction,
    )
