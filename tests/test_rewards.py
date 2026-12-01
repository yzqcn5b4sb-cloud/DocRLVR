import json

from docrlvr.rewards import (
    adjacency_reward,
    extract_think_answer,
    generalized_iou_xyxy,
    mapped_giou_reward,
    score_gpr,
    score_vpl,
)


def test_gpr_perfect_reward_is_one():
    response = "<think>Compare layout and transitions.</think><answer>[2, 1, 3]</answer>"
    result = score_gpr(response, [2, 1, 3])
    assert result.format_valid
    assert abs(result.score - 1.0) < 1e-9


def test_gpr_invalid_list_gets_zero_total_reward():
    response = "<think>reason</think><answer>[1, 1, 3]</answer>"
    result = score_gpr(response, [2, 1, 3])
    assert not result.format_valid
    assert result.score == 0.0


def test_gpr_format_failure_gets_zero():
    result = score_gpr("[2, 1, 3]", [2, 1, 3])
    assert result.score == 0.0


def test_adjacency_uses_directed_transitions():
    assert adjacency_reward([1, 2, 3], [1, 2, 3]) == 1.0
    assert adjacency_reward([3, 2, 1], [1, 2, 3]) == 0.0


def test_vpl_positive_perfect_reward_is_one():
    answer = {"answerable": True, "page_id": "Image 2", "bbox": [100, 100, 500, 500]}
    response = f"<think>Find the matching patch.</think><answer>{json.dumps(answer)}</answer>"
    result = score_vpl(response, True, "Image 2", [100, 100, 500, 500])
    assert result.format_valid
    assert abs(result.score - 1.0) < 1e-9


def test_vpl_negative_refusal_reward_is_one():
    answer = {"answerable": False, "page_id": None, "bbox": None}
    response = f"<think>No matching patch is visible.</think><answer>{json.dumps(answer)}</answer>"
    result = score_vpl(response, False, None, None)
    assert result.format_valid
    assert abs(result.score - 1.0) < 1e-9


def test_vpl_negative_partial_refusal_gets_format_only():
    answer = {"answerable": False, "page_id": "Image 1", "bbox": None}
    response = f"<think>Maybe absent.</think><answer>{json.dumps(answer)}</answer>"
    result = score_vpl(response, False, None, None)
    assert result.format_valid
    assert abs(result.score - 0.1) < 1e-9


def test_giou_identical_and_disjoint():
    assert generalized_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert generalized_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) < 0.0
    assert mapped_giou_reward([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0


def test_answer_tags_must_be_ordered_unique_and_cover_completion():
    assert extract_think_answer("<think>x</think><answer>y</answer>") is not None
    assert extract_think_answer("\n<think>x</think>\n<answer>y</answer>\n") is not None
    assert extract_think_answer("<answer>y</answer><think>x</think>") is None
    assert extract_think_answer("<think>x</think><answer>y</answer><answer>z</answer>") is None
    assert extract_think_answer("prefix<think>x</think><answer>y</answer>") is None
    assert extract_think_answer("<think>x</think>extra<answer>y</answer>") is None
    assert extract_think_answer("<think>x</think><answer>y</answer>suffix") is None


def test_vpl_parser_rejects_duplicate_json_keys_and_nan():
    from docrlvr.rewards import parse_vpl_object

    assert parse_vpl_object('{"answerable":true,"answerable":false,"page_id":null,"bbox":null}') is None
    assert parse_vpl_object('{"answerable":true,"page_id":null,"bbox":[NaN,0,1,1]}') is None
