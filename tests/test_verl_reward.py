import json

from docrlvr.verl_reward import compute_score


def test_verl_custom_reward_entrypoint_gpr():
    gt = json.dumps({"task": "gpr", "order": [2, 1]})
    result = compute_score(
        "docrlvr_gpr",
        "<think>Check order.</think><answer>[2, 1]</answer>",
        gt,
        extra_info={},
    )
    assert result["score"] == 1.0
    assert result["format_valid"] == 1.0


def test_verl_custom_reward_entrypoint_vpl():
    gt = json.dumps({
        "task": "vpl",
        "answerable": False,
        "page_id": None,
        "bbox": None,
    })
    result = compute_score(
        "docrlvr_vpl",
        '<think>Absent.</think><answer>{"answerable":false,"page_id":null,"bbox":null}</answer>',
        gt,
    )
    assert result["score"] == 1.0
    assert result["vpl_refusal"] == 1.0
