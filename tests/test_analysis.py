import math

import numpy as np
import pytest

from docrlvr.analysis import consensus_filter_mask, evidence_attention_cv, page_attention_mass


def test_page_attention_mass_averages_last_six_layers_and_heads():
    # 6 layers, 2 heads, 2 generated tokens, 4 context tokens.
    attention = np.ones((6, 2, 2, 4), dtype=np.float64)
    attention[:, :, :, 0] = 2.0
    masses = page_attention_mass(attention, {"Image 1": [0, 1], "Image 2": [2, 3]})
    assert masses["Image 1"] == 1.5 * 2  # token 0=2, token 1=1
    assert masses["Image 2"] == 2.0


def test_evidence_attention_cv_uses_population_std():
    cv = evidence_attention_cv({"Image 1": 1.0, "Image 2": 3.0}, ["Image 1", "Image 2"])
    assert cv == 0.5


def test_evidence_attention_cv_zero_mean_is_infinite():
    assert math.isinf(evidence_attention_cv({"a": 0.0, "b": 0.0}, ["a", "b"]))


def test_consensus_filter_matches_appendix_d_rule():
    groups = [
        [0.9] * 8,                    # too easy: C=K, drop
        [0.1] * 8,                    # too hard: C=0, drop
        [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # intermediate, keep
    ]
    assert consensus_filter_mask(groups) == [False, False, True]


def test_consensus_filter_rejects_wrong_group_size():
    with pytest.raises(ValueError):
        consensus_filter_mask([[0.9, 0.1]], group_size=8)


def test_page_attention_rejects_overlapping_or_non_integer_page_spans():
    attention = np.ones((6, 2, 2, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        page_attention_mass(attention, {"Image 1": [0, 1], "Image 2": [1, 2]})
    with pytest.raises(TypeError):
        page_attention_mass(attention, {"Image 1": [0, 1.5]})


def test_page_attention_rejects_non_probability_values():
    attention = np.ones((6, 2, 2, 4), dtype=np.float64)
    attention[0, 0, 0, 0] = -0.1
    with pytest.raises(ValueError):
        page_attention_mass(attention, {"Image 1": [0]})


def test_evidence_cv_rejects_duplicate_page_ids():
    with pytest.raises(ValueError):
        evidence_attention_cv({"a": 1.0}, ["a", "a"])


def test_consensus_filter_rejects_out_of_range_reward():
    with pytest.raises(ValueError):
        consensus_filter_mask([[1.1] + [0.0] * 7])
