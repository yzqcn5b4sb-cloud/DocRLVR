"""Pure analysis helpers for Appendix C attention metrics and Appendix D mining."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def page_attention_mass(
    attention: np.ndarray,
    page_token_indices: Mapping[str, Sequence[int]],
    last_n_layers: int = 6,
) -> dict[str, float]:
    """Compute page-level attention mass using Supplementary Eq. (1)-(3).

    Args:
        attention: raw decoder attention with shape [layers, heads, T_gen, T_ctx].
        page_token_indices: mapping from page identifier to visual-token indices
            in the context sequence. The caller must obtain these spans from the
            selected VLM processor/tokenizer; this helper does not infer them.
        last_n_layers: paper uses K=6.

    Returns:
        M(page) = sum_v w_v for each page, where attention is averaged over the
        final layers, all heads, and generated-token trajectory.
    """
    values = np.asarray(attention, dtype=np.float64)
    if values.ndim != 4:
        raise ValueError("attention must have shape [layers, heads, T_gen, T_ctx]")
    layers, heads, t_gen, t_ctx = values.shape
    if layers == 0 or heads == 0 or t_gen == 0 or t_ctx == 0:
        raise ValueError("attention dimensions must all be non-zero")
    if last_n_layers <= 0:
        raise ValueError("last_n_layers must be positive")
    if last_n_layers > layers:
        raise ValueError(
            f"Requested final {last_n_layers} layers, but attention has only {layers}"
        )
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("attention probabilities must be finite and non-negative")

    # Abar[u,v] = mean over final K layers and all H heads.
    aggregated = values[-last_n_layers:].mean(axis=(0, 1))  # [T_gen, T_ctx]
    # w_v = mean over generated-token trajectory.
    token_scores = aggregated.mean(axis=0)  # [T_ctx]

    masses: dict[str, float] = {}
    assigned_indices: set[int] = set()
    for page_id, indices in page_token_indices.items():
        raw_indices = list(indices)
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in raw_indices):
            raise TypeError(f"Visual-token indices for {page_id} must be integers")
        index_list = [int(i) for i in raw_indices]
        if len(index_list) != len(set(index_list)):
            raise ValueError(f"Duplicate visual-token index for {page_id}")
        if any(i < 0 or i >= t_ctx for i in index_list):
            raise IndexError(f"Token index out of range for {page_id}")
        overlap = assigned_indices.intersection(index_list)
        if overlap:
            raise ValueError(f"Visual-token indices overlap across pages: {sorted(overlap)[:5]}")
        assigned_indices.update(index_list)
        masses[page_id] = float(token_scores[index_list].sum()) if index_list else 0.0
    return masses


def evidence_attention_cv(
    page_masses: Mapping[str, float], evidence_page_ids: Sequence[str]
) -> float:
    """Population coefficient of variation over GT evidence-page attention.

    This matches Appendix C's population standard deviation (denominator n).
    Returns +inf when the mean evidence attention is zero, where CV is undefined.
    """
    if len(evidence_page_ids) < 2:
        raise ValueError("CV is defined here for multi-hop examples with >=2 evidence pages")
    if len(set(evidence_page_ids)) != len(evidence_page_ids):
        raise ValueError("evidence_page_ids must be unique")
    missing = [page_id for page_id in evidence_page_ids if page_id not in page_masses]
    if missing:
        raise KeyError(f"Missing evidence page masses: {missing}")
    values = np.asarray([page_masses[page_id] for page_id in evidence_page_ids], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("page attention masses must be finite and non-negative")
    mean = float(values.mean())
    if mean == 0.0:
        return math.inf
    std = float(np.sqrt(np.mean((values - mean) ** 2)))
    return std / mean


def consensus_filter_mask(
    grouped_rewards: Sequence[Sequence[float]],
    group_size: int = 8,
    reward_threshold: float = 0.8,
) -> list[bool]:
    """Appendix D consensus filter: retain 1 <= C(x) <= K-1.

    C(x) counts sampled responses whose deterministic verifiable reward is
    strictly greater than tau. The paper uses K=8 and tau=0.8.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if not math.isfinite(reward_threshold) or not 0.0 <= reward_threshold <= 1.0:
        raise ValueError("reward_threshold must be finite and in [0, 1]")
    mask: list[bool] = []
    for index, rewards in enumerate(grouped_rewards):
        if len(rewards) != group_size:
            raise ValueError(
                f"Sample {index} has {len(rewards)} rewards; expected group_size={group_size}"
            )
        numeric_rewards = [float(reward) for reward in rewards]
        if any(not math.isfinite(reward) or not 0.0 <= reward <= 1.0 for reward in numeric_rewards):
            raise ValueError(f"Sample {index} contains a reward outside finite [0, 1]")
        consensus = sum(reward > reward_threshold for reward in numeric_rewards)
        mask.append(1 <= consensus <= group_size - 1)
    return mask
