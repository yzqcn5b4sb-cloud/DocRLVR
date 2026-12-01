"""Deterministic episode construction for GPR and VPL."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Mapping, Optional, Sequence

from PIL import Image

from .config import (
    AugmentationConfig,
    CropConfig,
    EpisodeConfig,
    PageConfig,
)
from .image_ops import (
    augment_query_crop,
    mask_header_footer,
    normalize_box,
    sample_nonblank_crop,
    resize_page,
)
from .prompts import make_chat_prompt


@dataclass
class Episode:
    task: str
    prompt: list[dict[str, str]]
    images: list[Image.Image]
    ground_truth: dict[str, Any]
    extra_info: dict[str, Any] = field(default_factory=dict)


def generate_gpr_episode(
    pages: Sequence[Image.Image],
    rng: Optional[random.Random] = None,
    page_config: Optional[PageConfig] = None,
) -> Episode:
    """Shuffle pages and derive the inverse permutation as the target order.

    Visible IDs are assigned AFTER shuffling. The target is a list of those
    visible IDs in original-document order, exactly as defined in Eq. (6).
    """
    if not 2 <= len(pages) <= 15:
        raise ValueError("GPR training documents must contain 2-15 pages")
    rng = rng or random.Random()
    page_config = page_config or PageConfig()
    # Apply the shared paper preprocessing even when the generator is called
    # directly rather than through the corpus builder.
    pages = [resize_page(page, max_side=page_config.max_side) for page in pages]

    original_indices = list(range(len(pages)))
    displayed_original_indices = original_indices.copy()
    rng.shuffle(displayed_original_indices)

    # inverse[original_index] = visible 1-based identifier
    inverse = [0] * len(pages)
    for visible_zero_based, original_zero_based in enumerate(displayed_original_indices):
        inverse[original_zero_based] = visible_zero_based + 1
    target_order = [inverse[original_idx] for original_idx in original_indices]

    # The paper's header/footer mask is applied before GPR episode construction.
    # Page identifiers are assigned after shuffling, but masking is page-local.
    displayed_images = [
        mask_header_footer(pages[idx], fraction=page_config.header_footer_fraction)
        for idx in displayed_original_indices
    ]
    prompt = make_chat_prompt("gpr", len(displayed_images))
    return Episode(
        task="gpr",
        prompt=prompt,
        images=displayed_images,
        ground_truth={"task": "gpr", "order": target_order},
        # Do not place the inverse permutation in extra_info: verl forwards this
        # field to the reward function. The target belongs only in ground_truth.
        extra_info={"num_pages": len(pages)},
    )


def generate_vpl_episode(
    document_id: str,
    pages: Sequence[Image.Image],
    other_documents: Optional[Mapping[str, Sequence[Image.Image]]] = None,
    rng: Optional[random.Random] = None,
    crop_config: Optional[CropConfig] = None,
    augmentation_config: Optional[AugmentationConfig] = None,
    episode_config: Optional[EpisodeConfig] = None,
    page_config: Optional[PageConfig] = None,
    force_answerable: Optional[bool] = None,
    force_negative_strategy: Optional[str] = None,
) -> Episode:
    """Construct one VPL episode from raw page images.

    Positive: source page remains visible; query is an augmented crop; target
    bbox is on the original, unaugmented, resized page.
    Negative: either remove the source page and re-index, or replace the visible
    document with a different document while retaining the query crop.
    """
    if not 2 <= len(pages) <= 15:
        raise ValueError("VPL training documents must contain 2-15 pages")
    rng = rng or random.Random()
    crop_config = crop_config or CropConfig()
    augmentation_config = augmentation_config or AugmentationConfig()
    episode_config = episode_config or EpisodeConfig()
    page_config = page_config or PageConfig()
    # The crop coordinates and target box are defined on the resized model-input
    # page, not on the original PDF raster.
    pages = [resize_page(page, max_side=page_config.max_side) for page in pages]

    source_page_index = rng.randrange(len(pages))
    source_page = pages[source_page_index]
    crop, pixel_box = sample_nonblank_crop(source_page, rng, crop_config)
    query_crop = augment_query_crop(crop, rng, augmentation_config)
    gold_box = normalize_box(pixel_box, source_page.size)

    answerable = (
        force_answerable
        if force_answerable is not None
        else rng.random() < episode_config.answerable_probability
    )

    if answerable:
        visible_pages = list(pages)
        page_id = f"Image {source_page_index + 1}"
        target = {
            "task": "vpl",
            "answerable": True,
            "page_id": page_id,
            "bbox": gold_box,
        }
    else:
        strategy = force_negative_strategy
        if strategy is None:
            strategy = (
                "source_removal"
                if rng.random() < episode_config.source_removal_probability_within_negative
                else "cross_document"
            )
        if strategy == "source_removal":
            visible_pages = [p for i, p in enumerate(pages) if i != source_page_index]
            if not visible_pages:
                raise ValueError("Source-page removal would leave no visible pages")
        elif strategy == "cross_document":
            if not other_documents:
                raise ValueError(
                    "Cross-document negative requires other_documents; "
                    "do not silently replace it with source removal"
                )
            candidates = [
                (key, value)
                for key, value in other_documents.items()
                if key != document_id and len(value) > 0
            ]
            if not candidates:
                raise ValueError("No different non-empty document available for mismatch")
            _, mismatch_pages = rng.choice(candidates)
            if not 2 <= len(mismatch_pages) <= 15:
                raise ValueError("Cross-document mismatch candidate must contain 2-15 pages")
            from pathlib import Path
            if mismatch_pages and isinstance(mismatch_pages[0], (str, bytes, Path)):
                # build_records passes cached paths so only the selected mismatch
                # document is loaded into memory for this episode.
                from PIL import Image as PILImage
                loaded = []
                for image_path in mismatch_pages:
                    with PILImage.open(image_path) as image:
                        loaded.append(resize_page(image.convert("RGB"), max_side=page_config.max_side))
                visible_pages = loaded
            else:
                visible_pages = [
                    resize_page(page, max_side=page_config.max_side)
                    for page in mismatch_pages
                ]
        else:
            raise ValueError(f"Unknown negative strategy: {strategy}")
        target = {
            "task": "vpl",
            "answerable": False,
            "page_id": None,
            "bbox": None,
        }

    # Images are ordered page 1..N, followed by the query crop. The crop is the
    # only augmented visual input; page images are returned unchanged.
    prompt = make_chat_prompt("vpl", len(visible_pages))
    return Episode(
        task="vpl",
        prompt=prompt,
        images=[*visible_pages, query_crop],
        ground_truth=target,
        # Keep supervision labels out of extra_info. verl passes extra_info to
        # the reward function; the only gold target is ground_truth.
        extra_info={"num_visible_pages": len(visible_pages)},
    )
