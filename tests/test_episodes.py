import random

import pytest
from PIL import Image, ImageDraw

from docrlvr.config import AugmentationConfig, CropConfig, EpisodeConfig, PageConfig
from docrlvr.episodes import generate_gpr_episode, generate_vpl_episode


def make_page(seed: int, size=(200, 300)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20 + seed, 30, 120, 160), fill=(20 * seed, 40, 120))
    draw.text((25, 180), f"page {seed}", fill="black")
    return image


def test_gpr_target_is_inverse_display_permutation():
    pages = [make_page(1), make_page(2), make_page(3), make_page(4)]
    episode = generate_gpr_episode(pages, random.Random(7), PageConfig(header_footer_fraction=0.0))
    assert len(episode.images) == 4
    # Pixel (50, 50) lies inside each page's uniquely coloured rectangle and is
    # unaffected by the header/footer mask. Reconstruct the original order from
    # the visible image payloads without exposing the permutation in extra_info.
    displayed_signatures = [image.getpixel((50, 50)) for image in episode.images]
    original_signatures = [page.getpixel((50, 50)) for page in pages]
    for original_index, visible_index in enumerate(episode.ground_truth["order"]):
        assert displayed_signatures[visible_index - 1] == original_signatures[original_index]
    assert "displayed_original_indices_zero_based" not in episode.extra_info


def test_vpl_positive_keeps_source_page_and_bbox_on_original_page():
    pages = [make_page(1), make_page(2), make_page(3)]
    episode = generate_vpl_episode(
        "doc-a",
        pages,
        rng=random.Random(1),
        crop_config=CropConfig(max_crop_attempts=100),
        augmentation_config=AugmentationConfig(
            scale_range=(1.0, 1.0),
            rotation_degrees=0.0,
            blur_radius_range=(0.0, 0.0),
            gaussian_noise_std_range=(0.0, 0.0),
        ),
        force_answerable=True,
    )
    assert episode.ground_truth["answerable"] is True
    assert len(episode.images) == 4  # 3 pages + query crop
    assert len(episode.ground_truth["bbox"]) == 4
    assert "source_box_normalized_0_1000" not in episode.extra_info
    assert "source_page_index_zero_based" not in episode.extra_info


def test_vpl_source_removal_reindexes_visible_pages():
    pages = [make_page(1), make_page(2), make_page(3)]
    episode = generate_vpl_episode(
        "doc-a",
        pages,
        rng=random.Random(3),
        force_answerable=False,
        force_negative_strategy="source_removal",
    )
    assert episode.ground_truth == {
        "task": "vpl", "answerable": False, "page_id": None, "bbox": None
    }
    assert len(episode.images) == 3  # two visible pages + query crop


def test_vpl_cross_document_mismatch_keeps_query_and_uses_other_pages():
    pages = [make_page(1), make_page(2)]
    other = {"doc-b": [make_page(3), make_page(4), make_page(5)]}
    episode = generate_vpl_episode(
        "doc-a",
        pages,
        other_documents=other,
        rng=random.Random(3),
        force_answerable=False,
        force_negative_strategy="cross_document",
    )
    assert len(episode.images) == 4  # 3 mismatch pages + retained query crop
    assert "negative_strategy" not in episode.extra_info


def test_episode_generators_enforce_paper_document_page_range():
    from docrlvr.episodes import generate_gpr_episode, generate_vpl_episode

    one_page = [Image.new("RGB", (100, 100), "white")]
    with pytest.raises(ValueError, match="2-15"):
        generate_gpr_episode(one_page)
    with pytest.raises(ValueError, match="2-15"):
        generate_vpl_episode("doc", one_page)
