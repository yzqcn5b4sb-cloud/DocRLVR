import pytest

from docrlvr.config import AugmentationConfig, CropConfig, EpisodeConfig, PageConfig, PdfConfig


def test_invalid_page_mask_fraction_rejected():
    with pytest.raises(ValueError):
        PageConfig(header_footer_fraction=0.5)


def test_invalid_crop_range_rejected():
    with pytest.raises(ValueError):
        CropConfig(width_fraction=(0.6, 0.4))


def test_invalid_augmentation_scale_rejected():
    with pytest.raises(ValueError):
        AugmentationConfig(scale_range=(0.0, 1.0))


def test_invalid_sampling_probability_rejected():
    with pytest.raises(ValueError):
        EpisodeConfig(answerable_probability=1.5)


def test_invalid_pdf_dpi_rejected():
    with pytest.raises(ValueError):
        PdfConfig(render_dpi=0)


def test_reward_weights_must_match_paper_normalization():
    from docrlvr.config import RewardConfig

    with pytest.raises(ValueError):
        RewardConfig(gpr_lambda_fmt=0.2)


def test_config_rejects_unknown_sections(tmp_path):
    from docrlvr.build import load_config

    path = tmp_path / "bad.yaml"
    path.write_text("crops:\n  width_fraction: [0.1, 0.5]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config sections"):
        load_config(path)
