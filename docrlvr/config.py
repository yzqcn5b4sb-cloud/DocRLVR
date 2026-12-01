"""Configuration values, separating paper-specified values from defaults.

Values marked ENGINEERING DEFAULT are not specified numerically in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Tuple


@dataclass(frozen=True)
class PageConfig:
    # Paper: preserve aspect ratio; resize only if the longer side exceeds 800 px.
    max_side: int = 800

    # Paper says to mask small header/footer regions but does not give a ratio.
    # ENGINEERING DEFAULT: mask 5% of page height at both top and bottom.
    header_footer_fraction: float = 0.05

    def __post_init__(self) -> None:
        if self.max_side <= 0:
            raise ValueError("max_side must be positive")
        if not math.isfinite(self.header_footer_fraction) or not 0.0 <= self.header_footer_fraction < 0.5:
            raise ValueError("header_footer_fraction must be finite and in [0, 0.5)")


@dataclass(frozen=True)
class CropConfig:
    # Paper-specified VPL crop ranges, relative to the resized source page.
    width_fraction: Tuple[float, float] = (0.10, 0.50)
    height_fraction: Tuple[float, float] = (0.05, 0.30)

    # Paper: estimate background from a border band occupying 5% of width/height.
    border_fraction: float = 0.05
    # Paper: background if RGB L-infinity distance from median border color < 15.
    background_linf_threshold: int = 15
    # Paper: retain only if estimated background-pixel ratio is below 0.9.
    max_background_ratio: float = 0.90
    # ENGINEERING DEFAULT: retry budget is not specified by the paper.
    max_crop_attempts: int = 100

    def __post_init__(self) -> None:
        for name, bounds in (("width_fraction", self.width_fraction), ("height_fraction", self.height_fraction)):
            if len(bounds) != 2 or not (0.0 < bounds[0] <= bounds[1] <= 1.0):
                raise ValueError(f"{name} must satisfy 0 < min <= max <= 1")
        if not math.isfinite(self.border_fraction) or not 0.0 < self.border_fraction <= 0.5:
            raise ValueError("border_fraction must be finite and in (0, 0.5]")
        if self.background_linf_threshold < 0:
            raise ValueError("background_linf_threshold must be non-negative")
        if not math.isfinite(self.max_background_ratio) or not 0.0 <= self.max_background_ratio <= 1.0:
            raise ValueError("max_background_ratio must be finite and in [0, 1]")
        if self.max_crop_attempts <= 0:
            raise ValueError("max_crop_attempts must be positive")


@dataclass(frozen=True)
class AugmentationConfig:
    """Mild query-only perturbations.

    The paper names random resizing/scaling, small in-plane rotation, mild blur,
    and additive image noise, but does not publish numeric distributions.
    The ranges below are ENGINEERING DEFAULTS, not claimed paper values.
    """

    scale_range: Tuple[float, float] = (0.90, 1.10)
    rotation_degrees: float = 5.0
    blur_radius_range: Tuple[float, float] = (0.0, 0.7)
    gaussian_noise_std_range: Tuple[float, float] = (0.0, 5.0)

    def __post_init__(self) -> None:
        if len(self.scale_range) != 2 or not (
            math.isfinite(self.scale_range[0])
            and math.isfinite(self.scale_range[1])
            and 0.0 < self.scale_range[0] <= self.scale_range[1]
        ):
            raise ValueError("scale_range must satisfy finite 0 < min <= max")
        if not math.isfinite(self.rotation_degrees) or self.rotation_degrees < 0:
            raise ValueError("rotation_degrees must be finite and non-negative")
        for name, bounds in (("blur_radius_range", self.blur_radius_range), ("gaussian_noise_std_range", self.gaussian_noise_std_range)):
            if len(bounds) != 2 or not (
                math.isfinite(bounds[0]) and math.isfinite(bounds[1]) and 0.0 <= bounds[0] <= bounds[1]
            ):
                raise ValueError(f"{name} must satisfy finite 0 <= min <= max")


@dataclass(frozen=True)
class EpisodeConfig:
    # Paper: 8:2 answerable:unanswerable.
    answerable_probability: float = 0.80
    # Paper: the two negative strategies are sampled with equal probability.
    source_removal_probability_within_negative: float = 0.50

    def __post_init__(self) -> None:
        if not math.isfinite(self.answerable_probability) or not 0.0 <= self.answerable_probability <= 1.0:
            raise ValueError("answerable_probability must be finite and in [0, 1]")
        if not math.isfinite(self.source_removal_probability_within_negative) or not 0.0 <= self.source_removal_probability_within_negative <= 1.0:
            raise ValueError("source_removal_probability_within_negative must be finite and in [0, 1]")


@dataclass(frozen=True)
class RewardConfig:
    # Paper Appendix A.3/A.4. The weights are fixed to the reported values.
    gpr_lambda_fmt: float = 0.1
    gpr_lambda_em: float = 0.1
    gpr_lambda_kendall: float = 0.4
    gpr_lambda_adjacency: float = 0.4

    vpl_lambda_fmt: float = 0.1
    vpl_lambda_answerability: float = 0.3
    vpl_lambda_image: float = 0.3
    vpl_lambda_box: float = 0.3
    vpl_lambda_refusal: float = 0.9

    def __post_init__(self) -> None:
        gpr = (self.gpr_lambda_fmt, self.gpr_lambda_em, self.gpr_lambda_kendall, self.gpr_lambda_adjacency)
        vpl_positive = (self.vpl_lambda_fmt, self.vpl_lambda_answerability, self.vpl_lambda_image, self.vpl_lambda_box)
        vpl_negative = (self.vpl_lambda_fmt, self.vpl_lambda_refusal)
        for name, weights in (("GPR", gpr), ("VPL positive", vpl_positive), ("VPL negative", vpl_negative)):
            if any(not math.isfinite(w) or w < 0.0 for w in weights):
                raise ValueError(f"{name} reward weights must be finite and non-negative")
            if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-8):
                raise ValueError(f"{name} reward weights must sum to 1.0; got {sum(weights)}")


@dataclass(frozen=True)
class PdfConfig:
    # Paper does not specify PDF rasterization DPI.
    # ENGINEERING DEFAULT: 144 DPI; input can instead be pre-rendered page images.
    render_dpi: int = 144

    def __post_init__(self) -> None:
        if self.render_dpi <= 0:
            raise ValueError("render_dpi must be positive")


@dataclass(frozen=True)
class DocRLVRConfig:
    page: PageConfig = field(default_factory=PageConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    pdf: PdfConfig = field(default_factory=PdfConfig)
