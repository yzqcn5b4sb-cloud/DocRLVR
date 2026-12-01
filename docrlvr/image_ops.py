"""Image preprocessing and VPL crop construction."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

from .config import AugmentationConfig, CropConfig, PageConfig

Box = Tuple[int, int, int, int]


def as_rgb(image: Image.Image) -> Image.Image:
    """Convert an image to RGB without changing its pixel geometry."""
    return image.convert("RGB")


def resize_page(image: Image.Image, max_side: int = 800) -> Image.Image:
    """Apply the paper's aspect-preserving, max-long-side resize rule.

    W' = floor(r W), H' = floor(r H), r = min(1, max_side/max(W,H)).
    Images whose two sides are already <= max_side are left unchanged.
    """
    if max_side <= 0:
        raise ValueError("max_side must be positive")
    image = as_rgb(image)
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {image.size}")
    scale = min(1.0, float(max_side) / float(max(width, height)))
    if scale == 1.0:
        return image.copy()
    new_width = max(1, math.floor(scale * width))
    new_height = max(1, math.floor(scale * height))
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def estimate_background_color(
    image: Image.Image, border_fraction: float = 0.05
) -> Tuple[int, int, int]:
    """Estimate page background as channel-wise median of the border band.

    The border band is the union of top/bottom strips (5% of page height) and
    left/right strips (5% of page width), matching the supplement's description.
    """
    if not (0.0 < border_fraction <= 0.5):
        raise ValueError("border_fraction must be in (0, 0.5]")
    arr = np.asarray(as_rgb(image), dtype=np.uint8)
    height, width, _ = arr.shape
    band_y = max(1, int(math.ceil(height * border_fraction)))
    band_x = max(1, int(math.ceil(width * border_fraction)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:band_y, :] = True
    mask[-band_y:, :] = True
    mask[:, :band_x] = True
    mask[:, -band_x:] = True
    border_pixels = arr[mask]
    median = np.median(border_pixels, axis=0)
    return tuple(int(round(x)) for x in median.tolist())


def background_pixel_ratio(
    image: Image.Image,
    background_rgb: Sequence[int],
    threshold: int = 15,
) -> float:
    """Fraction of pixels whose RGB L-infinity distance is < threshold."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if len(background_rgb) != 3 or any(not 0 <= int(channel) <= 255 for channel in background_rgb):
        raise ValueError("background_rgb must contain three 8-bit RGB channels")
    arr = np.asarray(as_rgb(image), dtype=np.int16)
    bg = np.asarray(background_rgb, dtype=np.int16).reshape(1, 1, 3)
    is_background = np.max(np.abs(arr - bg), axis=2) < threshold
    return float(is_background.mean())


def mask_header_footer(
    image: Image.Image,
    fraction: float = 0.05,
    fill_rgb: Optional[Sequence[int]] = None,
) -> Image.Image:
    """Mask top and bottom header/footer bands using a position-only rule.

    The paper specifies position-based masking but not the exact band size or
    fill strategy. The default 5% per edge and median-border fill are explicit
    engineering defaults and can be overridden in config.
    """
    if not (0.0 <= fraction < 0.5):
        raise ValueError("fraction must be in [0, 0.5)")
    image = as_rgb(image).copy()
    width, height = image.size
    band = int(math.floor(height * fraction))
    if band == 0:
        return image
    if fill_rgb is None:
        fill_rgb = estimate_background_color(image, border_fraction=0.05)
    fill = tuple(int(max(0, min(255, c))) for c in fill_rgb)
    arr = np.asarray(image, dtype=np.uint8).copy()
    arr[:band, :, :] = fill
    arr[height - band :, :, :] = fill
    return Image.fromarray(arr)


def normalize_box(box: Box, page_size: Tuple[int, int]) -> list[int]:
    """Normalize pixel xyxy coordinates to integer [0,1000] using floor."""
    width, height = page_size
    if width <= 0 or height <= 0:
        raise ValueError("page dimensions must be positive")
    x1, y1, x2, y2 = box
    values = [
        math.floor(1000 * x1 / width),
        math.floor(1000 * y1 / height),
        math.floor(1000 * x2 / width),
        math.floor(1000 * y2 / height),
    ]
    return [int(max(0, min(1000, v))) for v in values]


def sample_nonblank_crop(
    page: Image.Image,
    rng: random.Random,
    config: CropConfig,
) -> Tuple[Image.Image, Box]:
    """Sample a random rectangle satisfying the paper's non-blank criterion."""
    page = as_rgb(page)
    width, height = page.size
    if width < 2 or height < 2:
        raise ValueError("Page is too small to sample a crop")
    background = estimate_background_color(page, config.border_fraction)

    for _ in range(config.max_crop_attempts):
        crop_w = max(1, int(round(width * rng.uniform(*config.width_fraction))))
        crop_h = max(1, int(round(height * rng.uniform(*config.height_fraction))))
        crop_w = min(crop_w, width)
        crop_h = min(crop_h, height)
        x1 = rng.randint(0, width - crop_w)
        y1 = rng.randint(0, height - crop_h)
        x2, y2 = x1 + crop_w, y1 + crop_h
        crop = page.crop((x1, y1, x2, y2))
        ratio = background_pixel_ratio(
            crop, background, config.background_linf_threshold
        )
        if ratio < config.max_background_ratio:
            return crop, (x1, y1, x2, y2)

    raise RuntimeError(
        f"Could not sample a non-blank crop in {config.max_crop_attempts} attempts; "
        "skip this document/episode or adjust only after recording the change."
    )


def augment_query_crop(
    crop: Image.Image,
    rng: random.Random,
    config: AugmentationConfig,
) -> Image.Image:
    """Apply mild geometric/photometric perturbations to the query crop only.

    The paper does not specify numeric augmentation distributions. This function
    uses the explicit configurable engineering defaults in AugmentationConfig.
    The document page and supervision box must never be changed by this function.
    """
    image = as_rgb(crop)

    scale = rng.uniform(*config.scale_range)
    if scale <= 0:
        raise ValueError("Augmentation scale must be positive")
    if scale != 1.0:
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.BICUBIC)

    angle = rng.uniform(-config.rotation_degrees, config.rotation_degrees)
    if angle:
        # expand=True preserves all rotated crop content; target remains on the
        # unaugmented source page as required by the paper.
        image = image.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=estimate_background_color(crop, 0.05),
        )

    blur_radius = rng.uniform(*config.blur_radius_range)
    if blur_radius > 0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    noise_std = rng.uniform(*config.gaussian_noise_std_range)
    if noise_std > 0:
        arr = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(rng.randrange(0, 2**32)).normal(
            loc=0.0, scale=noise_std, size=arr.shape
        )
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr)

    return image


def load_pdf_pages(pdf_path: str | Path, dpi: int = 144) -> list[Image.Image]:
    """Render a PDF to RGB pages. DPI is an explicit engineering default."""
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("PyMuPDF is required to render PDF files") from exc

    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)
    pages: list[Image.Image] = []
    with fitz.open(pdf_path) as document:
        if not 2 <= len(document) <= 15:
            raise ValueError(
                f"PDF {pdf_path} has {len(document)} pages; paper's training corpus retains 2-15 pages"
            )
        for page in document:
            pix = page.get_pixmap(matrix=matrix, alpha=False, colorspace=fitz.csRGB)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            pages.append(image)
    if not pages:
        raise ValueError(f"PDF contains no pages: {pdf_path}")
    return pages


def load_page_images(paths: Iterable[str | Path], max_side: int = 800) -> list[Image.Image]:
    """Load pre-rendered page images and apply the paper's page resize rule."""
    result = []
    for path in paths:
        with Image.open(path) as image:
            result.append(resize_page(image, max_side=max_side))
    if not result:
        raise ValueError("A document must contain at least one page")
    return result
