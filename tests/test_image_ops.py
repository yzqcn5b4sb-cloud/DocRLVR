from PIL import Image

from docrlvr.image_ops import normalize_box, resize_page


def test_resize_preserves_aspect_and_floors_dimensions():
    image = Image.new("RGB", (1601, 801), "white")
    resized = resize_page(image, 800)
    assert resized.size == (800, 400)


def test_small_image_is_unchanged():
    image = Image.new("RGB", (640, 480), "white")
    assert resize_page(image, 800).size == (640, 480)


def test_bbox_normalization_uses_floor_and_clips():
    assert normalize_box((1, 2, 99, 49), (100, 50)) == [10, 40, 990, 980]
    assert normalize_box((-1, -1, 101, 51), (100, 50)) == [0, 0, 1000, 1000]


def test_pdf_page_count_is_checked_before_rasterization(tmp_path):
    import fitz
    import pytest

    pdf_path = tmp_path / "one_page.pdf"
    document = fitz.open()
    document.new_page(width=200, height=300)
    document.save(pdf_path)
    document.close()

    from docrlvr.image_ops import load_pdf_pages

    with pytest.raises(ValueError, match="2-15 pages"):
        load_pdf_pages(pdf_path, dpi=72)
