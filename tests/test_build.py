import json
from pathlib import Path

from PIL import Image, ImageDraw

from docrlvr.build import build_records, _make_vpl_sampling_schedule
from docrlvr.config import DocRLVRConfig, AugmentationConfig


def _make_doc(root: Path, doc_idx: int):
    paths = []
    for page_idx in range(3):
        image = Image.new("RGB", (200, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 30, 150, 220), fill=(30 + doc_idx * 10, 70 + page_idx * 20, 120))
        draw.text((25, 240), f"{doc_idx}-{page_idx}", fill="black")
        path = root / f"d{doc_idx}_p{page_idx}.png"
        image.save(path)
        paths.append(str(path))
    return paths


def test_build_records_vpl_balances_8_to_2_and_negative_types(tmp_path):
    prepared = {f"d{i}": _make_doc(tmp_path, i) for i in range(10)}
    config = DocRLVRConfig(
        augmentation=AugmentationConfig(
            scale_range=(1.0, 1.0),
            rotation_degrees=0.0,
            blur_radius_range=(0.0, 0.0),
            gaussian_noise_std_range=(0.0, 0.0),
        )
    )
    records = build_records(prepared, "vpl", tmp_path / "episodes", config, seed=11)
    ground_truths = [json.loads(row["reward_model"]["ground_truth"]) for row in records]
    assert len(records) == 10
    assert sum(gt["answerable"] for gt in ground_truths) == 8
    negatives = [row for row in records if not json.loads(row["reward_model"]["ground_truth"])["answerable"]]
    assert len(negatives) == 2
    assert all("negative_strategy" not in row["extra_info"] for row in records)
    for row in records:
        assert row["prompt"][1]["content"].count("<image>") == len(row["images"])


def test_manifest_resolves_relative_paths_from_manifest_directory(tmp_path):
    import json
    from docrlvr.build import read_manifest

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    image_path = images_dir / "page.png"
    Image.new("RGB", (10, 10), "white").save(image_path)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"doc_id": "relative", "page_paths": ["images/page.png"]}) + "\n",
        encoding="utf-8",
    )
    rows = read_manifest(manifest)
    assert rows[0]["page_paths"] == [str(image_path.resolve())]


def test_vpl_sampling_schedule_uses_paper_ratios_without_serializing_labels():
    import random

    from docrlvr.config import DocRLVRConfig

    answerable, negative_strategies = _make_vpl_sampling_schedule(10, DocRLVRConfig(), random.Random(7))
    assert sum(answerable) == 8
    assert sorted(negative_strategies) == ["cross_document", "source_removal"]
