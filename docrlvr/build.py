"""Corpus preparation and verl-ready Parquet serialization."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
from PIL import Image

from .config import DocRLVRConfig
from .episodes import generate_gpr_episode, generate_vpl_episode
from .image_ops import load_pdf_pages, resize_page


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL records and resolve relative paths against the manifest dir."""
    manifest_path = Path(path).resolve()
    base_dir = manifest_path.parent
    records = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(record, dict) or "doc_id" not in record:
                raise ValueError(f"Manifest line {line_no} must be an object with doc_id")
            if ("pdf_path" in record) == ("page_paths" in record):
                raise ValueError(
                    f"Manifest line {line_no} must contain exactly one of pdf_path/page_paths"
                )
            if not isinstance(record["doc_id"], (str, int)) or not str(record["doc_id"]).strip():
                raise ValueError(f"Manifest line {line_no} has an invalid doc_id")

            if "pdf_path" in record:
                if not isinstance(record["pdf_path"], str) or not record["pdf_path"].strip():
                    raise ValueError(f"Manifest line {line_no}: pdf_path must be a non-empty string")
                pdf_path = Path(record["pdf_path"]).expanduser()
                if not pdf_path.is_absolute():
                    pdf_path = base_dir / pdf_path
                if not pdf_path.is_file():
                    raise FileNotFoundError(f"Manifest line {line_no}: PDF not found: {pdf_path}")
                record["pdf_path"] = str(pdf_path.resolve())
            else:
                if (
                    not isinstance(record["page_paths"], list)
                    or not record["page_paths"]
                    or any(not isinstance(x, str) or not x.strip() for x in record["page_paths"])
                ):
                    raise ValueError(f"Manifest line {line_no}: page_paths must be a non-empty list of paths")
                resolved_paths = []
                for image_path in record["page_paths"]:
                    candidate = Path(image_path).expanduser()
                    if not candidate.is_absolute():
                        candidate = base_dir / candidate
                    if not candidate.is_file():
                        raise FileNotFoundError(f"Manifest line {line_no}: page image not found: {candidate}")
                    resolved_paths.append(str(candidate.resolve()))
                record["page_paths"] = resolved_paths
            records.append(record)

    if not records:
        raise ValueError("Manifest is empty")
    ids = [str(x["doc_id"]) for x in records]
    if len(ids) != len(set(ids)):
        raise ValueError("doc_id values must be unique")
    return records


def _safe_name(value: str) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    readable = "".join(c if c.isalnum() or c in "-_" else "_" for c in value)[:40]
    return f"{readable or 'doc'}_{digest}"


def prepare_manifest_pages(
    records: list[dict[str, Any]],
    cache_dir: str | Path,
    config: DocRLVRConfig,
) -> dict[str, list[str]]:
    """Render PDFs (or load supplied images), resize pages, and cache PNGs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared: dict[str, list[str]] = {}

    for record in records:
        doc_id = str(record["doc_id"])
        doc_dir = cache_dir / _safe_name(doc_id)
        doc_dir.mkdir(parents=True, exist_ok=True)
        if "pdf_path" in record:
            raw_pages = load_pdf_pages(record["pdf_path"], dpi=config.pdf.render_dpi)
        else:
            if not 2 <= len(record["page_paths"]) <= 15:
                raise ValueError(
                    f"Document {doc_id!r} has {len(record['page_paths'])} pages; paper's main corpus retains 2-15 pages"
                )
            raw_pages = []
            for image_path in record["page_paths"]:
                with Image.open(image_path) as image:
                    raw_pages.append(image.convert("RGB"))
        pages = [resize_page(page, max_side=config.page.max_side) for page in raw_pages]
        if not (2 <= len(pages) <= 15):
            raise ValueError(
                f"Document {doc_id!r} has {len(pages)} pages; paper's main corpus retains 2-15 pages"
            )
        page_paths = []
        for page_idx, page in enumerate(pages, start=1):
            output_path = doc_dir / f"page_{page_idx:04d}.png"
            page.save(output_path, format="PNG")
            page_paths.append(str(output_path.resolve()))
        prepared[doc_id] = page_paths
    return prepared


def _load_cached(paths: list[str]) -> list[Image.Image]:
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def _save_episode_images(
    episode_images: list[Image.Image],
    image_dir: Path,
    episode_id: str,
) -> list[str]:
    image_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, image in enumerate(episode_images, start=1):
        path = image_dir / f"{episode_id}_image_{index:03d}.png"
        image.convert("RGB").save(path, format="PNG")
        paths.append(str(path.resolve()))
    return paths


def _make_vpl_sampling_schedule(
    num_documents: int,
    config: DocRLVRConfig,
    rng: random.Random,
) -> tuple[list[bool], list[str]]:
    """Create the builder's dataset-level 8:2 and 1:1 stratified schedules.

    Exact stratification is an implementation choice: the paper reports the
    ratios but does not specify whether it used stratification or Bernoulli draws.
    """
    if num_documents <= 0:
        raise ValueError("num_documents must be positive")
    n_positive = int(round(num_documents * config.episode.answerable_probability))
    n_positive = max(0, min(num_documents, n_positive))
    n_negative = num_documents - n_positive
    answerable_schedule = [True] * n_positive + [False] * n_negative
    rng.shuffle(answerable_schedule)

    n_source_removal = int(round(n_negative * config.episode.source_removal_probability_within_negative))
    n_source_removal = max(0, min(n_negative, n_source_removal))
    negative_strategy_schedule = (
        ["source_removal"] * n_source_removal
        + ["cross_document"] * (n_negative - n_source_removal)
    )
    rng.shuffle(negative_strategy_schedule)
    return answerable_schedule, negative_strategy_schedule


def build_records(
    prepared: dict[str, list[str]],
    task: str,
    output_dir: str | Path,
    config: Optional[DocRLVRConfig] = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create one self-supervised episode per source document.

    The paper states 2k training documents and one training epoch, but does not
    specify whether multiple episodes are sampled per document. This builder
    uses one episode/document as a transparent baseline; change the sampling
    policy only as a separately recorded reproduction choice.
    """
    if task not in {"gpr", "vpl"}:
        raise ValueError("task must be 'gpr' or 'vpl'")
    config = config or DocRLVRConfig()
    rng = random.Random(seed)
    output_dir = Path(output_dir)
    image_dir = output_dir / "episode_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    doc_ids = list(prepared.keys())
    if not doc_ids:
        raise ValueError("No prepared documents were supplied")
    for doc_id, paths in prepared.items():
        if not (2 <= len(paths) <= 15):
            raise ValueError(f"Document {doc_id!r} has {len(paths)} pages; expected 2-15")
        missing = [path for path in paths if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"Document {doc_id!r} has missing cached page(s): {missing[:3]}")

    # Match the paper's 8:2 VPL answerable/unanswerable ratio at dataset level
    # (rather than relying on Bernoulli sampling noise). For the negative subset,
    # distribute the two strategies as evenly as possible.
    vpl_answerability_schedule: list[bool] = []
    vpl_negative_strategy_schedule: list[str] = []
    if task == "vpl":
        vpl_answerability_schedule, vpl_negative_strategy_schedule = _make_vpl_sampling_schedule(
            len(doc_ids), config, rng
        )

    negative_strategy_index = 0
    # For VPL cross-document negatives, load documents lazily for each episode.
    for episode_index, doc_id in enumerate(doc_ids):
        pages = _load_cached(prepared[doc_id])
        if task == "gpr":
            episode = generate_gpr_episode(
                pages,
                rng=rng,
                page_config=config.page,
            )
        else:
            # Build a mapping of other document page images only when needed.
            other_ids = [candidate for candidate in doc_ids if candidate != doc_id]
            other_docs = None
            if other_ids:
                # Pass cached paths rather than loading the entire corpus into RAM.
                # The episode generator loads only the selected mismatch document.
                other_docs = {candidate: prepared[candidate] for candidate in other_ids}
            force_answerable = vpl_answerability_schedule[episode_index]
            force_strategy = None
            if not force_answerable:
                force_strategy = vpl_negative_strategy_schedule[negative_strategy_index]
                negative_strategy_index += 1
            episode = generate_vpl_episode(
                document_id=doc_id,
                pages=pages,
                other_documents=other_docs,
                rng=rng,
                crop_config=config.crop,
                augmentation_config=config.augmentation,
                episode_config=config.episode,
                page_config=config.page,
                force_answerable=force_answerable,
                force_negative_strategy=force_strategy,
            )

        episode_id = f"{task}_{episode_index:06d}"
        image_paths = _save_episode_images(episode.images, image_dir, episode_id)
        placeholder_count = sum(
            message.get("content", "").count("<image>")
            for message in episode.prompt
            if isinstance(message.get("content"), str)
        )
        if placeholder_count != len(image_paths):
            raise RuntimeError(
                f"Episode {episode_id} has {placeholder_count} image placeholder(s) "
                f"but {len(image_paths)} image payload(s)"
            )
        record = {
            "data_source": f"docrlvr_{task}",
            "prompt": episode.prompt,
            "images": image_paths,
            "reward_model": {
                "ground_truth": json.dumps(episode.ground_truth, ensure_ascii=False)
            },
            "extra_info": {
                "episode_id": episode_id,
                "document_id": str(doc_id),
                **episode.extra_info,
            },
        }
        records.append(record)
    return records


def write_parquet(records: Iterable[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(list(records))
    if dataframe.empty:
        raise ValueError("Refusing to write an empty dataset")
    try:
        dataframe.to_parquet(output_path, index=False, engine="pyarrow")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Parquet writer did not create a non-empty file: {output_path}")
    except ImportError as exc:
        raise RuntimeError(
            "Parquet export requires pyarrow. Install the project dependencies with "
            "`pip install -e .` or run `pip install pyarrow`."
        ) from exc


def load_config(path: Optional[str | Path]) -> DocRLVRConfig:
    """Load optional YAML overrides while keeping dataclass defaults explicit."""
    if path is None:
        return DocRLVRConfig()
    import yaml

    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Episode config root must be a mapping")
    from dataclasses import fields
    from .config import (
        PageConfig,
        CropConfig,
        AugmentationConfig,
        EpisodeConfig,
        PdfConfig,
    )

    allowed = {
        "page": PageConfig,
        "crop": CropConfig,
        "augmentation": AugmentationConfig,
        "episode": EpisodeConfig,
        "pdf": PdfConfig,
    }
    unknown_sections = set(raw) - set(allowed)
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")
    kwargs = {}
    for section, cls in allowed.items():
        values = raw.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"Config section {section!r} must be a mapping")
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(values) - valid_fields
        if unknown:
            raise ValueError(f"Unknown {section} config keys: {sorted(unknown)}")
        kwargs[section] = cls(**values)
    return DocRLVRConfig(**kwargs)
