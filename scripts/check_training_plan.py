#!/usr/bin/env python3
"""Check whether a Parquet dataset can complete the configured LR warmup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docrlvr.training_plan import estimate_training_plan


def validate_verl_parquet(parquet_path: Path) -> tuple[int, int]:
    """Validate the nested verl schema, image placeholder order, files and targets."""
    import pyarrow.parquet as pq

    required_columns = {"data_source", "prompt", "images", "reward_model", "extra_info"}
    schema = pq.read_schema(parquet_path)
    missing = required_columns - set(schema.names)
    if missing:
        raise ValueError(f"Parquet is missing required verl columns: {sorted(missing)}")

    table = pq.read_table(parquet_path, columns=sorted(required_columns))
    rows = table.to_pylist()
    if not rows:
        raise ValueError("Parquet contains zero rows")

    total_images = 0
    forbidden_extra_info_keys = {
        "displayed_original_indices_zero_based",
        "source_page_index_zero_based",
        "source_box_xyxy_pixels",
        "source_box_normalized_0_1000",
        "mismatch_document_id",
        "negative_strategy",
    }
    for row_index, row in enumerate(rows):
        data_source = row["data_source"]
        if data_source not in {"docrlvr_gpr", "docrlvr_vpl"}:
            raise ValueError(f"Row {row_index}: unsupported data_source {data_source!r}")
        task = data_source.removeprefix("docrlvr_")

        prompt = row["prompt"]
        images = row["images"]
        if not isinstance(prompt, list) or len(prompt) != 2 or not isinstance(images, list):
            raise ValueError(f"Row {row_index}: prompt must contain system/user messages and images must be a list")
        if [message.get("role") for message in prompt if isinstance(message, dict)] != ["system", "user"]:
            raise ValueError(f"Row {row_index}: expected system then user prompt messages")
        placeholder_count = 0
        for message in prompt:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise ValueError(f"Row {row_index}: prompt messages must have string content")
            placeholder_count += message["content"].count("<image>")
        if placeholder_count != len(images):
            raise ValueError(
                f"Row {row_index}: {placeholder_count} <image> placeholders but {len(images)} image paths"
            )
        for image_path in images:
            if not isinstance(image_path, str) or not Path(image_path).is_file():
                raise FileNotFoundError(f"Row {row_index}: image path is missing or invalid: {image_path!r}")
        total_images += len(images)

        reward_model = row["reward_model"]
        if not isinstance(reward_model, dict) or not isinstance(reward_model.get("ground_truth"), str):
            raise ValueError(f"Row {row_index}: reward_model.ground_truth must be a JSON string")
        try:
            ground_truth = json.loads(reward_model["ground_truth"])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Row {row_index}: malformed ground-truth JSON") from exc
        if not isinstance(ground_truth, dict) or ground_truth.get("task") != task:
            raise ValueError(f"Row {row_index}: data_source and ground-truth task do not match")

        extra_info = row["extra_info"] or {}
        if not isinstance(extra_info, dict):
            raise ValueError(f"Row {row_index}: extra_info must be a struct/object")
        leaked = forbidden_extra_info_keys.intersection(extra_info)
        if leaked:
            raise ValueError(f"Row {row_index}: gold labels must not be duplicated in extra_info: {sorted(leaked)}")
        if not isinstance(extra_info.get("episode_id"), str) or not isinstance(extra_info.get("document_id"), str):
            raise ValueError(f"Row {row_index}: extra_info must include episode_id and document_id")

        if task == "gpr":
            if extra_info.get("num_pages") != len(images):
                raise ValueError(f"Row {row_index}: GPR num_pages does not match image payload count")
            order = ground_truth.get("order")
            if not isinstance(order, list) or len(order) < 2 or len(order) != len(images) or any(type(x) is not int for x in order):
                raise ValueError(f"Row {row_index}: invalid GPR order target")
            if sorted(order) != list(range(1, len(order) + 1)):
                raise ValueError(f"Row {row_index}: GPR target is not a visible-ID permutation")
        else:
            num_visible_pages = extra_info.get("num_visible_pages")
            if type(num_visible_pages) is not int or num_visible_pages < 1 or len(images) != num_visible_pages + 1:
                raise ValueError(f"Row {row_index}: VPL page count must match page images plus one query crop")
            if type(ground_truth.get("answerable")) is not bool:
                raise ValueError(f"Row {row_index}: invalid VPL answerable target")
            if not {"page_id", "bbox"}.issubset(ground_truth):
                raise ValueError(f"Row {row_index}: VPL target misses page_id/bbox")
            if not ground_truth["answerable"] and (ground_truth["page_id"] is not None or ground_truth["bbox"] is not None):
                raise ValueError(f"Row {row_index}: negative VPL target must use null page_id and bbox")
            if ground_truth["answerable"]:
                page_id, bbox = ground_truth["page_id"], ground_truth["bbox"]
                if not isinstance(page_id, str) or not page_id or not isinstance(bbox, list) or len(bbox) != 4:
                    raise ValueError(f"Row {row_index}: positive VPL target requires page_id and four-coordinate bbox")
                if not page_id.startswith("Image ") or not page_id.removeprefix("Image ").isdigit():
                    raise ValueError(f"Row {row_index}: VPL page_id must use the visible Image N identifier")
                if not 1 <= int(page_id.removeprefix("Image ")) <= num_visible_pages:
                    raise ValueError(f"Row {row_index}: VPL page_id is outside the visible document")
                if any(type(value) is not int or not 0 <= value <= 1000 for value in bbox):
                    raise ValueError(f"Row {row_index}: VPL bbox coordinates must be integers in [0,1000]")
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    raise ValueError(f"Row {row_index}: VPL target bbox must have positive area")

    return len(rows), total_images


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--allow-short-warmup", action="store_true")
    args = parser.parse_args()

    parquet_path = Path(args.parquet)
    if not parquet_path.is_file():
        parser.error(f"Parquet file does not exist: {parquet_path}")
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("ERROR: pyarrow is required to inspect Parquet row count. Install project dependencies.", file=sys.stderr)
        return 2

    num_rows, total_images = validate_verl_parquet(parquet_path)
    plan = estimate_training_plan(num_rows, args.batch_size, args.epochs, args.warmup_steps)
    print(f"Parquet schema and image paths: OK ({num_rows} rows, {total_images} images)")
    print(f"Parquet rows:                 {plan.num_rows}")
    print(f"Global prompt batch size:     {plan.batch_size}")
    print(f"Epochs:                       {plan.epochs}")
    print(f"Full optimizer updates/epoch:{plan.updates_per_epoch:>8}")
    print(f"Estimated total updates:      {plan.total_updates}")
    print(f"Configured warmup steps:      {plan.warmup_steps}")
    print(f"Warmup completed:             {plan.warmup_completed}")
    print(f"Approx. final LR / peak LR:   {plan.peak_lr_fraction_at_end:.4f}")

    if not plan.warmup_completed:
        message = (
            "The configured 200-step linear warmup cannot finish within this run. "
            "For 2,000 rows, batch 32 and one epoch, verl performs 62 full updates; "
            "the final LR is only about 31% of the configured peak. The paper does "
            "not specify episodes per document, so this code will not invent them."
        )
        if not args.allow_short_warmup:
            print(f"ERROR: {message}", file=sys.stderr)
            print("Set ALLOW_SHORT_WARMUP=1 only for an explicitly accepted exploratory run.", file=sys.stderr)
            return 3
        print(f"WARNING: {message}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
