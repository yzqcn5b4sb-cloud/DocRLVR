#!/usr/bin/env python3
"""Build a verl-ready DocRLVR Parquet dataset from an input JSONL manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docrlvr import __version__
from docrlvr.build import build_records, load_config, prepare_manifest_pages, read_manifest, write_parquet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="JSONL with doc_id + pdf_path or page_paths")
    parser.add_argument("--task", required=True, choices=["gpr", "vpl"])
    parser.add_argument("--cache-dir", required=True, help="Directory for resized source page PNGs")
    parser.add_argument("--output-dir", required=True, help="Directory for episode image files")
    parser.add_argument("--output-parquet", required=True)
    parser.add_argument("--config", default=None, help="Optional YAML overrides")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metadata-output", default=None, help="Optional build metadata JSON path")
    args = parser.parse_args()

    config = load_config(args.config)
    manifest = read_manifest(args.manifest)
    prepared = prepare_manifest_pages(manifest, args.cache_dir, config)
    records = build_records(prepared, args.task, args.output_dir, config, seed=args.seed)
    write_parquet(records, args.output_parquet)

    manifest_hash = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    metadata = {
        "docrlvr_code_version": __version__,
        "task": args.task,
        "seed": args.seed,
        "num_documents": len(prepared),
        "num_episodes": len(records),
        "episodes_per_document_policy": 1,
        "manifest_sha256": manifest_hash,
        "output_parquet": str(Path(args.output_parquet).resolve()),
        "config": asdict(config),
    }
    metadata_path = Path(args.metadata_output) if args.metadata_output else Path(args.output_dir) / "build_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Wrote {len(records)} {args.task.upper()} episodes to {args.output_parquet}")
    print(f"Build metadata: {metadata_path}")
    print("Remember: one episode per document is this builder's explicit sampling policy, not a stated paper detail.")


if __name__ == "__main__":
    main()
