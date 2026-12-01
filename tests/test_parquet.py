import json

import pytest

from docrlvr.build import write_parquet


pyarrow = pytest.importorskip("pyarrow")


def test_parquet_roundtrip_preserves_verl_multimodal_columns(tmp_path):
    image_paths = [tmp_path / "page_1.png", tmp_path / "page_2.png"]
    for image_path in image_paths:
        image_path.write_bytes(b"placeholder-image-bytes")
    records = [
        {
            "data_source": "docrlvr_gpr",
            "prompt": [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "[Image 1]: <image>\n[Image 2]: <image>"},
            ],
            "images": [str(image_paths[0]), str(image_paths[1])],
            "reward_model": {
                "ground_truth": json.dumps({"task": "gpr", "order": [1, 2]})
            },
            "extra_info": {"episode_id": "gpr_000000", "document_id": "doc-a", "num_pages": 2},
        }
    ]
    output_path = tmp_path / "train.parquet"
    write_parquet(records, output_path)

    import pyarrow.parquet as pq

    table = pq.read_table(output_path)
    row = table.to_pylist()[0]
    from scripts.check_training_plan import validate_verl_parquet
    assert validate_verl_parquet(output_path) == (1, 2)
    assert row["data_source"] == "docrlvr_gpr"
    assert row["images"] == [str(image_paths[0]), str(image_paths[1])]
    assert row["prompt"][1]["content"] == "[Image 1]: <image>\n[Image 2]: <image>"
    assert json.loads(row["reward_model"]["ground_truth"])["order"] == [1, 2]
