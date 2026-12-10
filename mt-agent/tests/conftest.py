import json
from pathlib import Path

import pytest
import yaml


def make_record(i: int, label: str, dataset: str = "bgl") -> dict:
    prefix = "-" if label == "normal" else "KERNDTLB"
    return {
        "input": [f"template {i}"],
        "classification": label,
        "explanation": "x",
        "metadata": {
            "identity": {"id": f"id-{i}", "system_component": dataset},
            "raw_content": {
                "raw_log_sequence": [f"{prefix} 111 2005.06.27 R1 line {i}-{k}\n" for k in range(3)],
                "start_timestamp": None,
                "end_timestamp": None,
            },
        },
    }


@pytest.fixture
def pool_file(tmp_path: Path) -> Path:
    records = [make_record(i, "normal") for i in range(40)] + [make_record(100 + i, "abnormal") for i in range(20)]
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(records))
    return path


@pytest.fixture
def config_file(tmp_path: Path, pool_file: Path) -> Path:
    cfg = {
        "models": {"agent": "m", "summarizer": "m"},
        "summary": {"max_workers": 2},
        "eval": {
            "datasets": {"bgl": str(pool_file)},
            "splits_dir": str(tmp_path / "splits"),
            "results_dir": str(tmp_path / "runs"),
            "holdout_fraction": 0.25,
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path
