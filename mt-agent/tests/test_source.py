import pytest

from mt_agent.sources.dataset_replay import DatasetReplaySource, strip_label_column
from mt_agent.splits import build_assignments, write_manifest


def test_strip_label_column_bgl_and_thunderbird():
    assert strip_label_column("bgl", "- 1119 2005.06.27 R1 msg\n") == "1119 2005.06.27 R1 msg"
    assert strip_label_column("thunderbird", "KERNDTLB 1119 x") == "1119 x"


def test_hdfs_lines_untouched_except_newline():
    assert strip_label_column("hdfs", "081109 211942 INFO x\n") == "081109 211942 INFO x"


def test_pool_has_no_label_column_and_keeps_gold(pool_file):
    samples = DatasetReplaySource(pool_file, "bgl").load_pool()
    assert len(samples) == 60
    for s in samples:
        assert not any(l.startswith(("-", "KERNDTLB")) for l in s.window.raw_lines)
        assert s.gold in ("normal", "abnormal")
        assert s.window.id.startswith("id-")


def test_split_filter(pool_file, tmp_path):
    pool = [(s.window.id, s.gold) for s in DatasetReplaySource(pool_file, "bgl").load_pool()]
    write_manifest(tmp_path, "bgl", build_assignments(pool, {}, 0.25, 0), 0.25, 0)
    dev = list(DatasetReplaySource(pool_file, "bgl", "dev", tmp_path).records())
    holdout = list(DatasetReplaySource(pool_file, "bgl", "holdout", tmp_path).records())
    assert len(dev) == 45 and len(holdout) == 15
    assert not {s.window.id for s in dev} & {s.window.id for s in holdout}


def test_split_without_manifest_fails_loudly(pool_file, tmp_path):
    with pytest.raises(FileNotFoundError):
        list(DatasetReplaySource(pool_file, "bgl", "dev", tmp_path).records())
