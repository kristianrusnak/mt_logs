import json

import pytest

from mt_agent.config import load_config
from mt_agent.reference import ReferenceIndex, profile_window
from mt_agent.reference.build import build_index, in_reference, iter_records
from mt_agent.schemas.models import Window
from mt_agent.sources.dataset_replay import raw_line_label
from mt_agent.tools.template_stats import template_stats


def rec(window_id, label, pairs):
    """pairs: (raw line, template)."""
    return {
        "input": [t for _, t in pairs],
        "classification": label,
        "explanation": "",
        "metadata": {"identity": {"id": window_id}, "raw_content": {"raw_log_sequence": [r for r, _ in pairs]}},
    }


NORMAL, ABNORMAL = "- 1 a line", "KERNDTLB 1 a line"


def bgl_pool():
    return [
        rec("n1", "normal", [(NORMAL, "routine")] * 3 + [(NORMAL, "other")]),
        rec("n2", "normal", [(NORMAL, "routine")]),
        rec("a1", "abnormal", [(NORMAL, "routine"), (ABNORMAL, "fault")]),
    ]


def build(records, dataset="bgl", excluded=(), fraction=1.0):
    return build_index(dataset, records, set(excluded), fraction, seed=0)


def test_streaming_reader_matches_json_load(tmp_path):
    records = bgl_pool()
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(records, indent=2))
    assert list(iter_records(path)) == records


def test_streaming_reader_rejects_other_layouts(tmp_path):
    path = tmp_path / "pool.json"
    path.write_text(json.dumps(bgl_pool()))
    with pytest.raises(ValueError):
        list(iter_records(path))


def test_reference_membership_is_stable_and_close_to_fraction():
    ids = [f"id-{i}" for i in range(4000)]
    picked = [i for i in ids if in_reference(i, 0.7, 0)]
    assert picked == [i for i in ids if in_reference(i, 0.7, 0)]
    assert 0.66 < len(picked) / len(ids) < 0.74
    assert all(in_reference(i, 1.0, 0) for i in ids)


def test_raw_line_label():
    assert raw_line_label("bgl", "- 1 x") == "normal"
    assert raw_line_label("thunderbird", "EXT_FS 1 x") == "abnormal"
    assert raw_line_label("hdfs", "081110 x") is None


def test_bgl_counts_use_each_lines_own_tag():
    index = build(bgl_pool())
    assert index.windows == {"normal": 2, "abnormal": 1}
    assert index.lines == {"normal": 6, "abnormal": 1}  # the routine line inside the abnormal window stays normal
    assert index.templates["routine"]["lines"] == [5, 0]
    assert index.templates["routine"]["windows"] == [2, 1]
    assert index.templates["fault"]["lines"] == [0, 1]


def test_hdfs_counts_use_the_block_label():
    pool = [rec("b1", "normal", [("081110 a", "x")]), rec("b2", "anomaly", [("081110 a", "x"), ("081110 b", "y")])]
    index = build(pool, dataset="hdfs")
    assert index.lines == {"normal": 1, "abnormal": 2}
    assert index.templates["x"]["lines"] == [1, 1]
    assert "block" in index.line_basis or "window" in index.line_basis


def test_used_ids_and_reserved_windows_are_not_counted():
    index = build(bgl_pool(), excluded={"a1"})
    assert index.windows == {"normal": 2, "abnormal": 0}
    assert index.data["pool"]["used_or_eval"] == {"normal": 0, "abnormal": 1}
    assert "fault" not in index.templates

    reserved = build(bgl_pool(), fraction=0.0001)
    assert sum(reserved.windows.values()) == 0
    assert sum(reserved.data["pool"]["reserved"].values()) == 3


def test_length_mismatch_is_an_error():
    bad = rec("x", "normal", [(NORMAL, "a")])
    bad["input"].append("b")
    with pytest.raises(ValueError):
        build([bad])


def window(raw, templates):
    return Window(id="w", dataset="bgl", raw_lines=raw, templates=templates)


def test_profile_groups_lines_by_template_and_reports_both_labels():
    index = build(bgl_pool())
    w = window(["r"] * 5, ["routine", "routine", "other", "routine", "fault"])
    profile = profile_window(index, w)
    by_template = {e["template"]: e for e in profile["templates"]}
    assert profile["reference"]["windows"] == {"normal": 2, "abnormal": 1}
    assert by_template["routine"]["lines"] == "1-2,4" and by_template["routine"]["count"] == 3
    routine = by_template["routine"]
    assert routine["normal"]["lines"] == 5 and routine["normal"]["windows"] == 2
    assert routine["normal"]["line_rate"] == pytest.approx(5 / 6, abs=1e-3)
    assert routine["abnormal"]["line_rate"] == 0
    # only n1 (3 occurrences) of the two normal windows with "routine" has at least 3
    assert routine["normal"]["windows_with_count_ge"] == 0.5
    assert by_template["fault"]["abnormal"]["lines"] == 1 and by_template["fault"]["normal"]["lines"] == 0


def test_profile_marks_unseen_templates_and_can_filter_lines():
    index = build(bgl_pool())
    w = window(["r"] * 3, ["routine", "brand new", "fault"])
    all_entries = profile_window(index, w)["templates"]
    unseen = next(e for e in all_entries if e["template"] == "brand new")
    assert unseen["seen_in_reference"] is False and "normal" not in unseen
    only = profile_window(index, w, lines=[3])["templates"]
    assert [e["template"] for e in only] == ["fault"]
    with pytest.raises(ValueError):
        profile_window(index, w, lines=[4])


def test_profile_needs_templates():
    with pytest.raises(ValueError):
        profile_window(build(bgl_pool()), Window(id="w", dataset="bgl", raw_lines=["r"]))


def test_index_round_trips_through_json(tmp_path):
    index = build(bgl_pool())
    index.save(tmp_path / "bgl.json")
    loaded = ReferenceIndex.load(tmp_path / "bgl.json")
    w = window(["r", "r"], ["routine", "fault"])
    assert profile_window(loaded, w) == profile_window(index, w)
    with pytest.raises(FileNotFoundError):
        ReferenceIndex.load(tmp_path / "missing.json")


def test_tool_wraps_the_profile():
    index = build(bgl_pool())
    w = window(["r"], ["fault"])
    assert template_stats(w, index) == profile_window(index, w)


def test_default_config_has_reference_pools():
    cfg = load_config().reference
    assert set(cfg.datasets) == {"bgl", "thunderbird", "hdfs"} and 0 < cfg.fraction <= 1
