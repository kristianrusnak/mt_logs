import dataclasses
import json
from types import SimpleNamespace

import pytest

from eval import judge

CRITERIA = ["a", "b"]


def row(i, gold, predicted):
    return {"window_id": f"w{i}", "dataset": "bgl", "gold": gold, "predicted": predicted, "explanation": f"e{i}"}


def test_select_rows_is_the_eval_sample():
    rows = [row(i, "abnormal" if i % 2 else "normal", "normal") for i in range(40)]
    chosen = judge.select_rows(rows, 10, 0)
    assert len(chosen) == 10 and sum(r["gold"] == "abnormal" for r in chosen) == 5
    assert chosen == judge.select_rows(rows, 10, 0)
    assert len(judge.select_rows(rows, None, 0)) == 40


def test_judge_items_caches_successes_and_retries_failures(tmp_path):
    cache = tmp_path / "cache.jsonl"
    items = {"k1": {"x": 1}, "k2": {"x": 2}}
    calls = []

    def flaky(item):
        calls.append(item["x"])
        if item["x"] == 2:
            raise TimeoutError("proxy down")
        return {"scores": {"a": True, "b": False}, "evidence": {"a": "ok", "b": "no"}, "scratchpad": ""}

    verdicts, errors = judge.judge_items(items, flaky, cache, workers=2)
    assert set(verdicts) == {"k1"} and set(errors) == {"k2"} and "TimeoutError" in errors["k2"]

    calls.clear()
    verdicts, errors = judge.judge_items(items, flaky, cache, workers=2)
    assert calls == [2]  # k1 came from the cache, only the failed one is asked again
    assert verdicts["k1"]["scores"] == {"a": True, "b": False}
    assert len(cache.read_text().splitlines()) == 1


def test_rates_use_only_scored_rows():
    results = [
        {"scores": {"a": True, "b": True}, "reference_scores": {"a": True, "b": False}},
        {"scores": {"a": True, "b": False}, "reference_scores": None},
        {"scores": None, "reference_scores": None},
    ]
    r = judge.rates(results, "scores", CRITERIA)
    assert r["n"] == 2 and r["all"] == 0.5 and r["a"] == 1.0 and r["b"] == 0.5
    assert judge.rates(results, "reference_scores", CRITERIA)["n"] == 1


def test_reference_scores_need_a_verified_check():
    rec = {"metadata": {"hallucination-check": {"verification_status": "verified", "criteria_scores": {"a": 1, "b": 0}}}}
    assert judge.reference_scores(rec, CRITERIA) == {"a": True, "b": False}
    rec["metadata"]["hallucination-check"]["verification_status"] = "judge_failed"
    assert judge.reference_scores(rec, CRITERIA) is None
    assert judge.reference_scores({"metadata": {}}, CRITERIA) is None


def test_build_item_swaps_in_the_explanation():
    seen = {}
    lib = SimpleNamespace(judge_view=lambda ds, rec: seen.update(ds=ds, rec=rec) or {"explanation": rec["explanation"]})
    record = {"classification": "normal", "explanation": "reference", "input": ["T <*>"],
              "metadata": {"raw_content": {"raw_log_sequence": ["- 1 2005 R1 RAS KERNEL INFO T 5"]}}}
    judge.build_item(lib, record, row(1, "normal", "abnormal"), "gold", "templates")
    assert seen["rec"]["explanation"] == "e1" and seen["rec"]["classification"] == "normal"
    judge.build_item(lib, record, row(1, "normal", "abnormal"), "predicted", "templates")
    assert seen["rec"]["classification"] == "abnormal" and record["explanation"] == "reference"


def test_build_item_raw_view_shows_the_lines_the_agent_saw():
    seen = {}
    lib = SimpleNamespace(judge_view=lambda ds, rec: seen.update(rec=rec) or {})
    record = {"classification": "normal", "explanation": "reference", "input": ["T <*>"],
              "metadata": {"raw_content": {"raw_log_sequence": ["- 1 2005 R1 RAS KERNEL INFO T 5", "KERNDTLB 2 2005 R2 RAS KERNEL FATAL x"]}}}
    judge.build_item(lib, record, row(1, "normal", "normal"), "gold", "raw")  # row() is a bgl row
    assert seen["rec"]["input"] == ["1 2005 R1 RAS KERNEL INFO T 5", "2 2005 R2 RAS KERNEL FATAL x"]  # label column stripped
    assert record["input"] == ["T <*>"]  # the pool record itself is not changed
    judge.build_item(lib, record, row(1, "normal", "normal"), "gold", "templates")
    assert seen["rec"]["input"] == ["T <*>"]


def test_tool_evidence_is_rebuilt_from_the_call_arguments(monkeypatch):
    monkeypatch.setattr(judge, "profile_window", lambda index, window, lines: {"lines": lines, "n": window})
    calls = [
        {"name": "template_stats", "args": {"lines": [1, 3]}},
        {"name": "template_stats", "args": {}},
        {"name": "template_stats", "args": {"lines": [99]}, "error": True},  # the agent got an error there, no output to show
        {"name": "submit_verdict", "args": {}},
    ]
    text = judge.tool_evidence("W", calls, index=None)
    assert 'lines [1, 3]:\n{"lines": [1, 3], "n": "W"}' in text and 'the whole sequence:\n{"lines": null, "n": "W"}' in text
    assert "99" not in text
    assert judge.tool_evidence("W", [], index=None) is None
    assert judge.tool_evidence("W", [{"name": "template_stats", "args": {}, "error": True}], index=None) is None


@dataclasses.dataclass(frozen=True)
class FakePrompt:
    system: str | None
    user: str


def fake_lib(user="A\n\n## EXPLANATION TO SCORE\nexpl\n\nScore now."):
    module = SimpleNamespace(build_prompt=lambda config, item: FakePrompt(None, user))
    return SimpleNamespace(judge_module=module)


def test_evidence_section_goes_before_the_explanation_and_only_when_there_is_evidence():
    lib = fake_lib()
    judge.install_evidence_prompt(lib)
    judge.install_evidence_prompt(lib)  # a second call does not wrap again
    plain = lib.judge_module.build_prompt(None, {})
    assert plain.user == "A\n\n## EXPLANATION TO SCORE\nexpl\n\nScore now."
    shown = lib.judge_module.build_prompt(None, {"tool_evidence": "STATS-JSON"}).user
    assert shown.count("## REFERENCE LOOKUP") == 1 and shown.count("STATS-JSON") == 1
    assert shown.index("STATS-JSON") < shown.index("## EXPLANATION TO SCORE") and shown.startswith("A\n\n## REFERENCE LOOKUP")
    assert judge.EVIDENCE_NOTE in shown and shown.endswith("expl\n\nScore now.")


def test_evidence_section_needs_its_anchor():
    lib = fake_lib(user="no explanation section here")
    judge.install_evidence_prompt(lib)
    with pytest.raises(RuntimeError, match="EXPLANATION TO SCORE"):
        lib.judge_module.build_prompt(None, {"tool_evidence": "x"})


def test_evidence_key_changes_with_the_output_and_is_neutral_without_it():
    assert judge.evidence_key(None) == "-"
    assert judge.evidence_key("a") != judge.evidence_key("b") and judge.evidence_key("a") == judge.evidence_key("a")
