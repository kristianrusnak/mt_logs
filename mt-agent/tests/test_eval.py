import json

import pytest

from eval import accuracy, make_splits
from mt_agent.agent.graph import VerdictParseError
from mt_agent.schemas.models import Verdict
from mt_agent.sources.dataset_replay import DatasetReplaySource


def rows(pairs):
    return [{"gold": g, "predicted": p} for g, p in pairs]


def test_metrics():
    m = accuracy.compute_metrics(rows([
        ("abnormal", "abnormal"), ("abnormal", "normal"), ("abnormal", None),
        ("normal", "normal"), ("normal", "abnormal"), ("normal", "normal"),
    ]))
    assert m["accuracy"] == pytest.approx(3 / 6)
    assert m["abnormal_recall"] == pytest.approx(1 / 3)
    assert m["abnormal_precision"] == pytest.approx(1 / 2)
    assert m["parse_failures"] == 1
    assert m["confusion"]["abnormal"] == {"abnormal": 1, "normal": 1, "none": 1}


def test_sample_is_class_proportional_and_extendable(pool_file):
    samples = DatasetReplaySource(pool_file, "bgl").load_pool()  # 40 normal / 20 abnormal
    s30 = accuracy.sample_windows(samples, 30, None, seed=0)
    assert sum(s.gold == "abnormal" for s in s30) == 10 and len(s30) == 30
    s45 = accuracy.sample_windows(samples, 45, None, seed=0)
    assert {s.window.id for s in s30} <= {s.window.id for s in s45}


def test_sample_abnormal_ratio(pool_file):
    samples = DatasetReplaySource(pool_file, "bgl").load_pool()
    s = accuracy.sample_windows(samples, None, 0.2, seed=0)  # keep all 40 normal -> 10 abnormal
    assert sum(x.gold == "abnormal" for x in s) == 10 and len(s) == 50


def test_holdout_needs_final(config_file):
    with pytest.raises(SystemExit):
        accuracy.run(["--dataset", "bgl", "--split", "holdout", "--config", str(config_file)])


def test_end_to_end_with_fake_agent_and_cache(config_file):
    make_splits.run(["--config", str(config_file)])
    calls = []

    def fake(window):
        calls.append(window.id)
        assert not any(l.startswith(("-", "KERNDTLB")) for l in window.raw_lines)
        if window.id == "id-0":
            raise VerdictParseError("bad")
        return Verdict(classification="abnormal" if window.id.startswith("id-1") else "normal", explanation="e")

    args = ["--dataset", "bgl", "--split", "dev", "--n", "20", "--config", str(config_file)]
    m1 = accuracy.run(args, evaluate=fake)
    assert m1["n"] == 20 and m1["cached"] == 0
    n_calls = len(calls)
    m2 = accuracy.run(args, evaluate=fake)
    assert len(calls) == n_calls and m2["cached"] == 20  # second run is served from the cache
    assert m2["accuracy"] == m1["accuracy"]


def test_api_errors_are_excluded_not_cached(config_file):
    make_splits.run(["--config", str(config_file)])

    def flaky(window):
        raise ConnectionError("down")

    m = accuracy.run(["--dataset", "bgl", "--n", "10", "--config", str(config_file)], evaluate=flaky)
    assert m["n"] == 0 and m["api_errors"] == 10


def test_cache_key_follows_version_and_model_but_not_the_default_alias(config_file):
    from mt_agent.agent.prompts import DEFAULT_VERSION
    from mt_agent.config import load_config

    def key(version, model="m"):
        config = load_config(config_file)
        config.agent.prompt_version, config.models.agent = version, model
        return accuracy.cache_key(config)

    assert key("default") == key(DEFAULT_VERSION)
    assert key("classify-v0") != key(DEFAULT_VERSION)
    assert key("default", "other") != key("default")


def test_cli_overrides_version_and_model_per_run(config_file, tmp_path):
    make_splits.run(["--config", str(config_file)])
    fake = lambda window: Verdict(classification="normal", explanation="e")  # noqa: E731
    base = ["--dataset", "bgl", "--n", "10", "--config", str(config_file)]
    accuracy.run(base + ["--prompt-version", "classify-v0", "--model", "model-a"], evaluate=fake)
    accuracy.run(base + ["--model", "model-b"], evaluate=fake)
    names = sorted(p.name for p in (tmp_path / "runs" / "runs").glob("*.jsonl"))
    assert any("classify-v0_model-a" in n for n in names) and any("classify-v0.2_model-b" in n for n in names)
    assert len(list((tmp_path / "runs" / "cache").glob("*.jsonl"))) == 2  # separate caches
    with pytest.raises(SystemExit):
        accuracy.run(base + ["--workers", "0"], evaluate=fake)
    with pytest.raises(ValueError, match="unknown prompt_version"):
        accuracy.run(base + ["--prompt-version", "nope"], evaluate=fake)


def test_workers_flag_sets_concurrency(config_file, monkeypatch):
    make_splits.run(["--config", str(config_file)])
    seen = []
    real = accuracy.evaluate_samples
    monkeypatch.setattr(accuracy, "evaluate_samples", lambda *a, **kw: seen.append(a[4]) or real(*a, **kw))
    fake = lambda window: Verdict(classification="normal", explanation="e")  # noqa: E731
    base = ["--dataset", "bgl", "--n", "10", "--config", str(config_file)]
    accuracy.run(base, evaluate=fake)
    accuracy.run(base + ["--workers", "5"], evaluate=fake)
    assert seen == [2, 5]  # config_file sets max_workers: 2


LONG = "This log sequence is %s because " + "x" * 80 + "."


def test_stated_verdict_and_stubs():
    assert accuracy.stated_verdict("This log sequence is Abnormal because a.") == "abnormal"
    assert accuracy.stated_verdict("The sequence is normal") is None and accuracy.stated_verdict(None) is None
    assert not accuracy.is_stub(LONG % "normal") and not accuracy.is_stub(None)
    assert accuracy.is_stub("placeholder") and accuracy.is_stub("This log sequence is normal because ...")
    assert accuracy.is_stub((LONG % "normal")[:-1] + " (")  # cut off mid-sentence


def test_cites_unseen_flags_notes_and_lookup_but_not_log_content():
    assert accuracy.cites_unseen("This log sequence is normal because the reference statistics show zero abnormal-side lines.")
    assert accuracy.cites_unseen("The dataset notes list this event as abnormal.") and accuracy.cites_unseen("It occurs in 22% of windows.")
    assert accuracy.cites_unseen("The template appears in 58 normal windows.")
    assert not accuracy.cites_unseen("This log sequence is abnormal because line 16 reports a DDR machine check register.")
    assert not accuracy.cites_unseen("Line 7 is a syslog-ng STATS message showing dropped 0.")  # a log word, not the lookup
    assert not accuracy.cites_unseen(None) and not accuracy.cites_unseen("")
    m = accuracy.compute_metrics([
        {"gold": "normal", "predicted": "normal", "explanation": "This log sequence is normal because the dataset notes say so."},
        {"gold": "normal", "predicted": "normal", "explanation": "This log sequence is normal because line 3 reports a corrected error."},
        {"gold": "normal", "predicted": None, "explanation": None},
    ])
    assert m["unseen_citations"] == 1


def test_metrics_report_contradictions_stubs_and_explanation_accuracy():
    def row(gold, predicted, explanation):
        return {"gold": gold, "predicted": predicted, "explanation": explanation}

    m = accuracy.compute_metrics([
        row("abnormal", "normal", LONG % "abnormal"),    # contradiction, explanation right
        row("normal", "normal", LONG % "abnormal"),      # contradiction, explanation wrong
        row("abnormal", "normal", "placeholder"),        # stub: no stated verdict, falls back to predicted
        row("normal", "normal", LONG % "normal"),
    ])
    assert m["accuracy"] == pytest.approx(2 / 4)
    assert m["contradictions"] == 2 and m["stubs"] == 1
    assert m["accuracy_by_explanation"] == pytest.approx(2 / 4)  # rows 1 and 4 right
    assert accuracy.compute_metrics(rows([("normal", "normal")]))["contradictions"] == 0  # rows without explanations


def test_retry_stubs_calls_again_only_for_stub_cache_entries(config_file):
    make_splits.run(["--config", str(config_file)])
    calls = []

    def fake(window):
        calls.append(window.id)
        return Verdict(classification="normal", explanation="placeholder" if len(calls) <= 3 else LONG % "normal")

    args = ["--dataset", "bgl", "--n", "10", "--config", str(config_file)]
    m1 = accuracy.run(args, evaluate=fake)
    assert len(calls) == 10 and m1["stubs"] == 3
    accuracy.run(args, evaluate=fake)
    assert len(calls) == 10  # plain rerun: stubs stay cached
    m3 = accuracy.run(args + ["--retry-stubs"], evaluate=fake)
    assert len(calls) == 13 and m3["stubs"] == 0  # only the 3 stub windows were called again
    m4 = accuracy.run(args, evaluate=fake)
    assert len(calls) == 13 and m4["stubs"] == 0 and m4["cached"] == 10  # the new rows won in the cache


def test_cache_key_of_a_tool_agent_also_follows_the_step_cap_and_the_index(config_file, tmp_path):
    from mt_agent.config import load_config

    def key(version, max_steps=5):
        config = load_config(config_file)
        config.agent.prompt_version, config.agent.max_steps = version, max_steps
        config.reference.index_dir = str(tmp_path)
        return accuracy.cache_key(config, "bgl")

    assert key("agent-v1.0", 5) != key("agent-v1.0", 3)
    before = key("agent-v1.0")
    (tmp_path / "bgl.json").write_text("{}")
    assert key("agent-v1.0") != before
    assert key("classify-v0.2", 5) == key("classify-v0.2", 3)  # single-call versions ignore both


def test_trace_of_a_tool_agent_is_recorded_in_the_run_rows(config_file, tmp_path):
    from mt_agent.agent.graph_v1 import TracedVerdict

    make_splits.run(["--config", str(config_file)])
    trace = {"tool_rounds": 1, "tool_calls": [{"name": "template_stats", "args": {}}], "format_errors": 0, "hit_step_cap": False}
    plain = Verdict(classification="normal", explanation="e")
    verdicts = iter([TracedVerdict(**plain.model_dump(), trace=trace)] + [plain] * 9)
    accuracy.run(["--dataset", "bgl", "--n", "10", "--workers", "1", "--config", str(config_file)], evaluate=lambda w: next(verdicts))
    (run_file,) = (tmp_path / "runs" / "runs").glob("*.jsonl")
    traced = [r for r in map(json.loads, run_file.read_text().splitlines()) if "trace" in r]
    assert len(traced) == 1 and traced[0]["trace"] == trace
