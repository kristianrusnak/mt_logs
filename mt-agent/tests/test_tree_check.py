import json
from pathlib import Path

import pytest

from eval import make_splits, tree_check
from mt_agent import cli
from mt_agent.schemas.models import Verdict


def is_gold_abnormal(window_id):
    return int(window_id.removeprefix("id-")) >= 100  # conftest: id-0..39 normal, id-100.. abnormal


WRONG = {"id-10", "id-11", "id-100"}  # the fake flips these: two normal windows flagged, one abnormal one missed


def evaluate_fake(window):
    flagged = is_gold_abnormal(window.id) != (window.id in WRONG)
    return Verdict(classification="abnormal" if flagged else "normal", explanation=f"judged {window.id}, with enough words to be no stub at all.")


def summarize_fake(children):
    abnormal = any(c.abnormal_count for c in children)
    return Verdict(classification="abnormal" if abnormal else "normal", explanation="A parent explanation that is long enough to be no stub, and ends properly.")


@pytest.fixture
def built(config_file, tmp_path):
    make_splits.run(["--config", str(config_file)])
    store = f"sqlite:///{tmp_path / 'trees.db'}"
    return config_file, store


def report_windows(config_file):
    """Ids of the windows the tree was built over (the dev split, which is what `evaluate` reads by default)."""
    from mt_agent.config import load_config
    from mt_agent.sources.dataset_replay import DatasetReplaySource

    cfg = load_config(config_file)
    source = DatasetReplaySource(cfg.eval.dataset_path("bgl"), "bgl", split="dev", splits_dir=Path(cfg.eval.splits_dir))
    return [w.id for w in source.windows()]


def build(built, scope, summarize=summarize_fake):
    config_file, store = built
    cli.main(["evaluate", "--source", "bgl", "--config", str(config_file), "--store", store, "--scope", scope, "--fan-in", "3"],
             evaluate=evaluate_fake, summarize=summarize)


def test_report_matches_the_gold_labels(built, tmp_path, capsys):
    config_file, store = built
    build(built, "all")
    capsys.readouterr()
    out = tmp_path / "out" / "report.json"
    report = tree_check.run(["--config", str(config_file), "--store", store, "--out", str(out)])
    assert json.loads(out.read_text()) == report
    assert report["windows"] > 0 and report["dataset"] == "bgl" and report["scope"] == "all" and report["fan_in"] == 3
    conf = report["leaf"]["confusion"]
    assert conf["tp"] + conf["fp"] + conf["fn"] + conf["tn"] == report["windows"]
    dev = [w for w in report_windows(config_file)]
    assert conf["fp"] == sum(1 for w in dev if w in WRONG and not is_gold_abnormal(w))
    assert conf["fn"] == sum(1 for w in dev if w in WRONG and is_gold_abnormal(w))
    assert report["top"]["gold_abnormal"] == conf["tp"] + conf["fn"]
    assert report["top"]["abnormal_count"] == conf["tp"] + conf["fp"]
    assert (report["rule_contradictions"], report["count_mismatches"], report["stub_parents"]) == ([], [], [])
    assert "check bgl all fan_in=3" in capsys.readouterr().out


def test_a_parent_that_ignores_its_children_is_reported(built):
    config_file, store = built
    build(built, "all", summarize=lambda children: Verdict(classification="normal", explanation="Everything is fine here, nothing to report at all."))
    report = tree_check.run(["--config", str(config_file), "--store", store])
    assert report["rule_contradictions"]  # normal parents above abnormal leaves


def test_stub_parents_are_reported(built):
    config_file, store = built
    build(built, "all", summarize=lambda children: Verdict(classification="normal", explanation="short"))
    assert tree_check.run(["--config", str(config_file), "--store", store])["stub_parents"]


def test_no_tree_is_a_clean_error(built):
    config_file, store = built
    with pytest.raises(SystemExit, match="no stored trees"):
        tree_check.run(["--config", str(config_file), "--store", store])


def make_parent(explanation, normal, abnormal):
    from mt_agent.schemas.models import TreeNode
    return TreeNode(id="p", level=1, verdict=Verdict(classification="abnormal", explanation=explanation), normal_count=normal, abnormal_count=abnormal)


@pytest.mark.parametrize("text,normal,abnormal,expected", [
    ("The run shows faults across all 100 sequences, including machine checks.", 51, 49, True),
    ("Faults spanning all 1,000 BGL log sequences of the run.", 488, 512, True),
    ("Faults across all 300 sequences.", 148, 152, True),
    ("49 of 100 sequences are abnormal, mostly machine checks.", 51, 49, False),
    ("All 100 sequences are abnormal.", 0, 100, False),  # true when no sequence is normal
    ("Child 1 has all 5 sequences abnormal.", 51, 49, False),  # a number that is not the node's whole count
])
def test_overclaims(text, normal, abnormal, expected):
    assert tree_check.overclaims(make_parent(text, normal, abnormal)) is expected
