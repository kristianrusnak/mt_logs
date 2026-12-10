import pytest

from eval import make_splits
from mt_agent import cli
from mt_agent.schemas.models import Verdict


class Fakes:
    def __init__(self):
        self.judged, self.summarized = [], []

    def evaluate(self, window):
        self.judged.append(window.id)
        return Verdict(classification="abnormal" if window.id.startswith("id-1") else "normal", explanation=f"judged {window.id}")

    def summarize(self, children):
        self.summarized.append(len(children))
        abnormal = any(c.abnormal_count for c in children)
        return Verdict(classification="abnormal" if abnormal else "normal", explanation="SUMMARY TEXT")


@pytest.fixture
def env(config_file, tmp_path):
    make_splits.run(["--config", str(config_file)])
    return ["--config", str(config_file), "--store", f"sqlite:///{tmp_path / 'trees.db'}"]


def evaluate(env, *extra, fakes=None):
    fakes = fakes or Fakes()
    cli.main(["evaluate", "--source", "bgl", *env, *extra], evaluate=fakes.evaluate, summarize=fakes.summarize)
    return fakes


def test_evaluate_builds_a_tree_and_prints_the_top(env, capsys):
    fakes = evaluate(env, "--scope", "last=7", "--fan-in", "3")
    out = capsys.readouterr().out
    assert "plan: 7 windows (0 cached, 7 to judge), 3 parents" in out
    assert "fan_in=3" in out and "SUMMARY TEXT" in out and "7 windows" in out
    assert len(fakes.judged) == 7 and len(fakes.summarized) == 3


def test_second_evaluate_is_served_from_the_store(env, capsys):
    fakes = evaluate(env, "--scope", "last=7")
    evaluate(env, "--scope", "last=7", fakes=fakes)
    assert len(fakes.judged) == 7
    assert "7 windows (7 cached, 0 to judge)" in capsys.readouterr().out


def test_trees_and_show(env, capsys):
    evaluate(env, "--scope", "last=7", "--fan-in", "3")
    capsys.readouterr()
    cli.main(["trees", *env])
    listing = capsys.readouterr().out
    assert "last=7" in listing and "fan_in=3" in listing
    cli.main(["show", *env, "--depth", "2"])
    shown = capsys.readouterr().out
    assert shown.count("level") >= 3 and "leaf id-" in shown and "SUMMARY TEXT" in shown


def test_show_a_given_node_and_unknown_node(env, capsys):
    evaluate(env, "--scope", "last=7")
    top = capsys.readouterr().out.split("python -m mt_agent.cli show ")[1].split()[0]
    cli.main(["show", top, *env])
    assert top in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown node"):
        cli.main(["show", "nope", *env])


def test_show_without_a_tree(env):
    with pytest.raises(SystemExit, match="no stored trees"):
        cli.main(["show", *env])


def test_fan_in_below_two_is_rejected(env):
    with pytest.raises(SystemExit):
        evaluate(env, "--scope", "last=7", "--fan-in", "1")


def test_holdout_needs_final(env):
    with pytest.raises(SystemExit, match="--final"):
        evaluate(env, "--scope", "last=7", "--split", "holdout")


def test_bad_scope_is_a_clean_error(env):
    with pytest.raises(SystemExit, match="unknown scope"):
        evaluate(env, "--scope", "weekly")


def test_big_run_needs_yes(env, config_file):
    import yaml

    cfg = yaml.safe_load(config_file.read_text())
    cfg["summary"]["confirm_above_windows"] = 3
    config_file.write_text(yaml.safe_dump(cfg))
    fakes = Fakes()
    with pytest.raises(SystemExit, match="--yes"):
        evaluate(env, "--scope", "last=7", fakes=fakes)  # pytest's stdin is not a tty
    assert fakes.judged == []
    evaluate(env, "--scope", "last=7", "--yes", fakes=fakes)
    assert len(fakes.judged) == 7


def test_unjudgeable_windows_stop_the_run_unless_skipped(env, capsys):
    from mt_agent.agent.graph import VerdictParseError

    fakes = Fakes()
    judge = fakes.evaluate

    def flaky(window):
        if window.id == "id-1":
            raise VerdictParseError("bad")
        return judge(window)

    with pytest.raises(SystemExit, match="could not be judged"):
        cli.main(["evaluate", "--source", "bgl", *env, "--scope", "ids=id-1,id-2,id-3"], evaluate=flaky, summarize=fakes.summarize)
    cli.main(["evaluate", "--source", "bgl", *env, "--scope", "ids=id-1,id-2,id-3", "--skip-failed"], evaluate=flaky, summarize=fakes.summarize)
    assert "WARNING: 1 windows could not be judged" in capsys.readouterr().out


def test_progress_prints_numbers_and_no_explanations(env, capsys, tmp_path):
    log = tmp_path / "logs" / "run.log"
    evaluate(env, "--scope", "sample=7", "--fan-in", "3", "--progress", "--log-file", str(log))
    captured = capsys.readouterr()
    assert "plan: 7 windows" in captured.out and "done: 7 windows" in captured.out and "SUMMARY TEXT" not in captured.out
    assert "judged id-" not in captured.out
    assert "100%" in captured.err  # a non-terminal stream gets one line per milestone
    text = log.read_text()
    assert "plan: 7 windows" in text and "progress 100%" in text and "done: 7 windows" in text
    assert "SUMMARY TEXT" not in text and "judged id-" not in text


def test_sample_scope_through_the_cli_is_nested(env, capsys):
    fakes = evaluate(env, "--scope", "sample=5", "--fan-in", "3")
    evaluate(env, "--scope", "sample=9", "--fan-in", "3", fakes=fakes)
    assert len(fakes.judged) == 9 and len(set(fakes.judged)) == 9  # the first five were not judged again


def test_log_file_records_a_failed_run(env, tmp_path):
    log = tmp_path / "run.log"
    with pytest.raises(SystemExit):
        evaluate(env, "--scope", "bogus", "--log-file", str(log))
    assert "FAILED: unknown scope" in log.read_text()


def test_summarizer_version_is_an_option_and_part_of_the_producer(env, capsys):
    evaluate(env, "--scope", "last=4", "--fan-in", "2", "--summarizer-version", "summary-v1.1")
    out = capsys.readouterr().out
    assert "summarizer=summary-v1.1@" in out
    evaluate(env, "--scope", "last=4", "--fan-in", "2")  # the default version makes its own parents, not a reuse of v1.1's
    assert "summarizer=summary-v1.0@" in capsys.readouterr().out


def test_unknown_summarizer_version_is_a_clean_error(env):
    with pytest.raises(SystemExit, match="unknown summarizer version"):
        evaluate(env, "--scope", "last=4", "--summarizer-version", "summary-v9")
