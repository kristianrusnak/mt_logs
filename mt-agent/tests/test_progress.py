import io

from mt_agent.progress import Progress, fmt_duration


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Tty(io.StringIO):
    def isatty(self):
        return True


def test_fmt_duration():
    assert [fmt_duration(s) for s in (4, 61, 3725)] == ["4s", "1m01s", "1h02m"]


def test_plain_stream_gets_one_line_per_milestone():
    out, clock = io.StringIO(), Clock()
    progress = Progress(out, clock=clock)
    for done in range(0, 101):
        clock.now = done
        progress(done, 100)
    lines = out.getvalue().splitlines()
    assert len(lines) == 21 and lines[0].startswith("progress 0%") and lines[-1].startswith("progress 100%")
    assert "\r" not in out.getvalue()


def test_tty_draws_a_bar_in_place_and_finish_ends_the_line():
    out, clock = Tty(), Clock()
    progress = Progress(out, clock=clock)
    clock.now = 10
    progress(25, 100)
    clock.now = 20
    progress(100, 100)
    progress.finish()
    text = out.getvalue()
    assert text.count("\r") == 2 and "25%" in text and "100%" in text and "eta ~30s" in text
    assert text.endswith("\n") and "progress " not in text


def test_log_file_gets_milestones_and_notes_whatever_the_stream(tmp_path):
    log = tmp_path / "sub" / "run.log"
    progress = Progress(Tty(), log)
    progress.note("plan: x")
    progress(0, 10)
    progress(10, 10)
    lines = log.read_text().splitlines()
    assert lines[0].endswith("plan: x") and "progress 0%" in lines[1] and "progress 100%" in lines[2]


def test_zero_total_does_not_divide_by_zero():
    Progress(io.StringIO())(0, 0)
