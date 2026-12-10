import pytest

from mt_agent.agent.graph import VerdictParseError
from mt_agent.schemas.models import Verdict, Window
from mt_agent.store import SqliteStore
from mt_agent.summary.orchestrator import ConfirmationNeeded, LeafFailures, make_plan, parse_scope, select_windows, summarize_scope
from mt_agent.tree.builder import leaf_id

AGENT = "agent-v1.2@m"
SUMMARIZER = "summary-v1.0@m"


def windows(n):
    return [Window(id=f"w{i}", dataset="bgl", raw_lines=[f"line {i}"]) for i in range(n)]


class Counting:
    """Fake agent and summarizer that count their calls; windows whose id is in `abnormal` are judged abnormal."""

    def __init__(self, abnormal=(), fail=()):
        self.abnormal, self.fail = set(abnormal), set(fail)
        self.judged, self.summarized = [], []

    def evaluate(self, window):
        if window.id in self.fail:
            raise VerdictParseError("no valid Verdict")
        self.judged.append(window.id)
        return Verdict(classification="abnormal" if window.id in self.abnormal else "normal", explanation=f"judged {window.id}")

    def summarize(self, children):
        self.summarized.append([c.id for c in children])
        return Verdict(classification="abnormal" if any(c.abnormal_count for c in children) else "normal", explanation="summary")


@pytest.fixture
def store():
    s = SqliteStore("sqlite://")
    yield s
    s.close()


def run(store, fake, n=12, scope="all", fan_in=5, **kw):
    return summarize_scope(
        windows(n), scope, store=store, evaluate=fake.evaluate, summarize=fake.summarize, agent_producer=AGENT,
        summarizer_producer=SUMMARIZER, fan_in=fan_in, max_workers=4, **kw,
    )


# --- scope


@pytest.mark.parametrize("text,kind,n", [("last=100", "last", 100), ("first=3", "first", 3), ("all", "all", None)])
def test_parse_scope(text, kind, n):
    scope = parse_scope(text)
    assert (scope.kind, scope.n) == (kind, n)


def test_parse_scope_ids():
    assert parse_scope("ids=a, b,,c").ids == ("a", "b", "c")


@pytest.mark.parametrize("text", ["last=0", "last=x", "last", "ids=", "weekly", "first=-2", "", "sample=0", "sample=x", "sample=5:", "sample=5:x"])
def test_parse_scope_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_scope(text)


def test_select_windows():
    ws = windows(6)
    assert [w.id for w in select_windows(ws, parse_scope("last=2"))] == ["w4", "w5"]
    assert [w.id for w in select_windows(ws, parse_scope("first=2"))] == ["w0", "w1"]
    assert [w.id for w in select_windows(ws, parse_scope("last=99"))] == [f"w{i}" for i in range(6)]
    assert [w.id for w in select_windows(ws, parse_scope("ids=w3,w1"))] == ["w1", "w3"]  # source order
    assert [w.id for w in select_windows(ws + ws[:2], parse_scope("all"))] == [f"w{i}" for i in range(6)]  # duplicates dropped


def test_parse_scope_sample():
    assert (parse_scope("sample=50").n, parse_scope("sample=50").seed) == (50, 0)
    assert (parse_scope("sample=50:7").n, parse_scope("sample=50:7").seed) == (50, 7)


def test_sample_is_nested_deterministic_and_not_in_source_order():
    ws = windows(40)
    small = [w.id for w in select_windows(ws, parse_scope("sample=10"))]
    big = [w.id for w in select_windows(ws, parse_scope("sample=25"))]
    assert big[:10] == small and len(set(big)) == 25  # a bigger sample extends a smaller one
    assert small == [w.id for w in select_windows(list(reversed(ws)), parse_scope("sample=10"))]  # source order does not matter
    assert small != [f"w{i}" for i in range(10)]  # it is a shuffle, not a prefix
    assert small != [w.id for w in select_windows(ws, parse_scope("sample=10:1"))]  # the seed changes it
    assert len(select_windows(ws, parse_scope("sample=99"))) == 40


def test_select_windows_unknown_ids():
    with pytest.raises(ValueError, match="not in the source"):
        select_windows(windows(2), parse_scope("ids=w1,zzz"))


# --- plan


def test_plan_counts_the_calls_before_any_call(store):
    plan = make_plan(windows(12), store, 5, AGENT, SUMMARIZER)
    assert (len(plan.missing), plan.parents, plan.missing_parents, plan.llm_calls) == (12, 4, 4, 16)  # parents over 5+5+2 windows, and the top over those three
    assert "12 to judge" in plan.describe()


def test_plan_is_empty_for_a_finished_tree(store):
    fake = Counting()
    run(store, fake)
    plan = make_plan(windows(12), store, 5, AGENT, SUMMARIZER)
    assert plan.llm_calls == 0 and plan.missing == []


# --- run


def test_summarize_scope_builds_the_tree_and_records_it(store):
    fake = Counting(abnormal={"w3"})
    out = run(store, fake)
    assert (out.leaves, len(out.created), out.top.level) == (12, 4, 2)
    assert (out.top.normal_count, out.top.abnormal_count) == (11, 1)
    assert len(fake.judged) == 12 and len(fake.summarized) == 4
    [tree] = store.list_trees()
    assert (tree.root_id, tree.scope, tree.fan_in, tree.n_windows, tree.dataset) == (out.top.id, "all", 5, 12, "bgl")
    assert store.get_window("bgl", "w3").raw_lines == ["line 3"]  # `open_node` can read leaves


def test_second_run_costs_nothing(store):
    fake = Counting()
    first = run(store, fake)
    again = run(store, fake)
    assert len(fake.judged) == 12 and len(fake.summarized) == 4
    assert again.top == first.top and again.created == []


def test_bigger_scope_reuses_the_leaves_it_has(store):
    fake = Counting()
    run(store, fake, scope="first=5")
    run(store, fake, scope="first=10")
    assert len(fake.judged) == 10  # the first five were not judged again


def test_progress_counts_every_call_the_plan_promised(store):
    seen = []
    run(store, Counting(), progress=lambda done, total: seen.append((done, total)))
    assert seen[0] == (0, 16) and seen[-1] == (16, 16)  # 12 windows + 4 parents
    assert [d for d, _ in seen] == list(range(17))


def test_progress_is_silent_for_cached_work(store):
    fake = Counting()
    run(store, fake)
    seen = []
    run(store, fake, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(0, 0)]


def test_failed_windows_still_advance_the_progress(store):
    seen = []
    run(store, Counting(fail={"w0"}), skip_failed=True, progress=lambda done, total: seen.append(done))
    assert seen[-1] >= 12  # the failed window counted as a step


def test_scope_of_one_window_is_just_the_leaf(store):
    out = run(store, Counting(), scope="last=1")
    assert out.top.level == 0 and out.top.window_id == "w11" and out.created == []


def test_fan_in_is_an_option(store):
    fake = Counting()
    two = run(store, fake, n=4, fan_in=2)
    assert (len(two.created), two.top.level) == (3, 2)
    five = run(store, fake, n=4, fan_in=5)
    assert (len(five.created), five.top.level) == (1, 1) and len(fake.judged) == 4


def test_empty_scope_is_an_error(store):
    with pytest.raises(ValueError, match="no windows"):
        summarize_scope([], "all", store=store, evaluate=None, summarize=None, agent_producer=AGENT, summarizer_producer=SUMMARIZER, fan_in=5)


def test_flags_a_parent_that_contradicts_its_counts(store):
    fake = Counting(abnormal={"w1"})
    fake.summarize = lambda children: Verdict(classification="normal", explanation="all fine")
    out = run(store, fake, n=3)
    assert len(out.flags) == 1 and "classified normal" in out.flags[0]


# --- confirmation


def test_big_plan_needs_confirmation(store):
    fake = Counting()
    with pytest.raises(ConfirmationNeeded) as exc:
        run(store, fake, n=12, confirm_above=10)
    assert fake.judged == [] and len(exc.value.plan.missing) == 12
    asked = []
    run(store, fake, n=12, confirm_above=10, confirm=lambda plan: asked.append(plan.llm_calls) or True)
    assert asked == [16] and len(fake.judged) == 12


def test_declined_confirmation_runs_nothing(store):
    fake = Counting()
    with pytest.raises(ConfirmationNeeded):
        run(store, fake, n=12, confirm_above=10, confirm=lambda plan: False)
    assert fake.judged == []


def test_cached_windows_do_not_count_towards_the_limit(store):
    fake = Counting()
    run(store, fake, n=12)
    run(store, fake, n=12, confirm_above=10)  # nothing left to judge: no confirmation


# --- failures


def test_failed_windows_stop_the_run_but_keep_the_judged_ones(store):
    fake = Counting(fail={"w4"})
    with pytest.raises(LeafFailures) as exc:
        run(store, fake, n=8)
    assert list(exc.value.failures) == ["w4"] and fake.summarized == []
    assert store.get_node(leaf_id("bgl", "w3", AGENT)) is not None
    fake.fail.clear()
    run(store, fake, n=8)
    assert fake.judged.count("w3") == 1 and "w4" in fake.judged  # only the failed one was retried


def test_skip_failed_builds_the_tree_without_them(store):
    fake = Counting(fail={"w4"})
    out = run(store, fake, n=8, skip_failed=True)
    assert out.leaves == 7 and list(out.skipped) == ["w4"]
    assert out.top.normal_count == 7


def test_all_windows_failing_is_an_error_even_with_skip_failed(store):
    fake = Counting(fail={"w0", "w1"})
    with pytest.raises(LeafFailures):
        run(store, fake, n=2, skip_failed=True)
