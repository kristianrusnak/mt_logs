import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from mt_agent.agent.graph import VerdictParseError
from mt_agent.config import load_config
from mt_agent.schemas.models import TreeNode, Verdict, Window
from mt_agent.store import SqliteStore
from mt_agent.tools.open_node import open_node
from mt_agent.tree import summary_prompt, summary_prompt_v1_1, summary_versions
from mt_agent.tree.builder import build_tree, combine, layout, leaf_id, leaf_node, parent_id, rule_contradiction
from mt_agent.tree.summarizer import make_summarizer

PRODUCER = "summary-v1.0@m"
AGENT = "agent-v1.2@m"
EXPLANATION = "Child 2 reports a fault. It repeats in child 3. Without it the run would be routine."


def put_leaf(store, node):
    store.put_window(Window(id=node.window_id, dataset=node.dataset, raw_lines=[f"line {node.window_id}"]))
    store.put_node(node)


def window(i, label="normal", start=None, end=None):
    return Window(id=f"w{i}", dataset="bgl", raw_lines=[f"line {i}-a", f"line {i}-b"], start_ts=start, end_ts=end)


def leaf(i, label="normal", **kw):
    return leaf_node(window(i, **kw), Verdict(classification=label, explanation=f"explanation {i}"), AGENT)


def fake_summarizer(label=None):
    calls = []

    def summarize(children):
        calls.append([c.id for c in children])
        any_abnormal = any(c.abnormal_count for c in children)
        return Verdict(classification=label or ("abnormal" if any_abnormal else "normal"), explanation="summary")

    summarize.calls = calls
    return summarize


# --- layout


def ids(n):
    return [f"l{i}" for i in range(n)]


def shape(rounds):
    return [[len(g.child_ids) for g in groups] for groups in rounds]


@pytest.mark.parametrize("n,fan_in,expected", [
    (1, 5, []),
    (2, 5, [[2]]),
    (5, 5, [[5]]),
    (6, 5, [[5], [2]]),            # l5 waits alone, then joins the first parent
    (7, 5, [[5, 2], [2]]),         # partial group of two
    (25, 5, [[5] * 5, [5]]),
    (11, 5, [[5, 5], [3]]),        # the lone leaf is carried up and grouped with the two parents
    (3, 2, [[2], [2]]),
    (4, 2, [[2, 2], [2]]),
])
def test_layout_shapes(n, fan_in, expected):
    assert shape(layout(ids(n), fan_in, PRODUCER)) == expected


def test_layout_ends_in_a_single_top_for_any_size():
    for fan_in in (2, 3, 5):
        for n in range(1, 60):
            rounds = layout(ids(n), fan_in, PRODUCER)
            assert (n == 1) == (not rounds)
            assert not rounds or len(rounds[-1]) == 1  # the last round is the single top group


def test_layout_covers_every_leaf_once_and_keeps_order():
    rounds = layout(ids(13), 4, PRODUCER)
    first = [c for g in rounds[0] for c in g.child_ids]
    assert first == ids(12)  # l12 is the lone one on the right edge


def test_layout_rejects_fan_in_below_two():
    with pytest.raises(ValueError):
        layout(ids(3), 1, PRODUCER)


def test_ids_depend_on_the_producer_and_the_children():
    assert parent_id(["a", "b"], "p1") != parent_id(["a", "b"], "p2")
    assert parent_id(["a", "b"], "p1") != parent_id(["b", "a"], "p1")
    assert leaf_id("bgl", "w1", "x") != leaf_id("hdfs", "w1", "x")


# --- combine


def test_combine_computes_counts_and_span_itself():
    children = [leaf(1, start="2005-06-03-10", end="2005-06-03-11"), leaf(2, "abnormal", start="2005-06-03-09", end="2005-06-03-12"), leaf(3)]
    node = combine(children, fake_summarizer(), PRODUCER)
    assert (node.level, node.normal_count, node.abnormal_count) == (1, 2, 1)
    assert (node.start_ts, node.end_ts) == ("2005-06-03-09", "2005-06-03-12")
    assert node.child_ids == [c.id for c in children]
    assert node.verdict.classification == "abnormal"
    assert (node.dataset, node.producer, node.window_id) == ("bgl", PRODUCER, None)


def test_combine_level_is_one_above_the_highest_child():
    parent = combine([leaf(1), leaf(2)], fake_summarizer(), PRODUCER)
    assert combine([parent, leaf(3)], fake_summarizer(), PRODUCER).level == 2


def test_combine_needs_two_children():
    with pytest.raises(ValueError):
        combine([leaf(1)], fake_summarizer(), PRODUCER)


def test_rule_contradiction_flags_a_parent_that_disagrees_with_its_counts():
    children = [leaf(1), leaf(2, "abnormal")]
    assert rule_contradiction(combine(children, fake_summarizer(), PRODUCER)) is None
    assert "classified normal" in rule_contradiction(combine(children, fake_summarizer("normal"), PRODUCER))
    assert "classified abnormal" in rule_contradiction(combine([leaf(1), leaf(2)], fake_summarizer("abnormal"), PRODUCER))


# --- build_tree


@pytest.fixture
def store():
    s = SqliteStore("sqlite://")
    yield s
    s.close()


def stored_leaves(store, n, abnormal=()):
    leaves = [leaf(i, "abnormal" if i in abnormal else "normal") for i in range(n)]
    for node in leaves:
        put_leaf(store, node)
    return leaves


def test_build_tree_builds_and_stores_every_parent(store):
    leaves = stored_leaves(store, 7, abnormal={3})
    summarize = fake_summarizer()
    result = build_tree(leaves, 5, summarize, store, PRODUCER)
    assert len(result.created) == 3 and result.reused == 0 and len(summarize.calls) == 3
    top = result.top
    assert (top.level, top.normal_count, top.abnormal_count) == (2, 6, 1)
    assert store.get_node(top.id) == top
    first, second = store.children(top.id)
    assert [c.id for c in store.children(first.id)] == [n.id for n in leaves[:5]]
    assert [c.id for c in store.children(second.id)] == [n.id for n in leaves[5:]]  # the partial group


def test_build_tree_with_one_leaf_returns_it(store):
    leaves = stored_leaves(store, 1)
    result = build_tree(leaves, 5, fake_summarizer(), store, PRODUCER)
    assert result.top == leaves[0] and result.created == []


def test_build_tree_with_no_leaves_is_an_error(store):
    with pytest.raises(ValueError):
        build_tree([], 5, fake_summarizer(), store, PRODUCER)


def test_build_tree_reuses_stored_parents(store):
    leaves = stored_leaves(store, 12)
    first = build_tree(leaves, 5, fake_summarizer(), store, PRODUCER)
    summarize = fake_summarizer()
    again = build_tree(leaves, 5, summarize, store, PRODUCER)
    assert summarize.calls == [] and again.created == [] and again.reused == len(first.created)
    assert again.top == first.top


def test_growing_the_right_edge_keeps_the_finished_parents(store):
    leaves = stored_leaves(store, 10)
    first = build_tree(leaves, 5, fake_summarizer(), store, PRODUCER)
    more = leaves + stored_leaves_after(store, 10, 15)
    summarize = fake_summarizer()
    grown = build_tree(more, 5, summarize, store, PRODUCER)
    assert len(summarize.calls) == 2  # the new level-1 parent and the new top; the first two parents are reused
    assert grown.reused == 2 and grown.top.id != first.top.id
    assert store.get_node(first.top.id) is not None  # the old top stays


def stored_leaves_after(store, start, stop):
    leaves = [leaf(i) for i in range(start, stop)]
    for node in leaves:
        put_leaf(store, node)
    return leaves


def test_a_failed_group_keeps_what_was_already_built(store):
    leaves = stored_leaves(store, 10)
    ok = fake_summarizer()

    def flaky(children):
        if children[0].id == leaves[5].id:
            raise RuntimeError("api down")
        return ok(children)

    with pytest.raises(RuntimeError):
        build_tree(leaves, 5, flaky, store, PRODUCER)
    assert store.get_node(parent_id([n.id for n in leaves[:5]], PRODUCER)) is not None
    resumed = fake_summarizer()
    build_tree(leaves, 5, resumed, store, PRODUCER)
    assert len(resumed.calls) == 2  # the second parent and the top


def test_build_tree_runs_groups_in_parallel_with_the_same_result(store):
    leaves = stored_leaves(store, 40, abnormal={7, 31})
    serial = build_tree(leaves, 3, fake_summarizer(), store, PRODUCER, max_workers=1)
    other = SqliteStore("sqlite://")
    for n in leaves:
        put_leaf(other, n)
    parallel = build_tree(leaves, 3, fake_summarizer(), other, PRODUCER, max_workers=8)
    assert parallel.top == serial.top


# --- open_node


def test_open_node_on_a_parent_lists_the_children_verdicts(store):
    leaves = stored_leaves(store, 2, abnormal={1})
    top = build_tree(leaves, 5, fake_summarizer(), store, PRODUCER).top
    result = open_node(store, top.id)
    assert [c["node_id"] for c in result["children"]] == [n.id for n in leaves]
    assert result["children"][1]["classification"] == "abnormal" and result["abnormal_windows"] == 1


def test_open_node_on_a_leaf_shows_numbered_raw_lines(store):
    leaves = stored_leaves(store, 1)
    store.put_window(window(0))
    result = open_node(store, leaves[0].id)
    assert result["lines"] == [{"line": 1, "text": "line 0-a"}, {"line": 2, "text": "line 0-b"}]


def test_open_node_errors_for_unknown_nodes(store):
    with pytest.raises(ValueError, match="unknown node"):
        open_node(store, "nope")


# --- summarizer agent


def call(name, args, call_id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def submit(classification="abnormal", explanation=EXPLANATION, call_id="s1"):
    return call("submit_verdict", {"explanation": explanation, "classification": classification}, call_id)


class FakeToolModel:
    def __init__(self, replies):
        self.replies, self.seen, self.bound = list(replies), [], []

    def bind_tools(self, tools, **kwargs):
        names = [t["function"]["name"] for t in tools]
        outer = self

        class Bound:
            def invoke(self, messages):
                outer.seen.append(list(messages))
                outer.bound.append(names)
                return outer.replies.pop(0)

        return Bound()


@pytest.fixture
def config():
    cfg = load_config()
    cfg.agent.max_steps = 2
    return cfg


def children_in(store):
    leaves = stored_leaves(store, 3, abnormal={1})
    for i in range(3):
        store.put_window(window(i))
    return leaves


def test_summarizer_shows_the_children_and_returns_the_verdict(store, config):
    children = children_in(store)
    model = FakeToolModel([submit()])
    verdict = make_summarizer(model, store, config)(children)
    assert (verdict.classification, verdict.explanation) == ("abnormal", EXPLANATION)
    system, user = model.seen[0]
    assert system.content == summary_prompt.SYSTEM_PROMPT
    assert "3 log sequences, 1 abnormal, 2 normal" in user.content
    assert all(c.id in user.content for c in children) and "explanation 1" in user.content
    assert model.bound == [["open_node", "submit_verdict"]]


def test_summarizer_can_open_a_child_and_then_answer(store, config):
    children = children_in(store)
    model = FakeToolModel([call("open_node", {"node_id": children[1].id}), submit()])
    verdict = make_summarizer(model, store, config)(children)
    assert verdict.classification == "abnormal"
    observation = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert observation.status == "success" and "line 1-a" in observation.content
    assert json.loads(observation.content)["node_id"] == children[1].id


def test_summarizer_answers_a_bad_node_id_with_an_error_the_model_can_react_to(store, config):
    children = children_in(store)
    model = FakeToolModel([call("open_node", {"node_id": "nope"}), submit()])
    make_summarizer(model, store, config)(children)
    observation = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert observation.status == "error" and "unknown node" in observation.content


def test_summarizer_only_offers_submit_after_the_last_round(store, config):
    children = children_in(store)
    opens = [call("open_node", {"node_id": children[0].id}, f"c{i}") for i in range(2)]
    model = FakeToolModel([*opens, submit()])
    make_summarizer(model, store, config)(children)
    assert model.bound[-1] == ["submit_verdict"]


def test_summarizer_raises_after_repeated_format_errors(store, config):
    children = children_in(store)
    model = FakeToolModel([AIMessage("plain text"), AIMessage("more plain text")])
    with pytest.raises(VerdictParseError, match="no valid Verdict"):
        make_summarizer(model, store, config)(children)


def test_summarizer_retries_once_on_bad_submit_arguments(store, config):
    children = children_in(store)
    model = FakeToolModel([call("submit_verdict", {"classification": "maybe", "explanation": "x"}), submit()])
    assert make_summarizer(model, store, config)(children).classification == "abnormal"


def test_summarizer_prompt_numbers_the_children_and_gives_exact_totals():
    children = [leaf(1), leaf(2, "abnormal")]
    text = summary_prompt.render_user_message(children)
    assert "[1] node_id=" in text and "[2] node_id=" in text and "2 log sequences, 1 abnormal, 1 normal" in text


# --- prompt versions


def test_summary_versions_are_registered_by_their_own_name():
    assert {v: m.VERSION for v, m in summary_versions.PROMPTS.items()} == {"summary-v1.0": "summary-v1.0", "summary-v1.1": "summary-v1.1"}
    assert summary_versions.get_summary_prompt("summary-v1.1") is summary_prompt_v1_1
    assert summary_versions.DEFAULT_VERSION == "summary-v1.0" == load_config().tree.summarizer_version
    with pytest.raises(ValueError, match="unknown summarizer version"):
        summary_versions.get_summary_prompt("summary-v9")


def test_v1_1_changes_the_system_prompt_only():
    old, new = summary_prompt, summary_prompt_v1_1
    assert new.SYSTEM_PROMPT != old.SYSTEM_PROMPT and new.CACHE_TEXT != old.CACHE_TEXT
    assert (new.OPEN_NODE_TOOL, new.SUBMIT_VERDICT_TOOL, new.OUTPUT_MODEL) == (old.OPEN_NODE_TOOL, old.SUBMIT_VERDICT_TOOL, old.OUTPUT_MODEL)
    assert (new.NUDGE_NO_TOOL_CALL, new.NUDGE_LAST_ROUND) == (old.NUDGE_NO_TOOL_CALL, old.NUDGE_LAST_ROUND)
    children = [leaf(1), leaf(2, "abnormal")]
    assert new.render_user_message(children) == old.render_user_message(children)
    # the section that fixes the overclaim and the length is there, and the tool names the prompt mentions exist
    assert "never more than 130" in new.SYSTEM_PROMPT and "literally true" in new.SYSTEM_PROMPT
    assert "`open_node`" in new.SYSTEM_PROMPT and "`submit_verdict`" in new.SYSTEM_PROMPT


def test_config_picks_the_summarizer_prompt(store, config):
    children = children_in(store)
    config.tree.summarizer_version = "summary-v1.1"
    model = FakeToolModel([submit()])
    make_summarizer(model, store, config)(children)
    assert model.seen[0][0].content == summary_prompt_v1_1.SYSTEM_PROMPT


def test_config_with_an_unknown_summarizer_version_fails_clearly(store, config):
    config.tree.summarizer_version = "summary-v9"
    with pytest.raises(ValueError, match="unknown summarizer version"):
        make_summarizer(FakeToolModel([]), store, config)
