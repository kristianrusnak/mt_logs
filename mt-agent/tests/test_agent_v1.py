import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from mt_agent.agent import graph_v1
from mt_agent.agent.graph import VerdictParseError
from mt_agent.agent.graph_v1 import MAX_FORMAT_ERRORS, TracedVerdict
from mt_agent.agent.prompts import CANDIDATE_VERSIONS, DEFAULT_VERSION, LEGACY_VERSIONS, agent_v1_0, agent_v1_1, agent_v1_2, classify_v0_2, get_prompt
from mt_agent.agent.versions import evaluate_window, graph_of, make_evaluator
from mt_agent.config import load_config
from mt_agent.reference.build import build_index
from mt_agent.schemas.models import Verdict, Window

VERSION = "agent-v1.0"
EXPLANATION = "This log sequence is abnormal because line 2 reports a fault. It is the only odd line. Routine lines do not explain it."
WINDOW = Window(id="w1", dataset="bgl", raw_lines=["a line", "b line"], templates=["routine", "fault"])


def reference_index():
    def rec(window_id, label, pairs):
        return {"input": [t for _, t in pairs], "classification": label, "explanation": "",
                "metadata": {"identity": {"id": window_id}, "raw_content": {"raw_log_sequence": [r for r, _ in pairs]}}}

    pool = [rec("n1", "normal", [("- 1 x", "routine")] * 3), rec("a1", "abnormal", [("- 1 x", "routine"), ("KERNDTLB 1 x", "fault")])]
    return build_index("bgl", pool, set(), 1.0, seed=0)


def call(name, args, call_id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def submit(classification="abnormal", explanation=EXPLANATION, call_id="s1"):
    return call("submit_verdict", {"explanation": explanation, "classification": classification}, call_id)


def stats(lines=None, call_id="c1"):
    return call("template_stats", {} if lines is None else {"lines": lines}, call_id)


class FakeToolModel:
    """A chat model that replies from a script and records what it was shown and which tools were bound."""

    def __init__(self, replies):
        self.replies, self.seen, self.bound = list(replies), [], []

    def bind_tools(self, tools, **kwargs):
        names = [t["function"]["name"] for t in tools]
        outer = self

        class Bound:
            def invoke(self, messages):
                outer.seen.append(list(messages))
                outer.bound.append(names)
                reply = outer.replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply

        return Bound()


@pytest.fixture
def config():
    cfg = load_config()
    cfg.agent.max_steps = 2
    return cfg


def evaluator(replies, config, max_steps=None):
    if max_steps is not None:
        config.agent.max_steps = max_steps
    model = FakeToolModel(replies)
    return model, graph_v1.make_evaluator(model, VERSION, config, load_index=lambda dataset: reference_index())


def test_answers_without_a_tool_when_it_does_not_need_one(config):
    model, run = evaluator([submit()], config)
    verdict = run(WINDOW)
    assert (verdict.classification, verdict.explanation) == ("abnormal", EXPLANATION)
    assert isinstance(verdict, TracedVerdict) and verdict.trace["tool_rounds"] == 0 and verdict.trace["tool_calls"] == []
    assert model.bound == [["template_stats", "submit_verdict"]]
    system, human = model.seen[0]
    assert system.content == agent_v1_0.render_system_prompt("bgl") and "1. a line" in human.content


def test_tool_round_feeds_the_result_back_then_submits(config):
    model, run = evaluator([stats([2]), submit()], config)
    verdict = run(WINDOW)
    assert verdict.classification == "abnormal"
    observation = model.seen[1][-1]
    assert isinstance(observation, ToolMessage) and observation.tool_call_id == "c1" and observation.status == "success"
    result = json.loads(observation.content)  # only the requested line's template, with both labels' reference stats
    assert [e["template"] for e in result["templates"]] == ["fault"]
    assert result["templates"][0]["abnormal"]["lines"] == 1 and result["templates"][0]["normal"]["lines"] == 0
    assert verdict.trace == {"tool_rounds": 1, "tool_calls": [{"name": "template_stats", "args": {"lines": [2]}}], "format_errors": 0, "hit_step_cap": False}


def test_no_lines_means_every_template(config):
    model, run = evaluator([stats(), submit()], config)
    run(WINDOW)
    assert {e["template"] for e in json.loads(model.seen[1][-1].content)["templates"]} == {"routine", "fault"}


def test_a_bad_tool_call_comes_back_as_an_error_the_model_can_react_to(config):
    model, run = evaluator([stats([9]), submit()], config)
    verdict = run(WINDOW)
    observation = model.seen[1][-1]
    assert observation.status == "error" and "out of range" in observation.content
    assert verdict.trace["tool_calls"][0]["error"] is True and verdict.trace["format_errors"] == 0  # the model's tool error is not a format error


def test_unknown_tool_is_answered_with_an_error(config):
    model, run = evaluator([call("grep", {"q": "x"}), submit()], config)
    run(WINDOW)
    observation = model.seen[1][-1]
    assert observation.status == "error" and "Unknown tool" in observation.content


def test_window_without_templates_gives_a_tool_error_not_a_crash(config):
    model, run = evaluator([stats(), submit()], config)
    run(WINDOW.model_copy(update={"templates": None}))
    assert model.seen[1][-1].status == "error" and "no templates" in model.seen[1][-1].content


def test_after_the_last_tool_round_only_submit_is_offered(config):
    model, run = evaluator([stats(call_id="a"), stats(call_id="b"), submit()], config, max_steps=2)
    verdict = run(WINDOW)
    assert model.bound == [["template_stats", "submit_verdict"]] * 2 + [["submit_verdict"]]
    assert isinstance(model.seen[2][-1], HumanMessage) and model.seen[2][-1].content == agent_v1_0.NUDGE_LAST_ROUND
    assert verdict.trace["tool_rounds"] == 2 and verdict.trace["hit_step_cap"] is True


def test_asking_for_a_tool_after_the_cap_is_a_format_error_then_recovers(config):
    model, run = evaluator([stats(call_id="a"), stats(call_id="b"), stats(call_id="c"), submit()], config, max_steps=2)
    verdict = run(WINDOW)
    assert verdict.trace["format_errors"] == 1 and model.seen[3][-1].status == "error"


def test_plain_text_reply_is_nudged_and_then_accepted_tool_call(config):
    model, run = evaluator([AIMessage("I think it is abnormal."), submit()], config)
    verdict = run(WINDOW)
    assert model.seen[1][-1].content == agent_v1_0.NUDGE_NO_TOOL_CALL and verdict.trace["format_errors"] == 1


def test_invalid_submit_is_rejected_once_then_recovers(config):
    model, run = evaluator([submit(classification="maybe"), submit()], config)
    verdict = run(WINDOW)
    assert verdict.classification == "abnormal" and verdict.trace["format_errors"] == 1
    assert model.seen[1][-1].status == "error" and model.seen[1][-1].tool_call_id == "s1"


def test_raises_after_the_format_error_budget_without_guessing(config):
    _, run = evaluator([AIMessage("no")] * MAX_FORMAT_ERRORS, config)
    with pytest.raises(VerdictParseError):
        run(WINDOW)


def test_submit_wins_over_other_calls_in_the_same_turn(config):
    both = AIMessage("", tool_calls=[*stats().tool_calls, *submit().tool_calls])
    model, run = evaluator([both], config)
    assert run(WINDOW).classification == "abnormal" and len(model.seen) == 1


def test_non_format_errors_propagate(config):
    _, run = evaluator([ConnectionError("down")], config)
    with pytest.raises(ConnectionError):
        run(WINDOW)


def test_missing_reference_index_is_not_swallowed_as_a_tool_error(config):
    def missing(dataset):
        raise FileNotFoundError("no reference index")

    run = graph_v1.make_evaluator(FakeToolModel([stats(), submit()]), VERSION, config, load_index=missing)
    with pytest.raises(FileNotFoundError):
        run(WINDOW)


def test_explanation_is_cleaned_like_in_v0(config):
    _, run = evaluator([submit(explanation=EXPLANATION + '\n"classification": abnormal}')], config)
    assert run(WINDOW).explanation == EXPLANATION


def test_trace_is_not_part_of_the_dumped_verdict(config):
    _, run = evaluator([stats(), submit()], config)
    verdict = run(WINDOW)
    assert verdict.trace and "trace" not in verdict.model_dump()
    assert Verdict.model_validate(verdict.model_dump()).classification == "abnormal"


def test_recursion_limit_covers_the_worst_case():
    # max_steps tool rounds, the final agent turn and the format errors, all inside the limit
    assert graph_v1.recursion_limit(5) >= 2 * 5 + 1 + MAX_FORMAT_ERRORS


# --- prompt, registry and dispatch -------------------------------------------------------------------------------------

def test_prompt_is_v0_2_with_tools_instead_of_the_output_format():
    system = agent_v1_0.render_system_prompt("bgl")
    assert system.startswith(classify_v0_2.SYSTEM_PROMPT.partition("## OUTPUT FORMAT")[0])
    assert "## OUTPUT FORMAT" not in system and "## TOOLS" in system and "## FINISHING" in system
    assert classify_v0_2.DATASET_NOTES["bgl"] in system and system.index("## DATASET NOTES") < system.index("## TOOLS")
    assert agent_v1_0.render_system_prompt("unknown") == agent_v1_0.SYSTEM_PROMPT
    assert agent_v1_0.render_user_message is classify_v0_2.render_user_message


def test_tool_schemas_show_only_what_the_model_chooses():
    stats_tool, submit_tool = agent_v1_0.TEMPLATE_STATS_TOOL["function"], agent_v1_0.SUBMIT_VERDICT_TOOL["function"]
    assert list(stats_tool["parameters"]["properties"]) == ["lines"]  # window and index are bound by the graph
    assert list(submit_tool["parameters"]["properties"]) == ["explanation", "classification"]


def test_v1_is_registered_as_a_candidate_and_v0_2_stays_the_default():
    assert get_prompt(VERSION) is agent_v1_0 and DEFAULT_VERSION == "classify-v0.2" and VERSION not in LEGACY_VERSIONS
    assert graph_of(VERSION) == "v1" and graph_of("classify-v0.2") == "v0" and graph_of("default") == "v0"


def test_dispatch_keeps_running_the_old_graph_for_old_versions():
    class OldModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return {"explanation": EXPLANATION, "classification": "abnormal"}

    assert evaluate_window(WINDOW, model=OldModel(), prompt_version="classify-v0.2").classification == "abnormal"
    assert not isinstance(make_evaluator(OldModel(), "classify-v0.2")(WINDOW), TracedVerdict)


def test_dispatch_runs_the_tool_graph_for_v1(config):
    model = FakeToolModel([submit()])
    verdict = make_evaluator(model, VERSION, config)(WINDOW)  # answers at once, so the real reference index is never read
    assert isinstance(verdict, TracedVerdict) and model.bound == [["template_stats", "submit_verdict"]]


def test_v1_1_changes_only_the_tools_section_of_v1_0():
    v10, v11 = agent_v1_0.render_system_prompt("bgl"), agent_v1_1.render_system_prompt("bgl")
    assert v10.partition("## TOOLS")[0] == v11.partition("## TOOLS")[0]  # task, rules and dataset notes
    assert v10.partition("## FINISHING")[2] == v11.partition("## FINISHING")[2]
    assert v10 != v11 and "whenever any line contains alarming wording" in v11 and "HDFS" in v11
    assert agent_v1_1.CACHE_TEXT != agent_v1_0.CACHE_TEXT
    for name in ("TEMPLATE_STATS_TOOL", "SUBMIT_VERDICT_TOOL", "NUDGE_NO_TOOL_CALL", "NUDGE_LAST_ROUND", "OUTPUT_MODEL", "GRAPH"):
        assert getattr(agent_v1_1, name) is getattr(agent_v1_0, name)
    assert agent_v1_1.render_system_prompt("unknown") == agent_v1_1.SYSTEM_PROMPT


def test_v1_2_keeps_v1_1_but_stops_the_explanation_citing_the_notes_and_the_lookup():
    v11, v12 = agent_v1_1.render_system_prompt("bgl"), agent_v1_2.render_system_prompt("bgl")
    assert v11.partition("## TOOLS")[0] == v12.partition("## TOOLS")[0]  # task, rules and dataset notes are v1.1's
    assert "whenever any line contains alarming wording" in v12 and "Make one call for the whole sequence" in v12  # v1.1's tool use
    assert "The dataset notes above still decide what counts as a fault." in v12
    assert "cite reference statistics as such" in v11 and "cite reference statistics" not in v12  # the instruction that caused the leak
    assert "## WRITING THE EXPLANATION" in v12 and "never appear in the explanation" in v12
    assert v12.index("## WRITING THE EXPLANATION") < v12.index("## FINISHING") and "can the reader find this in the numbered lines" in v12
    assert agent_v1_2.CACHE_TEXT != agent_v1_1.CACHE_TEXT
    for name in ("TEMPLATE_STATS_TOOL", "SUBMIT_VERDICT_TOOL", "NUDGE_NO_TOOL_CALL", "NUDGE_LAST_ROUND", "OUTPUT_MODEL", "GRAPH", "DATASET_NOTES"):
        assert getattr(agent_v1_2, name) is getattr(agent_v1_1, name)
    assert agent_v1_2.render_system_prompt("unknown") == agent_v1_2.SYSTEM_PROMPT


def test_v1_versions_are_candidates_on_the_tool_graph_and_stay_runnable(config):
    assert get_prompt("agent-v1.1") is agent_v1_1 and get_prompt("agent-v1.2") is agent_v1_2
    assert CANDIDATE_VERSIONS == ["agent-v1.0", "agent-v1.1", "agent-v1.2"]
    assert graph_of("agent-v1.1") == "v1" and graph_of("agent-v1.2") == "v1"
    assert DEFAULT_VERSION == "classify-v0.2" and LEGACY_VERSIONS == ["classify-v0", "classify-v0.1"]
    for version in ("agent-v1.0", "agent-v1.1", "agent-v1.2"):
        model = FakeToolModel([submit()])
        assert make_evaluator(model, version, config)(WINDOW).classification == "abnormal"
        assert model.seen[0][0].content == get_prompt(version).render_system_prompt("bgl")
