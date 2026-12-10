import pytest
from pydantic import ValidationError

from mt_agent.agent.graph import MAX_ATTEMPTS, VerdictParseError, clean_explanation, evaluate_window
from mt_agent.agent.prompts import DEFAULT_VERSION, LEGACY_VERSIONS, PROMPTS, classify_v0, classify_v0_1, classify_v0_2, get_prompt, resolve_version
from mt_agent.schemas.models import ReasonedVerdict, Verdict, Window

VERSION = "classify-v0.1"
WINDOW = Window(id="w1", dataset="bgl", raw_lines=["a line", "b line"], templates=["tmpl"], detector_hint=0.9)
GOOD = Verdict(classification="abnormal", explanation="This log sequence is abnormal because ...")


class FakeModel:
    """Stands in for a chat model: `with_structured_output(Verdict)` returns a scripted runnable."""

    def __init__(self, outputs):
        self.outputs, self.calls, self.schema = list(outputs), [], None

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def bad_validation():
    try:
        Verdict.model_validate({"classification": "maybe", "explanation": "x"})
    except ValidationError as exc:
        return exc


def test_returns_verdict():
    model = FakeModel([GOOD])
    assert evaluate_window(WINDOW, model=model, prompt_version=VERSION) == GOOD
    system, human = model.calls[0]
    assert system.content == get_prompt(VERSION).render_system_prompt(WINDOW.dataset) and "1. a line" in human.content


def test_retries_once_then_succeeds():
    model = FakeModel([bad_validation(), GOOD])
    assert evaluate_window(WINDOW, model=model, prompt_version=VERSION) == GOOD
    assert len(model.calls) == 2


def test_raises_after_retry_without_guessing():
    model = FakeModel([bad_validation()] * MAX_ATTEMPTS)
    with pytest.raises(VerdictParseError):
        evaluate_window(WINDOW, model=model, prompt_version=VERSION)


def test_non_parse_errors_propagate():
    with pytest.raises(ConnectionError):
        evaluate_window(WINDOW, model=FakeModel([ConnectionError("down")]), prompt_version=VERSION)


def test_user_message_is_raw_lines_only():
    msg = get_prompt(VERSION).render_user_message(WINDOW)
    assert "1. a line" in msg and "2. b line" in msg and "Dataset: bgl" in msg
    assert "tmpl" not in msg and "0.9" not in msg  # no templates, no detector hint


def test_v0_prompt_has_no_dataset_notes():
    assert classify_v0.render_system_prompt("bgl") == classify_v0.SYSTEM_PROMPT


def test_v0_1_adds_notes_only_for_known_datasets():
    for dataset, note in classify_v0_1.DATASET_NOTES.items():
        assert classify_v0_1.render_system_prompt(dataset) == f"{classify_v0_1.SYSTEM_PROMPT}\n{note}\n"
    assert classify_v0_1.render_system_prompt("unknown") == classify_v0_1.SYSTEM_PROMPT


def test_every_version_has_the_full_interface():
    for module in PROMPTS.values():
        assert module.CACHE_TEXT and callable(module.render_system_prompt) and callable(module.render_user_message)


def test_unknown_version_is_rejected():
    with pytest.raises(ValueError, match="unknown prompt_version"):
        get_prompt("classify-v9")


def test_default_is_the_newest_version_and_the_rest_are_legacy():
    assert DEFAULT_VERSION == "classify-v0.2" and LEGACY_VERSIONS == ["classify-v0", "classify-v0.1"]
    assert resolve_version("default") == DEFAULT_VERSION and get_prompt("default") is classify_v0_2
    assert get_prompt("classify-v0.1") is classify_v0_1
    assert resolve_version("classify-v0") == "classify-v0" and get_prompt("classify-v0") is classify_v0


def test_legacy_version_still_runs():
    model = FakeModel([GOOD])
    assert evaluate_window(WINDOW, model=model, prompt_version="classify-v0") == GOOD
    assert model.calls[0][0].content == classify_v0.SYSTEM_PROMPT


def test_v0_2_asks_for_the_explanation_before_the_classification():
    model = FakeModel([ReasonedVerdict(classification="abnormal", explanation=GOOD.explanation)])
    assert evaluate_window(WINDOW, model=model, prompt_version="classify-v0.2") == GOOD
    assert model.schema is ReasonedVerdict and list(ReasonedVerdict.model_fields) == ["explanation", "classification"]
    assert model.calls[0][0].content == classify_v0_2.render_system_prompt("bgl")


def test_v0_2_accepts_a_dict_and_still_retries_invalid_output():
    bad = {"explanation": "x", "classification": "maybe"}
    model = FakeModel([bad, {"explanation": GOOD.explanation, "classification": "abnormal"}])
    assert evaluate_window(WINDOW, model=model, prompt_version="classify-v0.2") == GOOD
    assert len(model.calls) == 2


def test_v0_2_shares_v0_1_notes_and_differs_in_the_cache_text():
    assert classify_v0_2.DATASET_NOTES is classify_v0_1.DATASET_NOTES
    assert classify_v0_2.render_user_message is classify_v0_1.render_user_message
    assert classify_v0_2.CACHE_TEXT != classify_v0_1.CACHE_TEXT
    assert classify_v0_1.SYSTEM_PROMPT.index("classification:") < classify_v0_1.SYSTEM_PROMPT.index("explanation: This")
    assert classify_v0_2.SYSTEM_PROMPT.index("explanation: This") < classify_v0_2.SYSTEM_PROMPT.rindex("classification:")


def test_clean_explanation_drops_a_label_echo_or_json_tail_but_not_real_text():
    body = "This log sequence is normal because the block was deleted. Routine. Nothing contrasts."
    for tail in ('\n"classification": normal}', "\n classification: normal}", "\n\nclassification: normal", '\n"}'):
        assert clean_explanation(body + tail) == body
    assert clean_explanation(body) == body
    assert clean_explanation('It said "classification: abnormal" mid-text. Done.') == 'It said "classification: abnormal" mid-text. Done.'


def test_evaluate_window_returns_the_cleaned_explanation():
    out = ReasonedVerdict(explanation="This log sequence is normal because routine.\n\"classification\": normal}", classification="normal")
    assert evaluate_window(WINDOW, model=FakeModel([out]), prompt_version="classify-v0.2").explanation == "This log sequence is normal because routine."
