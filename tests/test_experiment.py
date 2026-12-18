import json

import pytest
from agent import RunResult, ToolCall
from experiment import extract_answer, is_correct, majority, mcnemar, score, unstable, wilson
from tools import calculator

NUM = {"type": "number", "answers": ["437685242"], "category": "arithmetic"}
NAME = {"type": "text", "answers": ["Ben"], "choices": ["Anna", "Ben"], "category": "reasoning"}
FACT = {"type": "text", "answers": ["1642"], "category": "lookup", "evidence": "depth of 1,642 metres"}


@pytest.mark.parametrize("reply,expected", [
    ("work\nAnswer: 42", ("42", True)), ("**Answer:** 42", ("42", True)), ("Answer:\n42", ("42", True)),
    ("Answer: 1\nno wait\nAnswer: 2", ("2", True)), ("It is 42.", ("It is 42.", False)), ("The result of 6 * 7 is **42**.", ("42", False)),
    ("It is **42**.\n**Note:** checked 3 times", ("42", False)), (None, ("", False)), ("", ("", False)),
])
def test_extract_answer(reply, expected):
    assert extract_answer(reply) == expected


@pytest.mark.parametrize("answer,ok", [
    ("437685242", True), ("437,685,242", True), ("$437{,}685{,}242$", True), ("73846 * 5927 = 437,685,242", True),
    ("437685242.0", True), ("437685243", False), ("-437685242", False), ("", False),
])
def test_numbers(answer, ok):
    assert is_correct(NUM, answer) is ok


def test_decimals_must_be_exact():
    q = {"type": "number", "answers": ["5166548.92"]}
    assert is_correct(q, "5,166,548.92") and not is_correct(q, "5166548.9")


def test_text_answers():
    assert is_correct(NAME, "**Ben**.") and not is_correct(NAME, "Anna or Ben") and not is_correct(NAME, "Benjamin")
    assert is_correct(FACT, "1,642 m") and is_correct(FACT, "1642m") and not is_correct(FACT, "16420")
    assert is_correct({"type": "text", "answers": ["Pierre-François Bouchard"]}, "Pierre-Francois Bouchard")


def result(answer, calls=(), tools=2):
    return RunResult(final_answer=answer, calls=list(calls), stop_reason="answer", mode_tools=tools)


def test_failure_types():
    hit = ToolCall("search_docs", {}, json.dumps({"results": [{"title": "x", "text": "a depth of 1,642 metres"}]}), None)
    miss = ToolCall("search_docs", {}, json.dumps({"results": []}), None)
    calc = ToolCall("calculator", {}, json.dumps({"result": 437685242}), None)
    broken = ToolCall("calculator", {}, "Error: bad arguments", "bad_arguments")
    assert score(FACT, result("Answer: 5", [hit]))["failure"] == "result_misused"
    assert score(FACT, result("Answer: 5", [miss]))["failure"] == "bad_tool_call"
    assert score(FACT, result("Answer: 5"))["failure"] == "tool_not_used"
    assert score(FACT, result("Answer: 5", tools=0))["failure"] == "wrong_answer"
    assert score(FACT, result("Answer: 1642", [hit]))["failure"] is None
    assert score(NUM, result("Answer: 1", [calc]))["failure"] == "result_misused"
    assert score(NUM, result("Answer: 1", [broken]))["failure"] == "bad_tool_call"


def test_calculator_rejects_powers():
    assert "error" in json.loads(calculator("9**9**9"))


def test_statistics():
    lo, hi = wilson(20, 20)
    assert 0.83 < lo < 0.85 and hi == 1
    assert mcnemar({"a": True, "b": True}, {"a": False, "b": True}) == (1, 0, 1.0)
    x = {str(i): True for i in range(10)}
    assert mcnemar(x, {k: False for k in x})[2] < 0.01


def test_cut_off_reply_needs_an_answer_line():
    r = RunResult(final_answer="so it could be Ben", stop_reason="answer", truncated=True)
    assert score(NAME, r)["correct"] is False and score(NAME, r)["failure"] == "ran_too_long"


def test_repeats_collapse_to_one_verdict_per_question():
    rows = [{"case_id": c, "correct": v} for c, vs in {"a": [1, 1, 0], "b": [0, 0, 1], "c": [1, 1, 1]}.items() for v in vs]
    assert majority(rows) == {"a": True, "b": False, "c": True}
    assert unstable(rows) == 2


def test_repeated_calls_are_capped(monkeypatch):
    import agent
    from ollama import ChatResponse
    call = {"function": {"name": "calculator", "arguments": {"expression": "1+1"}}}
    replies = iter([{"role": "assistant", "content": "", "tool_calls": [call] * 50}, {"role": "assistant", "content": "Answer: 2"}])
    monkeypatch.setattr(agent.ollama, "chat", lambda **k: ChatResponse(message=next(replies)))
    from experiment import TOOLS
    r = agent.run("x", "1+1?", TOOLS, mode="native")
    assert len(r.calls) == 5 and r.dropped_calls == 45 and r.final_answer == "Answer: 2"


def test_tool_descriptions_do_not_leak_questions():
    from corpus import Corpus
    from experiment import TOOLS
    text = json.dumps(TOOLS).lower()
    assert not any(q["document"].lower() in text for q in Corpus("wiki").questions())


def test_cut_off_in_an_earlier_round_does_not_spoil_the_answer():
    r = RunResult(final_answer="It is **Ben**.", stop_reason="answer", truncated=True, output_tokens=[4096, 30])
    assert score(NAME, r)["correct"] is True


def test_resume_skips_saved_answers_but_not_errors_or_half_lines(tmp_path):
    from experiment import finished, load_rows
    row = {"model": "m", "mode": "none", "corpus": "wiki", "think": False, "case_id": "a01", "repeat": 0, "stop_reason": "answer"}
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps(row) + "\n" + json.dumps({**row, "case_id": "a02", "stop_reason": "engine_error"}) + "\n" + '{"model": "m", "mo')
    assert finished(load_rows([f])) == {("m", "none", "wiki", False, "a01", 0)}


def test_engine_errors_are_retried(monkeypatch):
    import experiment
    replies = iter([RunResult(None, stop_reason="engine_error"), RunResult("Answer: 1", stop_reason="answer")])
    monkeypatch.setattr(experiment, "run", lambda *a, **k: next(replies))
    assert experiment.run_with_retry("m", "q", [], wait_s=0).final_answer == "Answer: 1"


def test_fact_replies_without_answer_line_use_the_first_bold_text():
    r = result("The mountain is **Gangkhar Puensum**.\n\nIt is **7,570 meters** high.")
    q = {"type": "text", "answers": ["Gangkhar Puensum"], "category": "lookup", "evidence": "x"}
    assert score(q, r)["correct"] is True


def test_garbled_tool_call_is_a_wrong_answer_without_a_retry(monkeypatch):
    import experiment
    calls = []
    def fake(*a, **k):
        calls.append(1)
        return RunResult(None, stop_reason="engine_error", error="ResponseError: XML syntax error on line 6 (status code: 500)", mode_tools=2)
    monkeypatch.setattr(experiment, "run", fake)
    r = experiment.run_with_retry("m", "q", [], wait_s=0)
    s = score(NUM, r)
    assert len(calls) == 1 and s["correct"] is False and s["failure"] == "garbled_tool_call"
