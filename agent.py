"""The agent loop: model + tools + a loop that keeps going until the model stops asking for tools.

Three modes:
  none     - no tools at all: the baseline that shows what the model can do unaided.
  native   - pass tools via `tools=`. Ollama's chat template writes them into the prompt in
             the format the model was fine-tuned on, and Ollama parses the model's tool-call
             text into `message.tool_calls` for us.
  prompted - no `tools=`. WE describe the tools in the system prompt, ask for a JSON reply,
             and parse the model's raw text ourselves. Works with any model.

Key facts this file relies on (see docs/LIFECYCLE.md):
  * The model is stateless. The `messages` list IS the conversation; it is resent every round.
  * Every call to run() builds a fresh `messages` list, so runs never share context.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import ollama

from models import resolve
from tools import execute

# Same wording as NATIVE_SYSTEM minus the tool sentences, so the prompts differ only in tool use.
NO_TOOLS_SYSTEM = (
    "You are a helpful assistant. "
    "If a required piece of information is missing from the request, ask the user for it "
    "instead of guessing. When you have everything you need, give a short final answer."
)

NATIVE_SYSTEM = (
    "You are a helpful assistant with access to tools. "
    "Use a tool only when it is needed to answer. "
    "If a required piece of information is missing from the request, ask the user for it "
    "instead of guessing. When you have everything you need, give a short final answer."
)

PROMPTED_SYSTEM_TEMPLATE = """You are a helpful assistant with access to tools.

Available tools (JSON schemas):
{tool_list}

To call a tool, reply with ONLY a JSON object and nothing else, in exactly this form:
{{"tool": "<tool name>", "arguments": {{<argument name>: <value>, ...}}}}
To call several tools at once, reply with ONLY a JSON list of such objects.

After a tool call you will receive a message starting with [tool result].
Use a tool only when it is needed to answer. If a required piece of information is missing
from the request, ask the user for it instead of guessing. When you have everything you need,
reply with a short final answer in plain text (no JSON)."""


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: str
    error: str | None  # None, "unknown_tool", "bad_arguments", "tool_exception"


@dataclass
class RunResult:
    final_answer: str | None
    calls: list[ToolCall] = field(default_factory=list)
    steps: int = 0                      # number of model round trips
    stop_reason: str = ""               # "answer" | "max_steps" | "engine_error"
    malformed: int = 0                  # unparseable tool-call attempts (mostly prompted mode)
    prompt_tokens: list[int] = field(default_factory=list)   # prefill tokens per round
    output_tokens: list[int] = field(default_factory=list)   # decode tokens per round
    prefill_s: float = 0.0
    decode_s: float = 0.0
    latency_s: float = 0.0
    mode_tools: int = 0                 # number of tools offered
    dropped_calls: int = 0              # calls beyond max_calls_per_reply
    truncated: bool = False             # a reply hit max_output_tokens
    error: str | None = None
    messages: list[dict] = field(default_factory=list)       # full transcript, for debugging


# --------------------------------------------------------------------------
# Talking to Ollama
# --------------------------------------------------------------------------

def _chat(model: str, messages: list[dict], tools: list[dict] | None, options: dict, think: bool | None):
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "options": options}
    if tools is not None:
        kwargs["tools"] = tools
    if think is not None:
        kwargs["think"] = think
    try:
        return ollama.chat(**kwargs)
    except ollama.ResponseError as e:
        # Models without a thinking mode reject the `think` flag; retry without it.
        if think is not None and "think" in str(e).lower():
            kwargs.pop("think")
            return ollama.chat(**kwargs)
        raise


def _record_usage(result: RunResult, resp) -> None:
    result.prompt_tokens.append(resp.prompt_eval_count or 0)
    result.output_tokens.append(resp.eval_count or 0)
    result.prefill_s += (resp.prompt_eval_duration or 0) / 1e9
    result.decode_s += (resp.eval_duration or 0) / 1e9


# --------------------------------------------------------------------------
# Prompted mode: parsing tool calls out of raw text ourselves
# --------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_prompted_reply(text: str) -> tuple[list[dict] | None, bool]:
    """Return (calls, malformed).

    calls is None when the reply is a plain-text final answer.
    malformed is True when the reply looks like an attempted tool call that we cannot parse.
    """
    text = _THINK_RE.sub("", text or "").strip()
    fenced = _FENCE_RE.search(text)
    candidate = fenced.group(1).strip() if fenced else text

    decoder = json.JSONDecoder()
    for i, ch in enumerate(candidate):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(candidate[i:])
        except json.JSONDecodeError:
            continue
        items = obj if isinstance(obj, list) else [obj]
        if items and all(isinstance(it, dict) and "tool" in it for it in items):
            calls = []
            for it in items:
                args = it.get("arguments", {})
                if not isinstance(args, dict):
                    return None, True
                calls.append({"name": str(it["tool"]), "arguments": args})
            return calls, False
        break  # first JSON value isn't a tool call: treat the reply as plain text

    looks_like_attempt = '"tool"' in candidate
    return None, looks_like_attempt


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------

def run(
    model: str,
    prompt: str,
    tools: list[dict],
    mode: str = "native",
    max_steps: int = 6,
    num_ctx: int = 8192,
    temperature: float = 0.0,
    seed: int = 42,
    think: bool | None = False,
    system: str | None = None,          # replaces the mode's default system prompt
    sampling: dict | None = None,       # extra Ollama options, e.g. top_p
    max_calls_per_reply: int = 5,       # extra calls are dropped; stops repetition loops
    max_output_tokens: int = 4096,      # per round; stops runaway generation
) -> RunResult:
    if mode not in ("none", "native", "prompted"):
        raise ValueError("mode must be 'none', 'native' or 'prompted'")
    model = resolve(model)
    if mode == "none":
        tools = []

    system_override = system
    available = {t["function"]["name"] for t in tools}
    options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx,
               # Qwen defaults to 1.5, which penalizes repeated tokens (bad for digits). Off for every model.
               "presence_penalty": 0.0, "num_predict": max_output_tokens,
               **(sampling or {})}

    if mode == "none":
        system = NO_TOOLS_SYSTEM
    elif mode == "native":
        system = NATIVE_SYSTEM
    else:
        tool_list = "\n".join(json.dumps(t["function"]) for t in tools)
        system = PROMPTED_SYSTEM_TEMPLATE.format(tool_list=tool_list)

    system_prompt = system_override or system

    # A fresh list for every run: this is what keeps test cases from sharing context.
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    result = RunResult(final_answer=None, messages=messages, mode_tools=len(tools))
    t0 = time.perf_counter()

    try:
        for _ in range(max_steps):
            # One round trip: the engine applies the template, the model generates,
            # the engine (native mode) parses tool calls. The engine keeps no memory after this.
            resp = _chat(model, messages, tools if mode == "native" else None, options, think)
            result.steps += 1
            _record_usage(result, resp)
            result.truncated |= resp.done_reason == "length"
            msg = resp.message

            if mode == "native":
                if len(msg.tool_calls or []) > max_calls_per_reply:
                    result.dropped_calls += len(msg.tool_calls) - max_calls_per_reply
                    msg.tool_calls = msg.tool_calls[:max_calls_per_reply]
                # Append the assistant turn INCLUDING its tool calls, before any tool results.
                messages.append(msg.model_dump(exclude_none=True))
                requested = [
                    {"name": c.function.name, "arguments": dict(c.function.arguments or {})}
                    for c in (msg.tool_calls or [])
                ]
            elif mode == "none":
                messages.append({"role": "assistant", "content": msg.content or ""})
                requested = []
            else:
                messages.append({"role": "assistant", "content": msg.content or ""})
                requested, malformed = parse_prompted_reply(msg.content or "")
                if malformed:
                    result.malformed += 1
                    messages.append({"role": "user", "content":
                        "[tool result] Error: your tool call was not valid JSON in the required "
                        'form {"tool": ..., "arguments": {...}}. Try again.'})
                    continue
                requested = requested or []

            if not requested:
                # Plain-text reply: the model is done.
                result.final_answer = _THINK_RE.sub("", msg.content or "").strip()
                result.stop_reason = "answer"
                break

            for call in requested:
                # Your code, not the model and not Ollama, runs the function.
                output, err = execute(call["name"], call["arguments"], available)
                result.calls.append(ToolCall(call["name"], call["arguments"], output, err))
                if mode == "native":
                    messages.append({"role": "tool", "content": output, "tool_name": call["name"]})
                else:
                    messages.append({"role": "user", "content": f"[tool result] {call['name']}: {output}"})
        else:
            result.stop_reason = "max_steps"
    except Exception as e:  # noqa: BLE001
        result.stop_reason = "engine_error"
        result.error = f"{type(e).__name__}: {e}"

    result.latency_s = time.perf_counter() - t0
    return result


if __name__ == "__main__":
    import argparse

    from tools import get_toolset

    p = argparse.ArgumentParser(description="Run one prompt through the agent loop and print the trace.")
    p.add_argument("prompt")
    p.add_argument("--model", default="big", help="tiny, small, medium, big, or any Ollama tag")
    p.add_argument("--mode", choices=["none", "native", "prompted"], default="native")
    p.add_argument("--distractors", type=int, default=0)
    p.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    a = p.parse_args()

    r = run(a.model, a.prompt, get_toolset(a.distractors), mode=a.mode, think=True if a.think else False)
    for i, c in enumerate(r.calls, 1):
        print(f"[call {i}] {c.name}({json.dumps(c.arguments)}) -> {c.result}" + (f"  !{c.error}" if c.error else ""))
    print(f"\nfinal answer: {r.final_answer}")
    print(f"stop={r.stop_reason} steps={r.steps} malformed={r.malformed} "
          f"prompt_tokens/round={r.prompt_tokens} latency={r.latency_s:.1f}s")
    if r.error:
        print("error:", r.error)
