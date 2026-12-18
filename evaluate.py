"""Run models x modes x distractor counts over the test set, score each run, save results.

Example:
    python evaluate.py --models qwen3.5:9b --modes native prompted --distractors 0 12
    python evaluate.py --models qwen3.5:9b --cases s1 c1 x1        # quick smoke test

Writes results/<run_id>.jsonl (one line per test case run) and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from agent import RunResult, run
from models import resolve
from tools import get_toolset

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _values_match(expected, actual) -> bool:
    try:
        return abs(float(expected) - float(actual)) < 1e-6
    except (TypeError, ValueError):
        return str(expected).strip().lower() == str(actual).strip().lower()


def _args_match(expected: dict, actual: dict) -> bool:
    return all(k in actual and _values_match(v, actual[k]) for k, v in expected.items())


def _contains(answer: str, item) -> bool:
    options = item if isinstance(item, list) else [item]
    low = answer.lower()
    return any(str(o).lower() in low for o in options)


_CLARIFY_CUES = ("?", "could you", "can you", "please provide", "please tell", "please specify",
                 "let me know", "which city", "which currency", "i need")


def asks_for_info(answer: str) -> bool:
    low = answer.lower()
    return any(cue in low for cue in _CLARIFY_CUES)


def score(case: dict, r: RunResult) -> dict:
    expected = case.get("expected_calls", [])
    allowed_extra = set(case.get("allowed_extra_calls", []))
    expected_names = Counter(c["name"] for c in expected)
    actual = [{"name": c.name, "arguments": c.arguments} for c in r.calls]
    actual_names = Counter(c["name"] for c in actual)

    # Pair each expected call with an unused actual call of the same name and matching args.
    used: set[int] = set()
    matched = 0
    for exp in expected:
        for i, act in enumerate(actual):
            if i not in used and act["name"] == exp["name"] and _args_match(exp["arguments"], act["arguments"]):
                used.add(i)
                matched += 1
                break

    extra = [a for i, a in enumerate(actual) if i not in used and a["name"] not in allowed_extra]
    unexpected_names = set(actual_names) - set(expected_names) - allowed_extra

    selection_ok = all(actual_names[n] >= k for n, k in expected_names.items()) and not unexpected_names
    args_ok = matched == len(expected)

    answer = r.final_answer or ""
    answer_ok = None
    if case.get("answer_contains"):
        answer_ok = r.final_answer is not None and all(_contains(answer, it) for it in case["answer_contains"])

    clarify_ok = None
    if case.get("should_clarify"):
        clarify_ok = not unexpected_names and asks_for_info(answer)

    success = (
        r.stop_reason == "answer"
        and selection_ok
        and args_ok
        and answer_ok is not False
        and clarify_ok is not False
    )
    return {
        "success": success,
        "selection_ok": selection_ok,
        "args_ok": args_ok,
        "answer_ok": answer_ok,
        "clarify_ok": clarify_ok,
        "n_calls": len(actual),
        "extra_calls": len(extra),
        "hallucinated_tool": any(c.error == "unknown_tool" for c in r.calls),
        "bad_arguments": any(c.error == "bad_arguments" for c in r.calls),
        "malformed": r.malformed,
        # The model wrote a tool result itself instead of calling the tool (seen in prompted mode).
        "fabricated_result": "[tool result]" in answer.lower(),
    }


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------

def load_cases(path: Path, ids: list[str] | None, categories: list[str] | None) -> list[dict]:
    cases = json.loads(path.read_text())["cases"]
    if ids:
        cases = [c for c in cases if c["id"] in ids]
    if categories:
        cases = [c for c in cases if c["category"] in categories]
    return cases


def _pct(rows: list[dict], key: str) -> str:
    vals = [r[key] for r in rows if r[key] is not None]
    return f"{100 * sum(map(bool, vals)) / len(vals):5.0f}%" if vals else "    -"


def print_summary(rows: list[dict]) -> None:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["mode"], r["n_tools"])].append(r)

    header = f"{'model':<18} {'mode':<9} {'tools':>5} {'n':>4} {'success':>8} {'select':>7} {'args':>6} {'answer':>7} {'clarify':>8} {'halluc':>7} {'malf':>5} {'fab':>4} {'avg s':>6}"
    print("\n" + header + "\n" + "-" * len(header))
    for (model, mode, n_tools), g in sorted(groups.items()):
        print(f"{model:<18} {mode:<9} {n_tools:>5} {len(g):>4} {_pct(g, 'success'):>8} {_pct(g, 'selection_ok'):>7} "
              f"{_pct(g, 'args_ok'):>6} {_pct(g, 'answer_ok'):>7} {_pct(g, 'clarify_ok'):>8} "
              f"{sum(r['hallucinated_tool'] for r in g):>7} {sum(r['malformed'] for r in g):>5} {sum(r['fabricated_result'] for r in g):>4} "
              f"{sum(r['latency_s'] for r in g) / len(g):>6.1f}")

    print("\nsuccess by category:")
    cats: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cats[(r["model"], r["mode"], r["n_tools"], r["category"])].append(r)
    for key, g in sorted(cats.items()):
        print(f"  {key[0]:<18} {key[1]:<9} tools={key[2]:<3} {key[3]:<13} {_pct(g, 'success')}  ({len(g)} cases)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["big"],
                   help="tiny, small, medium, big, or any Ollama tag")
    p.add_argument("--modes", nargs="+", choices=["native", "prompted"], default=["native", "prompted"])
    p.add_argument("--distractors", nargs="+", type=int, default=[0],
                   help="number of distractor tools to add (0-12); several values = several conditions")
    p.add_argument("--testset", type=Path, default=ROOT / "testset.json")
    p.add_argument("--cases", nargs="+", help="only these case ids")
    p.add_argument("--categories", nargs="+", help="only these categories")
    p.add_argument("--repeats", type=int, default=1, help="runs per case (use >1 with temperature > 0)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--think", action="store_true", help="enable thinking mode (slower)")
    a = p.parse_args()
    a.models = [resolve(m) for m in a.models]

    cases = load_cases(a.testset, a.cases, a.categories)
    RESULTS_DIR.mkdir(exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"{run_id}.jsonl"
    total = len(a.models) * len(a.modes) * len(a.distractors) * len(cases) * a.repeats
    print(f"{total} runs -> {out_path}")

    rows: list[dict] = []
    done = 0
    with out_path.open("w") as f:
        for model in a.models:
            for mode in a.modes:
                for n_distr in a.distractors:
                    tools = get_toolset(n_distr)
                    for rep in range(a.repeats):
                        for case in cases:
                            r = run(model, case["prompt"], tools, mode=mode, max_steps=a.max_steps,
                                    num_ctx=a.num_ctx, temperature=a.temperature, seed=42 + rep,
                                    think=True if a.think else False)
                            s = score(case, r)
                            row = {
                                "run_id": run_id, "model": model, "mode": mode, "n_tools": len(tools),
                                "n_distractors": n_distr, "repeat": rep, "think": a.think,
                                "temperature": a.temperature, "num_ctx": a.num_ctx,
                                "case_id": case["id"], "category": case["category"], "prompt": case["prompt"],
                                **s,
                                "steps": r.steps, "stop_reason": r.stop_reason, "error": r.error,
                                "latency_s": round(r.latency_s, 3),
                                "prefill_s": round(r.prefill_s, 3), "decode_s": round(r.decode_s, 3),
                                "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens,
                                "ctx_near_limit": max(r.prompt_tokens or [0]) >= 0.9 * a.num_ctx,
                                "final_answer": r.final_answer,
                                "calls": [asdict(c) for c in r.calls],
                                "messages": r.messages,
                            }
                            f.write(json.dumps(row, default=str) + "\n")
                            f.flush()
                            rows.append(row)
                            done += 1
                            mark = "PASS" if s["success"] else "FAIL"
                            print(f"[{done}/{total}] {mark} {model} {mode} tools={len(tools)} {case['id']:<4} "
                                  f"calls={[c.name for c in r.calls]} {r.latency_s:.1f}s"
                                  + (f"  ERROR {r.error}" if r.error else ""))

    print_summary(rows)
    if any(r["ctx_near_limit"] for r in rows):
        print("\nWARNING: some runs came within 10% of num_ctx; Ollama may have truncated context. Raise --num-ctx.")
    print(f"\nsaved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
