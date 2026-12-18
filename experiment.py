"""The main experiment: can a small model WITH tools beat a big model WITHOUT tools?

    python experiment.py                                   # all 4 conditions, 60 questions, 3 repeats
    python experiment.py --models small --modes native     # one condition
    python experiment.py --models tiny medium              # other sizes (see models.py)
    python experiment.py --corpus wiki                     # other documents (see corpus.py)
    python experiment.py --cases a01 l01 r01               # quick check
    python experiment.py --summary results/experiment/*.jsonl

Writes one line per answer to results/experiment/<run_id>.jsonl.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import ollama

from agent import RunResult, ToolCall, run
from corpus import Corpus
from models import resolve
from tools import CORE_SCHEMAS, REGISTRY, _fn_schema, _s

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "experiment"
CATEGORIES = ["arithmetic", "lookup", "reasoning"]

# Same for every model. Chosen before the full run for the fewest repetition loops, not for accuracy.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0}

MAX_OUTPUT = 4096  # tokens per reply

# Every condition gets the same prompt; tool conditions also get TOOL_SENTENCE.
PROMPT = ("Answer the question. You may work step by step. "
          "End your reply with one last line in exactly this form:\nAnswer: <value>")
TOOL_SENTENCE = "You have access to tools. Use them when they would help.\n"
# Follow-up condition: is the problem knowing WHEN to search? Same tools, but told to search first.
DIRECTED_SENTENCE = TOOL_SENTENCE + "For factual questions, always use search_docs before answering, even if you think you know.\n"
SYSTEM = {"none": PROMPT, "native": TOOL_SENTENCE + PROMPT, "directed": DIRECTED_SENTENCE + PROMPT}

SEARCH_SCHEMA = _fn_schema("search_docs", "Search a collection of reference documents and return the most relevant passages.",
                           {"query": _s("Search keywords")}, ["query"])  # no example: the 2B copies it
TOOLS = [next(s for s in CORE_SCHEMAS if s["function"]["name"] == "calculator"), SEARCH_SCHEMA]


# ---------- scoring ----------

def extract_answer(reply: str | None, answer_first: bool = False) -> tuple[str, bool]:
    """Return (answer, had_answer_line). Without an `Answer:` line, use bold text, which is
    how these models mark a result, else the last non-empty line. Worked solutions end with the result (last bold);
    replies to fact questions open with it and then add detail (first bold, answer_first=True)."""
    lines = [ln.strip() for ln in (reply or "").splitlines() if ln.strip()]
    for i in range(len(lines) - 1, -1, -1):
        m = re.match(r"[\W_]*answer[\W_]*?:[\s*_]*(.*)", lines[i], re.IGNORECASE)
        if m:
            return m.group(1) or (lines[i + 1] if i + 1 < len(lines) else ""), True
    bold = [b for b in re.findall(r"\*\*(.+?)\*\*", reply or "") if not b.rstrip().endswith(":")]
    return (bold[0 if answer_first else -1] if bold else lines[-1] if lines else ""), False


def cut_off(r: RunResult) -> bool:
    """Did the FINAL reply hit the output limit? (An earlier round hitting it does not spoil the answer.)"""
    return r.truncated and (not r.output_tokens or r.output_tokens[-1] >= MAX_OUTPUT)


def normalize(text: str) -> str:
    text = re.sub(r"(?<=\d)(?:,|\{,\}|\\,)(?=\d{3})", "", text)
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return " ".join(re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text))


def is_correct(question: dict, answer: str) -> bool:
    if question["type"] == "number":
        clean = re.sub(r"(?<=\d)(?:,|\{,\}|\\,)(?=\d{3})", "", answer.replace("−", "-"))
        numbers = re.findall(r"-?\d+(?:\.\d+)?", clean.split("=")[-1])
        return bool(numbers) and math.isclose(float(numbers[0]), float(question["answers"][0]), rel_tol=0, abs_tol=1e-6)
    given = f" {normalize(answer)} "
    if "choices" in question:  # naming several options is not an answer
        named = [c for c in question["choices"] if f" {normalize(c)} " in given]
        return named == question["answers"]
    return any(f" {normalize(a)} " in given for a in question["answers"])


def score(question: dict, r: RunResult) -> dict:
    answer, had_line = extract_answer(r.final_answer, answer_first=question["category"] == "lookup")
    # A reply that was cut off only counts if it had already reached its Answer line.
    finished = r.stop_reason == "answer" and (had_line or not cut_off(r))
    correct = finished and is_correct(question, answer)
    evidence = None
    if question["category"] == "lookup" and r.calls:
        evidence = any(question["evidence"] in p["text"] for c in r.calls if c.name == "search_docs" and not c.error
                       for p in json.loads(c.result)["results"])
    return {"correct": correct, "answer": answer, "had_answer_line": had_line,
            "evidence_returned": evidence, "failure": None if correct else failure(question, r)}


def failure(question: dict, r: RunResult) -> str:
    """Where a wrong answer went wrong. `*_result_misused`: the right result came back but the answer was wrong."""
    if r.stop_reason != "answer":
        return r.stop_reason
    if cut_off(r):
        return "ran_too_long"
    wanted = {"arithmetic": "calculator", "lookup": "search_docs"}.get(question["category"])
    if r.mode_tools == 0 or wanted is None:
        return "wrong_answer"
    calls = [c for c in r.calls if c.name == wanted]
    if not calls:
        return "tool_not_used"
    if question["category"] == "lookup":
        good = any(question["evidence"] in p["text"] for c in calls if not c.error for p in json.loads(c.result)["results"])
    else:
        good = any(not c.error and "result" in (d := json.loads(c.result)) and
                   math.isclose(d["result"], float(question["answers"][0]), rel_tol=0, abs_tol=1e-6) for c in calls)
    return "result_misused" if good else "bad_tool_call"


# ---------- summary ----------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion; behaves well for small n and near 0% or 100%."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float]:
    """Exact paired test on shared questions: (only a right, only b right, p-value)."""
    ids = a.keys() & b.keys()
    x, y = sum(a[i] and not b[i] for i in ids), sum(b[i] and not a[i] for i in ids)
    n = x + y
    return x, y, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0


def majority(rows: list[dict]) -> dict[str, bool]:
    """One verdict per question: right in more than half of its repeats. Repeats are not independent
    evidence, so the statistics use questions, not runs, as the sample size."""
    votes = defaultdict(list)
    for r in rows:
        votes[r["case_id"]].append(r["correct"])
    return {i: sum(v) * 2 > len(v) for i, v in votes.items()}


def unstable(rows: list[dict]) -> int:
    """Questions whose repeats disagree on right or wrong."""
    seen = defaultdict(set)
    for r in rows:
        seen[r["case_id"]].add(r["correct"])
    return sum(len(v) > 1 for v in seen.values())


def summarize(rows: list[dict]) -> None:
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["mode"]].append(r)
    print("\nOne verdict per question (majority of its repeats). run% = accuracy over all individual runs.")
    print(f"\n{'condition':<26}{'category':<12}{'correct':>9}{'%':>6}{'95% CI':>12}{'run%':>6}{'unstable':>10}{'avg s':>8}{'out tok':>9}")
    for (model, mode), g in sorted(groups.items()):
        for cat in CATEGORIES + ["ALL"]:
            c = [r for r in g if cat in (r["category"], "ALL")]
            if not c:
                continue
            verdicts, runs = majority(c), len(c)
            k, n = sum(verdicts.values()), len(verdicts)
            lo, hi = wilson(k, n)
            print(f"{model + ' ' + mode:<26}{cat:<12}{f'{k}/{n}':>9}{100 * k / n:>6.0f}{f'{100 * lo:.0f}-{100 * hi:.0f}':>12}"
                  f"{100 * sum(r['correct'] for r in c) / runs:>6.0f}{unstable(c):>10}"
                  f"{sum(r['latency_s'] for r in c) / runs:>8.1f}{sum(sum(r['output_tokens']) for r in c) / runs:>9.0f}")
        fails = Counter((r["category"], r["failure"]) for r in g if r["failure"])
        print("   failures (runs):", ", ".join(f"{c}/{f} {n}" for (c, f), n in sorted(fails.items())) or "none",
              f"| no Answer line: {sum(not r['had_answer_line'] for r in g)} "
              f"(scored correct anyway: {sum(r['correct'] and not r['had_answer_line'] for r in g)}) | truncated: {sum(r['truncated'] for r in g)} "
              f"| runs over the call limit: {sum(r['dropped_calls'] > 0 for r in g)}")
    big = (resolve("big"), "none")
    for small in sorted(g for g in groups if g[0] != big[0] and g[1] != "none"):
        if big not in groups:
            break
        print(f"\n{small[0]} {small[1]} vs {big[0]} without tools (same questions):")
        for cat in CATEGORIES:
            a, b = (majority([r for r in groups[g] if r["category"] == cat]) for g in (small, big))
            x, y, p = mcnemar(a, b)
            print(f"  {cat:<12} only smaller right: {x:<3} only big right: {y:<3} p={p:.3f}")


def rescore(rows: list[dict]) -> list[dict]:
    """Apply the current scoring rules to saved replies, the same way for every condition."""
    banks = {name: {q["id"]: q for q in load_questions(Corpus(name))} for name in {r["corpus"] for r in rows}}
    out = []
    for r in rows:
        result = RunResult(final_answer=r["final_answer"], calls=[ToolCall(**c) for c in r["calls"]],
                           stop_reason=r["stop_reason"], truncated=r["truncated"], output_tokens=r["output_tokens"],
                           mode_tools=0 if r["mode"] == "none" else len(TOOLS))
        out.append({**r, **score(banks[r["corpus"]][r["case_id"]], result)})
    return out


# ---------- running ----------

def is_garbled_call(stop_reason: str, error: str | None) -> bool:
    """Ollama reports a tool call it cannot parse as a server error, but it is the model's mistake:
    it counts as a wrong answer and gets no second try."""
    return stop_reason == "engine_error" and "syntax error" in (error or "").lower()


def load_rows(paths: list[Path]) -> list[dict]:
    """Read result files, skipping a last line that was cut short by an interruption."""
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"skipping an incomplete line in {path.name}")
                continue
            if is_garbled_call(row["stop_reason"], row.get("error")):
                row["stop_reason"] = "garbled_tool_call"
            if row["stop_reason"] != "engine_error":  # a real engine failure is not an answer
                rows.append(row)
    return rows


def finished(rows: list[dict]) -> set[tuple]:
    """Answers that need not be asked again. Engine errors are asked again."""
    return {(r["model"], r["mode"], r["corpus"], r["think"], r["case_id"], r["repeat"])
            for r in rows if r["stop_reason"] != "engine_error"}


def run_with_retry(*args, attempts: int = 4, wait_s: float = 15, **kwargs) -> RunResult:
    """Retry engine errors, e.g. a connection dropped while the laptop slept."""
    for i in range(attempts):
        r = run(*args, **kwargs)
        if is_garbled_call(r.stop_reason, r.error):
            r.stop_reason = "garbled_tool_call"
        if r.stop_reason != "engine_error":
            break
        print(f"engine error, attempt {i + 1}/{attempts}: {r.error}", flush=True)
        if i + 1 < attempts:
            time.sleep(wait_s)
    return r


def ollama_version() -> str:
    return subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()


def load_questions(corpus: Corpus) -> list[dict]:
    qs = []
    for name in ("arithmetic", "reasoning"):
        qs += json.loads((ROOT / "questions" / f"{name}.json").read_text(encoding="utf-8"))
    return qs + corpus.questions()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["small", "big"], help="tiny, small, medium, big, or any Ollama tag")
    p.add_argument("--modes", nargs="+", choices=list(SYSTEM), default=["none", "native"],
                   help="none = no tools, native = tools, directed = tools + told to search first")
    p.add_argument("--corpus", default="wiki", help="document set: a folder name in corpora/")
    p.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    p.add_argument("--cases", nargs="+", help="only these question ids")
    p.add_argument("--think", action="store_true", help="enable thinking mode (slower)")
    p.add_argument("--repeats", type=int, default=3,
                   help="runs per question, each with its own seed")
    p.add_argument("--first-repeat", type=int, default=0, help="continue an earlier run: 1 = start at the second repeat")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--fresh", action="store_true", help="ignore saved answers instead of continuing from them")
    p.add_argument("--only-repeat", type=int, help="with --summary: use just this repeat (0 = first pass)")
    p.add_argument("--summary", nargs="+", type=Path, help="rescore and summarize existing result files instead of running")
    a = p.parse_args()

    if a.summary:
        rows = rescore(load_rows(a.summary))
        return summarize([r for r in rows if a.only_repeat is None or r["repeat"] == a.only_repeat])

    corpus = Corpus(a.corpus)
    REGISTRY["search_docs"] = corpus.search_docs
    questions = [q for q in load_questions(corpus) if q["category"] in a.categories and (not a.cases or q["id"] in a.cases)]
    if not questions:
        p.error("no questions match")
    OUT.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    path = OUT / f"{run_id}.jsonl"
    lock = open(OUT / ".lock", "w")  # held until this process exits
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another experiment is already running; its answers are being saved, so there is nothing to restart")
    done = set() if a.fresh else finished(load_rows(sorted(OUT.glob("*.jsonl"))))
    wanted = [(resolve(m), mode, a.corpus, a.think, q["id"], rep) for m in a.models for mode in a.modes
              for rep in range(a.first_repeat, a.first_repeat + a.repeats) for q in questions]
    total, rows = sum(w not in done for w in wanted), []
    print(f"{len(wanted) - total} of {len(wanted)} answers already saved")
    if not total:
        return
    print(f"{total} runs, documents: {a.corpus} -> {path}")
    models = [resolve(m) for m in a.models]
    digests = {m.model: m.digest for m in ollama.list().models}
    (OUT / f"{run_id}.meta.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(a).items()}, "models": {m: digests.get(m) for m in models},
        "ollama": ollama_version(), "sampling": SAMPLING, "prompt": PROMPT, "system": SYSTEM}, indent=2))
    failed = 0
    with path.open("w") as f:
        for model in models:
            if all(w in done for w in wanted if w[0] == model):
                continue
            run(model, "Say hi.", [], mode="none", num_ctx=a.num_ctx, think=a.think)  # load it, so timing is fair
            for mode in a.modes:
                tools = [] if mode == "none" else TOOLS
                for rep, q in ((rep, q) for rep in range(a.first_repeat, a.first_repeat + a.repeats) for q in questions):
                    if (model, mode, a.corpus, a.think, q["id"], rep) in done:
                        continue
                    r = run_with_retry(model, q["prompt"], tools, mode="native" if tools else "none", num_ctx=a.num_ctx, think=a.think,
                            seed=42 + rep, sampling=SAMPLING, max_output_tokens=MAX_OUTPUT,
                            system=SYSTEM[mode])
                    s = score(q, r)
                    row = {"run_id": run_id, "model": model, "mode": mode, "corpus": a.corpus, "think": a.think,
                           "repeat": rep, "case_id": q["id"], "category": q["category"], "level": q.get("level"),
                           "prompt": q["prompt"], "expected": q["answers"], **s,
                           "calls": [asdict(c) for c in r.calls], "steps": r.steps, "stop_reason": r.stop_reason,
                           "truncated": r.truncated, "dropped_calls": r.dropped_calls, "error": r.error, "latency_s": round(r.latency_s, 3),
                           "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens,
                           "ctx_near_limit": max(r.prompt_tokens or [0]) + max(r.output_tokens or [0]) >= 0.9 * a.num_ctx,
                           "final_answer": r.final_answer, "messages": r.messages}
                    if r.stop_reason == "engine_error":
                        failed += 1
                        if failed >= 3:
                            sys.exit("3 questions in a row failed. Is Ollama running? Run the same command to continue.")
                        continue  # not saved, so the next run asks it again
                    failed = 0
                    rows.append(row)
                    f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"[{len(rows)}/{total}] {'PASS' if s['correct'] else 'FAIL'} {model} {mode:<6} {q['id']} "
                          f"got={s['answer'][:40]!r} want={q['answers'][0]!r} calls={[c.name for c in r.calls]} "
                          f"{r.latency_s:.1f}s" + (f" ERROR {r.error}" if r.error else ""), flush=True)
    summarize(rows)
    if len(rows) < total:
        print(f"\nWARNING: {total - len(rows)} answers are missing because of engine errors. Run the same command again.")
    if any(r["ctx_near_limit"] for r in rows):
        print("\nWARNING: some runs came close to the context limit; raise --num-ctx.")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
