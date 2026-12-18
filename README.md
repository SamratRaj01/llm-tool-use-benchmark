# Can a small model with tools beat a big model without them?

**Findings: [docs/FINDINGS.md](docs/FINDINGS.md)**

We compare `qwen3.5` 2B, 4B and 9B, each with and without tools, on 60 questions: arithmetic, fact lookup and reasoning.
Design: [docs/superpowers/specs/2026-12-16-small-with-tools-vs-big-design.md](docs/superpowers/specs/2026-12-16-small-with-tools-vs-big-design.md).

```bash
python models.py                                   # model sizes, and which are installed
python experiment.py --cases a01 l01 r01           # quick check
python experiment.py                               # 2B and 9B: 4 conditions x 60 questions x 3 repeats
./run_all.sh                                       # everything still missing, including 4B and the follow-up
python experiment.py --models tiny medium          # other sizes
python experiment.py --summary results/experiment/<run_id>.jsonl
python charts.py                                   # charts, in results/figures/main_*.png
python -m pytest                                   # tests
```

**Interrupted?** Run the same command again. Every answer is saved as it finishes, and saved answers are skipped.
If you change a prompt, setting or question, move the old files out of `results/experiment/` first (or use `--fresh`).

**Swap the documents.** A document set is a folder, `corpora/<name>/`:
1. Put `.txt` or `.md` files in `corpora/<name>/docs/`, or run `python fetch_wiki.py <name> "Title 1" "Title 2"`.
2. Write `corpora/<name>/questions.json` in the same format as `corpora/wiki/questions.json`. `evidence` is an exact
   quote from the document, and ids must not clash with the `a..` and `r..` questions.
3. Run `python corpus.py <name>` to check that search finds every answer, then `python experiment.py --corpus <name>`.

| File | What it is |
|---|---|
| `experiment.py` | Runner, scoring, confidence intervals, failure types |
| `charts.py` | Charts |
| `models.py` | Model sizes |
| `corpus.py`, `fetch_wiki.py` | Document search (BM25) and the Wikipedia downloader |
| `questions/build.py` | Builds and verifies the arithmetic and reasoning questions |

Wikipedia text is CC BY-SA 4.0; exact revisions are in `corpora/wiki/sources.json`.

---

# Background: the earlier tool-calling pilot (native vs prompted)

How well do open models running locally on Ollama call tools: picking the right tool, giving correct arguments,
knowing when *not* to call one, and asking when information is missing? And how much of that ability comes from
the model's tool-call **fine-tuning** (native mode) versus **the prompt** (prompted mode)?

For the theory (chat templates, prefill/decode, KV cache, the agent loop), see [docs/LIFECYCLE.md](docs/LIFECYCLE.md).
For goals, hypotheses and progress, see [GOALS.md](GOALS.md).

## Setup

```bash
# Ollama must be running (the menu-bar app, or `ollama serve`)
ollama pull qwen3.5:9b          # already installed; add more models to compare, e.g.
ollama pull llama3.1:8b

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# one prompt, printing the full trace
python agent.py "Email Alice the current weather in Paris."
python agent.py "What's the weather like?" --mode prompted

# the experiment
python evaluate.py --models qwen3.5:9b llama3.1:8b --modes native prompted --distractors 0 6 12
python evaluate.py --cases s1 c1 x1                     # quick smoke test

# tables + charts from all results/*.jsonl
python analyze.py
```

## Files

| File | What it is |
|---|---|
| `tools.py` | Tool functions (deterministic fake data), their JSON schemas, 12 distractor tools, `execute()` |
| `agent.py` | The agent loop, in `native` mode (`tools=`) and `prompted` mode (tools in the system prompt, JSON parsed by us) |
| `testset.json` | 21 labelled cases: `single`, `parallel`, `chain`, `no_tool`, `missing_args`, `tool_error` |
| `evaluate.py` | Runs models × modes × tool counts, scores each run, writes `results/<run_id>.jsonl` |
| `analyze.py` | `results/summary.csv`, `results/by_category.csv`, charts in `results/figures/` |
| `docs/LIFECYCLE.md` | The lifecycle of a tool call, layer by layer |

## Experimental controls

- `temperature=0`, fixed `seed`, so runs are repeatable (`--repeats N --temperature 0.7` measures variance instead).
- A **fresh `messages` list per test case**, so no context leaks between cases.
- An explicit `num_ctx` (default 8192); runs near the limit are flagged (`ctx_near_limit`) because Ollama truncates silently.
- Thinking mode is **off** by default (`--think` turns it on); treat it as its own variable.
- Distractor tools are added in a fixed order, so "18 tools" always means the same 18.

## Extending

- **New tool:** add a function and a schema in `tools.py` and register it in `REGISTRY`.
- **New test case:** add an entry to `testset.json`. Arguments are matched as a *subset* (only the keys you list are checked).
- **New condition** (e.g. a different system prompt, or constrained decoding with `format=`): add a mode in `agent.py → run()`.
