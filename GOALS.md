# Project goals

**Current question (since 2026-12-16):** can a small model with tools match or beat a model over 4x its size without
tools? Hypotheses and method are in
[the design](docs/superpowers/specs/2026-12-16-small-with-tools-vs-big-design.md).

- [x] Swappable models and documents
- [x] 60 questions, checked before any model saw them
- [x] Runner and scoring
- [x] First pass, 2B and 9B ([findings](docs/FINDINGS.md))
- [x] 4B model, follow-up condition, repeats 2 and 3 (`./run_all.sh`)
- [x] Charts (`python charts.py`) and final findings
- [ ] Report, with failure examples

Everything below is the earlier native vs prompted plan, kept as background.

---

# Earlier goals

## Research question

**How well do open-source LLMs running locally call tools, and how much of that ability comes from the model's
tool-call fine-tuning (native mode) versus the prompt alone (prompted mode)?**

## 1. Understanding goals (theory)

Be able to explain, in my own words:

- [x] Why an LLM never runs a function itself: it only writes text, and the surrounding code acts on it
- [x] Where tool calling comes from (fine-tuning on tool-use transcripts) and why each model family has its own format
- [x] The role of each layer: model weights, inference engine (chat template + parser), context window, the agent loop
- [x] What an agent is: a model plus tools plus a loop in which the model chooses the actions
- [x] Statelessness: the conversation lives in the `messages` list (or the app's database), never in the model
- [x] Attention basics: Q, K, V, the causal mask, prefill vs decode
- [x] Why the KV cache stores K and V but not Q, and why it's an optimization rather than memory
- [x] Context limits: why they exist, and how silent truncation can corrupt an experiment
- [x] How frontier models differ (RL at scale, constrained decoding, server-side tools)

Reference: [docs/LIFECYCLE.md](docs/LIFECYCLE.md)

## 2. Experiment goals

Measure, for each model and condition:

| Capability | Metric | Test category |
|---|---|---|
| Picks the right tool | `selection_ok` | single, parallel, chain |
| Gives correct arguments | `args_ok` | single, parallel, chain |
| Uses tool results correctly | `answer_ok` | single, parallel |
| Knows when **not** to call a tool | `selection_ok` on no-tool cases | no_tool |
| Asks instead of guessing | `clarify_ok` | missing_args |
| Handles tool errors | `success` | tool_error |
| Doesn't make things up | `hallucinated_tool`, `fabricated_result` | all |
| Produces valid calls | `malformed` | all (mostly prompted) |
| Cost | latency, steps, prefill/decode tokens | all |

### Independent variables
- [x] **Mode:** native (`tools=`) vs prompted (tools in the system prompt, JSON parsed by us)
- [x] **Number of tools:** 6 vs 18 (12 decoy tools)
- [ ] **Model:** at least 2–3 models (e.g. `qwen3.5:9b`, `llama3.1:8b`, plus one smaller model)
- [ ] **Thinking mode:** on vs off (`--think`)
- [ ] *(optional)* model size within one family, or constrained decoding via `format=`

### Hypotheses
- **H1:** Native mode is more reliable than prompted mode, and the gap grows with more tools.
- **H2:** Accuracy drops as the number of tools grows, especially for smaller models.
- **H3:** Models are worse at *not* acting (missing args, no-tool cases) than at choosing the right tool.

### Controls (already built into the code)
- `temperature=0` and a fixed seed, for repeatable runs
- A fresh `messages` list per test case, so no context leaks between cases
- An explicit `num_ctx`, with runs near the limit flagged
- Distractor tools added in a fixed order

## 3. Deliverables

- [x] Working agent loop with native and prompted modes (`agent.py`)
- [x] Tool set with decoys (`tools.py`)
- [x] Labelled test set, 21 cases (`testset.json`)
- [x] Evaluator, logging and charts (`evaluate.py`, `analyze.py`)
- [x] Lifecycle write-up (`docs/LIFECYCLE.md`)
- [ ] Larger test set: at least 5 cases per category, especially `missing_args` and `parallel`
- [ ] Full runs across all chosen models and conditions
- [ ] Results analysis: tables, charts, failure examples with transcripts
- [ ] Final report: method, results, discussion of H1–H3, limitations
- [ ] *(add any course-specific requirements here)*

## 4. Status: first pilot run (2026-12-12)

`qwen3.5:9b`, 21 cases, temperature 0:

| Mode | 6 tools | 18 tools |
|---|---|---|
| native | 90% | 90% |
| prompted | 95% | 81% |

Early observations (small sample, not yet conclusions):
- Native mode **guesses missing arguments** (made up a city; assumed EUR as the target currency).
- Prompted mode **degrades with 18 tools**: it failed all parallel cases and sometimes **fabricated tool results**.
- Supports H2 for prompted mode and H3 for native mode. H1 is mixed so far.
