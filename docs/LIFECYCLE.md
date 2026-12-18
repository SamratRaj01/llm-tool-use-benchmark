# The lifecycle of a tool call

How a model that only generates text ends up "calling" a Python function, and what each layer does.
File references point to where each step happens in this project.

---

## 0. The one idea everything rests on

**An LLM is stateless.** It's a pure function: *text in → probabilities for the next token out.*
Its weights are frozen during inference, and nothing carries over between requests.

Everything that looks like memory, a session or agency comes from the code wrapped around the model:

| Layer | Job | Holds state? |
|---|---|---|
| **Model weights** | Predict the next token. Fine-tuned to write tool calls in a special format. | No (frozen) |
| **Inference engine** (Ollama) | Applies the chat template, runs prefill and decode, parses tool calls into JSON | Only a KV cache, as a speed optimization |
| **Context window** | Everything the model can see in one request (input + output tokens) | Rebuilt on every request |
| **Your loop** (`agent.py`) | Keeps the conversation, runs the functions, resends everything, decides when to stop | **Yes, all of it** |

An **agent** is all of this together: a model, some tools, and a loop in which *the model* chooses the next action and sees its result.

---

## 1. Where the ability comes from: training

A base model trained on internet text has no reason to output `<tool_call>{"name": ...}`.
Tool-calling models are **fine-tuned** on many transcripts of the form:

```
[tool list] → user asks → assistant: <tool_call>{...}</tool_call> → tool result → assistant answers
```

The training data includes cases with no tool needed, several tools, missing arguments and tool errors,
and is often followed by reinforcement learning that rewards correct calls. Emitting the format becomes a learned habit.

Consequences:
- Each model family has **its own format** (Qwen uses `<tool_call>…</tool_call>`, Llama 3.1 has its own special tokens, and so on).
  The engine must use the right template per model.
- Models without this training can still be *prompted* into it, with lower reliability. That's the `prompted` mode in this project.

---

## 2. The lifecycle, step by step

### Step 1: Your code builds the request (`agent.py → run()`)
```python
messages = [{"role": "system", ...}, {"role": "user", "content": prompt}]   # fresh list per run
ollama.chat(model, messages, tools=schemas, options={"temperature": 0, "num_ctx": 8192})
```
The tool **schemas** (name, description, JSON-schema parameters) come from `tools.py → CORE_SCHEMAS`.
The model sees only these schemas. It never sees your Python code.

### Step 2: The engine applies the chat template
Ollama renders the messages and tool schemas into **one long string**, in the exact format the model was trained on.
Roughly:
```
<|im_start|>system
...You may call functions. Available tools:
<tools>{"name": "get_weather", "parameters": {...}}</tools>
To call one, reply with <tool_call>{"name": ..., "arguments": ...}</tool_call>
<|im_end|>
<|im_start|>user
What's the weather in Tokyo?<|im_end|>
<|im_start|>assistant
```
(`ollama show <model> --template` shows the template for most models. Newer models like qwen3.5 use a built-in
"renderer/parser" instead of a visible template, but they do the same job.)

### Step 3: Prefill (the whole prompt goes in at once)
The model processes all *n* prompt tokens **in parallel** as an *n × d* matrix:
- Every token is projected into **Q = x·W_Q, K = x·W_K, V = x·W_V** at every layer.
- Attention scores **Q·Kᵀ** go through a **causal mask** (each token sees only itself and earlier tokens),
  then a softmax, then a weighted mix of **V**.
- All K and V vectors are stored: **prefill fills the KV cache.**

### Step 4: Decode (generate one token at a time)
Each new token depends on the previous one, so generation is sequential:
- Compute Q, K and V for **only the new token**.
- Attend its Q against **all cached K**, mix the cached V, and append the new K and V to the cache.
- Sample the next token and repeat.

The model writes something like:
```
<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call><|im_end|>
```
and the end-of-turn token stops generation. **The turn ends; the conversation does not.**

> **Why K and V can be cached, but not Q.** A past token's K and V never change (the causal mask means later tokens
> can't affect them, and the weights are frozen), and every future token needs them. A past token's Q was only used
> at its own step and is never needed again. You cache what is fixed *and* reused.
>
> **The KV cache is not memory.** Delete it and you get the same answer, only slower. Delete the messages and the model
> has forgotten everything. The text is the memory; the cache only saves recomputing it.

### Step 5: The engine parses the call
In **native** mode, Ollama detects the tool-call markers, parses the JSON and returns
`message.tool_calls = [{function: {name: "get_weather", arguments: {"city": "Tokyo"}}}]`.
It returns the response and **forgets everything**.

In **prompted** mode, there's no parser on Ollama's side, so `agent.py → parse_prompted_reply()` finds and validates the JSON
in the raw text. A reply it can't parse counts as **malformed**.

### Step 6: YOUR code executes the function (`tools.py → execute()`)
```python
fn = REGISTRY["get_weather"]       # string from the model → real Python function
result = fn(**{"city": "Tokyo"})   # unpack the arguments dict into keyword arguments
```
Neither the model nor Ollama can run code. This lookup is the only place where text becomes an action.
That's also why this is where you can log, validate, refuse (unknown tool → error message) and score.

### Step 7: Append both turns and resend everything
```python
messages.append(assistant_message_with_tool_calls)   # 1. the model's own call
messages.append({"role": "tool", "content": result, "tool_name": "get_weather"})   # 2. the result
```
Then call the model again with the **entire** list. The model has no memory of step 4.
It sees its own call and the result only because you sent them.

> **Common bug:** appending the tool result *without* the assistant's tool-call message. The model then sees a result
> for a call it never made.

With prefix caching, the engine reuses the KV cache for the unchanged prefix, so the next prefill only processes
the new tokens. That's a speedup only: the result is the same as recomputing.

### Step 8: Loop until the model answers in plain text
Each round, the model either asks for tools or gives a final answer (never both).
The loop stops on a plain-text reply, or when `max_steps` is reached so that a confused model can't loop forever.

```
user prompt ─► [template → prefill → decode] ─► tool call? ──no──► final answer
                          ▲                         │yes
                          │                         ▼
              append call + result ◄── your code runs the function
```

---

## 3. Context: the limited input space

- The context window covers **input + output** and is limited by the architecture:
  attention compute grows ~n², KV-cache memory grows with every token, and position handling is trained only up to a certain length.
- In an agent loop, every round resends the growing history. Tool schemas and tool results take up context quickly.
- **Ollama silently drops the oldest tokens** when `num_ctx` is exceeded, which can include the system prompt and the tool definitions.
  This project sets `num_ctx` explicitly and flags runs that come within 10% of it (`ctx_near_limit`).
- Long-running agents manage context by truncating tool results, summarizing old turns (compaction)
  or handing work to subagents with fresh context.

## 4. Isolation: why runs never share context

The engine is stateless, so **the context window is the `messages` list.** Two runs share context only if they
share the same Python list. `run()` builds a new list on every call. Pitfalls to avoid:
a global `messages`, a mutable default argument (`def run(messages=[])`), or `msgs = BASE` followed by `msgs.append(...)` (which mutates `BASE`).

## 5. How frontier models (Claude, GPT, Gemini) differ

The core mechanism is the same: fine-tuned call format, server-side parsing, client-side loop. The differences:
- **Hidden templates.** You get structured blocks back (e.g. `tool_use`) rather than raw text.
- **Large-scale RL** on long multi-step agentic tasks.
- **Constrained decoding ("strict" mode).** At each token, the engine blocks any token that would break the JSON schema,
  so invalid calls are impossible. Open engines can do this too (llama.cpp grammars, vLLM guided decoding, Ollama `format=`).
- **Server-side tools** (web search, code execution) move part of the loop onto the provider's servers.
- **Chat apps** (claude.ai, ChatGPT) store each conversation in a database and resend it on every message. The "session" lives in the app, never in the model.

---

## 6. What this project measures

Since you own the loop, every step above can be observed. `evaluate.py` scores each run on:

| Metric | Question |
|---|---|
| `selection_ok` | Did it call the right tools, and no others (including *no* tool when none is needed)? |
| `args_ok` | Were the arguments correct? |
| `answer_ok` | Did the final answer contain the right facts from the tool results? |
| `clarify_ok` | When information was missing, did it ask instead of guessing? |
| `hallucinated_tool` | Did it call a tool that doesn't exist? |
| `malformed` | Did it produce an unparseable call? (mostly prompted mode) |
| `steps`, `latency_s`, `prefill_s`/`decode_s`, tokens | Cost of the run |

Experiment variables: **model**, **mode** (native vs prompted), **number of tools** (distractors), temperature and thinking on/off.
