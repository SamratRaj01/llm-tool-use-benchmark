# Findings: small model with tools vs big model without

**Final, 2026-12-16.** 1,200 answers: 60 questions (20 per category), each asked 3 times per condition. A question counts as
correct if at least 2 of its 3 answers are. These results replace the earlier first-pass numbers.
Tables: `python experiment.py --summary results/experiment/*.jsonl`. Charts: `python charts.py`.

## In short
1. **The 4B with tools scored higher than the 9B without: 57 vs 50 of 60.** The overall gap is not conclusive (p = 0.092).
   On lookup it is clear: 20 vs 12 of 20 (p = 0.008).
2. **The 2B with tools did not keep up with the 9B without: 32 vs 50** (p < 0.001). It matched it on arithmetic only (18 vs 18).
3. **Tools helped the 4B (44 to 57, p = 0.002) and the 9B (50 to 60, p = 0.002).** The 2B's gain, 28 to 32, could be
   chance (p = 0.42).
4. **The 2B's lookup problem was mostly not searching.** Told to search first, it went from 2 to 13 of 20 (p = 0.001).

So a smaller model with tools can match a bigger one without, but only if it is good enough at deciding when to use them.

## Results
![Scores](../results/figures/main_scores.png)

| | Arithmetic | Lookup | Reasoning | Total | 95% interval | Avg. time |
|---|---|---|---|---|---|---|
| 2B, no tools | 9/20 | 3/20 | 16/20 | 28/60 (47%) | 35-59% | 18.7 s |
| 2B, tools | 18/20 | 2/20 | 12/20 | 32/60 (53%) | 41-65% | 17.6 s |
| 4B, no tools | 17/20 | 7/20 | 20/20 | 44/60 (73%) | 61-83% | 16.1 s |
| **4B, tools** | 17/20 | 20/20 | 20/20 | **57/60 (95%)** | 86-98% | 12.0 s |
| 9B, no tools | 18/20 | 12/20 | 20/20 | 50/60 (83%) | 72-91% | 31.9 s |
| 9B, tools | 20/20 | 20/20 | 20/20 | 60/60 (100%) | 94-100% | 11.3 s |

### Comparisons on the same questions
"Only A" = questions that only A got right. Exact McNemar tests, not corrected for making several comparisons.

| A vs B | Category | A | B | Only A | Only B | p |
|---|---|---|---|---|---|---|
| 4B tools vs 9B no tools | All | 57 | 50 | 10 | 3 | 0.092 |
| | Lookup | 20 | 12 | 8 | 0 | 0.008 |
| | Arithmetic | 17 | 18 | 2 | 3 | 1.0 |
| 2B tools vs 9B no tools | All | 32 | 50 | 2 | 20 | <0.001 |
| | Lookup | 2 | 12 | 0 | 10 | 0.002 |
| | Arithmetic | 18 | 18 | 2 | 2 | 1.0 |
| | Reasoning | 12 | 20 | 0 | 8 | 0.008 |
| 2B tools vs no tools | All | 32 | 28 | 9 | 5 | 0.42 |
| | Arithmetic | 18 | 9 | 9 | 0 | 0.004 |
| | Reasoning | 12 | 16 | 0 | 4 | 0.125 |
| 4B tools vs no tools | All | 57 | 44 | 15 | 2 | 0.002 |
| 9B tools vs no tools | All | 60 | 50 | 10 | 0 | 0.002 |
| 4B tools vs 9B tools | All | 57 | 60 | 0 | 3 | 0.25 |

## Hypotheses (set before the run, for the 2B and 9B)
| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: 2B with tools scores at least as high as 9B without, on arithmetic and lookup | Arithmetic: tied. Lookup: no | 18 vs 18; 2 vs 12 |
| H2: tools help the 2B more than the 9B | Not supported overall | 2B +4, 9B +10. Arithmetic alone: +9 vs +2 |
| H3: tools change reasoning little | Holds for the 9B, unclear for the 2B | 9B 20 to 20; 2B 16 to 12 |

The 4B was added after seeing first-pass results, so its results are exploratory. A tie on 20 questions does not prove two
models are equal, and scores near 20/20 leave no room to show a difference.

## Why: using tools is a skill of its own
Individual answers, 60 per cell:

| | Used the calculator (arithmetic) | Searched (lookup) | Correct when it searched |
|---|---|---|---|
| 2B | 58/60 | 6/60 | 3/6 (5/6 read by hand, see below) |
| 2B, told to search | - | 39/60 | 36/39 |
| 4B | 34/60 | 57/60 | 56/57 |
| 4B, told to search | - | 60/60 | 58/60 |
| 9B | 60/60 | 57/60 | 57/57 |

- **2B:** uses the calculator but trusts its memory for facts.
- **4B:** searches well but often does arithmetic itself. All 7 of its wrong arithmetic answers with tools came without the
  calculator; with it, 34 of 34 were right. That is why tools did not raise its arithmetic score.
  It used the calculator in 24 of 24 answers to one-step sums (`a * b`) but only 10 of 36 to multi-step ones, where it wrote
  the steps out in text. A likely cause, not tested: the prompt allows working "step by step". The 2B and 9B had the same
  prompt and did use the calculator.
- **9B:** used the right tool nearly every time.
- **Reasoning:** no model called a tool. The 2B's drop there may be chance, or an effect of simply being offered tools.

## Follow-up: told to search first (lookup only)
![Follow-up](../results/figures/main_lookup_directed.png)

The 2B rose from 2 to 13 of 20, level with the 9B without tools (12). It still skipped the search in 21 of 60 answers, and
half its answers (30 of 60) hit the limit on tool calls, so it averaged 62 s per answer. The 4B already searched, so the
instruction changed nothing meaningful (20 vs 19).

## Consistency and speed
Questions with the same verdict in all 3 answers: 2B 42 without tools, 39 with; 4B 51 and 55; 9B 55 and 60.
**Tools made the two larger models somewhat more consistent, but not the 2B.** (Not tested for significance.)

![Speed](../results/figures/main_speed.png)

With tools, the 4B and 9B took about 12 s and 11 s per answer, against 32 s for the 9B without. The smaller model's practical
advantage is therefore memory, not speed: when the 9B fits and has tools, it did at least as well in every category.

## Method notes and limitations
- Settings, questions and checks: [design](superpowers/specs/2026-12-16-small-with-tools-vs-big-design.md).
- **Two known scoring mistakes, left in.** Replies without an `Answer:` line are scored by their bold text. In two answers of
  the 2B with tools (l01 and l19, second repeat) the rule picked the wrong bold phrase although the reply was right.
  Correcting them by hand gives 34/60 instead of 32 and lookup 4/20 instead of 2. No conclusion changes: vs 9B without tools
  p < 0.001, vs 2B without tools p = 0.21, told to search vs not p = 0.004. The rule was not changed again because the
  results were already known.
- The scoring rules had already changed twice during the run, after looking into wrong answers. All saved answers are scored
  with the same rules.
- A tool call too garbled for Ollama to parse counts as wrong, with no retry.
- About 16 of the 60 questions were used for checks or for choosing settings before the run. Neither questions nor settings
  were chosen by which model got them right.
- The search tool is good by design: it had to find every answer before the run. Real search is messier.
- A reply cut off at 4,096 tokens counts as wrong unless it had given its answer line. This affected 6 answers of the 9B
  without tools.
- The 2B sometimes loops, repeating tool calls until it hits the limit. This is counted as model behaviour.
- One model family and small question sets. Timings are approximate because other work ran on the same Mac.
