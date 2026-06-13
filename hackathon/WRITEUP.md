# AIOPL Submission — Domain‑Specialized Financial‑Research Agent

**What it is.** An AI agent that answers enterprise financial‑research questions — SEC‑filing facts,
financial‑metric calculations, M&A deal terms, guidance beat/miss — by wrapping a small, low‑cost
model (`gpt‑5.4‑nano`) in a **deterministic, code‑driven orchestration layer** that fetches the real
facts, computes, and self‑checks its work. It preserves the contract `run_batch(list[str]) → list[str]`.

## Thesis / strategy
The organizer's baseline is a single LLM call with a strong prompt. We measured it and found the task
is **knowledge‑bound, not prompt‑bound** — a small model fails not because of phrasing but because it
doesn't *know* the exact figures (a company's FY2024 revenue, a deal's premium, a board nominee). Any
two teams can write the same prompt; the winner is whoever **feeds the model the right facts and
verifies the output**. So our strategy is to **move the intelligence out of the model and into the
harness**: retrieval, computation, and verification are done deterministically in our code, so a cheap
model "punches above its weight" — and the system behaves identically on any model.

## Architecture (Pattern A — orchestration in code; the model never calls tools)

Per question, inside `run_batch`:

```
question
  → RETRIEVE   SEC EDGAR XBRL facts (ticker + company-name→CIK) + Tavily web search   [free, cached]
  → COMPOSE    one prompt = analyst system prompt + retrieved "Context:" + question
  → ANSWER     single gpt-5.4-nano call (temperature 0)
  → VERIFY → REFINE   bounded agentic loop: the model reviews its own draft, names what's
                      missing, fires a focused re-query, and completes the answer (capped by MAX_STEPS)
  → APPEND     exact reported SEC figures attached to the answer
  → answer string
```

**Components**
- `agent.py` — the agent + the bounded verify→refine loop (the orchestration).
- `retrieval.py` — SEC EDGAR (XBRL company‑facts, no API key) + Tavily web search + disk cache; never raises.
- `runs/score_train.py` — eval‑first scoreboard that imports the **official `eval.py`** to score the 54 labeled questions.
- `make_submission.py` — produces the validated 77‑answer submission (with ordering/format checks).

## How we optimized (depth of optimization)
Fully **eval‑first and measured**: we built the official scorer into a local scoreboard, baselined it,
then improved **one lever at a time**, re‑measured, and versioned every step (`submissions/iteration1/2/3`):
1. **Retrieval (EDGAR + web)** — gives the model the facts it lacked.
2. **Exact‑figures appendix** — the rubric rewards precise numbers; the model tends to round, so we
   attach the exact reported figures.
3. **Bounded agentic verify→refine loop** — self‑checks coverage and re‑retrieves for gaps.
4. **De‑hedging** — failure analysis showed the model *refusing questions it had already answered*
   (demanding SEC citations it didn't need); we fixed the prompts to lead with the facts.

Each change was kept only if it raised the measured score, with explicit failure analysis driving the next step.

## Why it's reliable & enterprise‑ready
- **Model‑agnostic & robust:** all logic lives in our Python (no dependence on model tool‑calling), so
  it runs on any OpenAI‑compatible endpoint and **degrades gracefully** — a failed source returns
  empty context, never crashing the batch.
- **Grounded & auditable:** answers are built from real SEC EDGAR data and cited web facts, not the
  model's memory.
- **Cheap, cacheable, reproducible:** a small model + free retrieval + on‑disk caching → low,
  predictable cost and deterministic re‑runs — a realistic enterprise deployment profile.

## Honest scope
Local evaluation is only possible on the 54 labeled questions (the 23‑question test set is graded by
the host). Remaining hard cases are deep, multi‑step filing questions (e.g., decomposing a gross‑margin
change from 8‑Ks) where the next lever is full‑text filing retrieval — a clear, scoped next step.
