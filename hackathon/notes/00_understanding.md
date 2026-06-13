# IronLabs AI Hackathon (AIOPL track) — What We Need To Achieve

_Last updated: 2026-06-13, ~12:55 PM IST_

## TL;DR
Build/optimize an AI agent that answers **77 financial-analysis questions** (about SEC
filings, financial metrics, company facts). Submit a **JSON array of 77 answer strings**
to Kaggle (+ push the agent code to GitHub). You're scored by `eval.py`, a **keyword/number
recall rubric** — answers that contain the right facts, numbers, and domain keywords win.

## Deadline
- **Final submission: Jun 13, 2026, 11:55 PM IST** (~11 hours from now).
- NOTE: the Overview tab briefly showed "2:00 PM" earlier; the live banner now says 11:55 PM.
  Organizers can change it — re-check the banner periodically.

## The Task / Domain
- Domain = **equity research / SEC filings / corporate finance**.
- Questions are short, specific, multi-type. Real examples:
  - "Who is the current CFO of Airbnb (NASDAQ: ABNB)?" (factual)
  - "What is Shift4's vendor concentration risk as of Dec 31, 2024?" (qualitative/filing)
  - "Calculate the inventory turnover for US Steel in FY2024." (numeric calculation)
  - "Does Workday report a gross or net retention metric? If so, provide the definition." (definitional)

## The Data (in hackathon/data/iron-labs-ai-hackathon/)
| File | Content | Notes |
|---|---|---|
| `train.json` | 54 items, each `{input, answer}` | `answer` = the **rubric** (JSON array of `{operator, criteria}`). These are our **labeled dev set**. |
| `test.json` | 23 items, each `{input}` only | Hidden answers. The real (private) test. |
| `submission_example.json` | 77 placeholder strings | 54 + 23 = **77** → we submit answers for **train + test combined**. |
| `agent.py` | Reference agent | IronLabs SLM, single call, no tools. |
| `eval.py` | The scorer | See below. |

**Submission = 77 answer strings, same order as submission_example.json (train Q1–54, then test Q55–77 — strong assumption, verify).** We can locally measure quality on the 54 train items (we have their rubrics); the 23 test items are the hidden graded set.

## How Scoring Works (eval.py decoded)
`score(expected, predicted)` where `expected` is a JSON array of `{operator, criteria}`:
- It collects all `criteria` strings. **The `operator` field (`correctness`/`contradiction`) is IGNORED** by the provided scorer — every criterion is treated as "should appear in the answer."
- Per criterion:
  - **Numeric criteria** (contains a number/%/x/million/etc.): matched if **any** of those numbers appears in the prediction. (lenient)
  - **Qualitative criteria**: matched if **≥50% of the "long" words (len > 5 chars)** appear as substrings in the prediction.
- **Score = fraction of criteria matched.** Overall = mean across questions.

### What this means strategically
1. The metric is **fact/keyword recall**, not exact match. No length penalty.
2. **Comprehensive, fact-dense, number-rich answers score higher** — exactly what the reference prompt pushes.
3. For numeric Qs, **get the exact number right** and print it plainly (e.g. `32.82%`, `$1,234.56`, `10x`).
4. **Do NOT overfit to train keywords** — the 23 test rubrics are hidden, so we need genuinely correct, thorough answers that generalize.
5. Caveat: the *judges* may apply the fuller FABv2 rubric (where `contradiction` actually penalizes). Aim for真 correctness, not keyword stuffing.

## The Reference Agent (given)
- `MODEL = "qwen/qwen3.5-9b"` via IronLabs endpoint `https://chat.ironlabs.ai/api/v1/slm/completions`, key env `IronLabs_API_KEY`.
- `MAX_STEPS = 1`, `temperature = 0`, 5 concurrent — **single LLM call, no tools/retrieval**.
- Strong domain system prompt already (comprehensive, exact figures, show steps, cite evidence).

## Where Points Are Won (optimization levers, by ROI)
1. **Factual accuracy** — a 9B model won't reliably know niche filing facts → **retrieval/tools** (web / SEC EDGAR) is the highest-leverage add for the test set.
2. **Model quality** — IF a stronger model is allowed, swap it in (big easy win). _← key open question below._
3. **Prompt engineering** — push comprehensiveness, exact numbers w/ units, definitions, structured coverage of multi-part questions.
4. **Output formatting** — ensure numbers are printed in rubric-matchable form.
5. **Self-check / validation pass** — second pass to fill gaps / verify numbers.

## #1 OPEN QUESTION (confirm with organizers)
**Must the agent use the IronLabs SLM (`qwen3.5-9b`), or can we use any model (e.g. OpenAI) to produce the submitted answers?**
- Kaggle leaderboard only scores the answer strings (model-agnostic) → any model "works" mechanically.
- But AIOPL spirit + GitHub judging ("depth of optimization") may expect optimizing *around their SLM*.
- This determines whether the strategy is "use a strong model" vs "make the small model punch above its weight via retrieval."

## Recommended Plan (eval-first, phased) — NOT STARTED YET
1. **Baseline pipeline**: run reference agent over all 77 → produce submission → submit once (get on the board; 0 submissions so far).
2. **Local eval loop**: score agent on the 54 train items with `eval.py` → get a number.
3. **Iterate**: prompt → model → retrieval; re-score each change vs baseline.
4. **Generalize check**: don't overfit train; sanity-check test answers.
5. **Final run + submit**; write the GitHub repo + writeup (story of measured improvement).

## Setup Status
- ✅ Logged into Kaggle as Shikhar Verma (rules accepted, registered).
- ✅ Data downloaded to `hackathon/data/iron-labs-ai-hackathon/`.
- ✅ Local harness exists (`src/aio_agent_harness`, LiteLLM); OpenAI key works; promptfoo+deepeval installed.
- ⏳ `task.py` still on starter placeholder; not yet adapted to this rubric task.
- ⏳ No submission generated yet.
