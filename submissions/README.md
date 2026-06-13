# Submissions — versioned iterations

Each `iterationN/` snapshots the three uploadable files at one agent version:
- `submission.json` — all **77** answers (train 54 + test 23, in `submission_example.json` order)
- `submission_train.json` — 54 train answers
- `submission_test.json` — 23 test answers

Headline metric = mean rubric score (official `eval.py`, model `gpt-5.4-nano`) on the 54 labeled train items.

| iteration | agent | train mean | Δ vs baseline |
|---|---|---|---|
| (baseline) | enhanced prompt, single call, no tools | 0.578 | — |
| **iteration1** | + retrieval (SEC EDGAR + Tavily) + exact-figures appendix | 0.699 | +0.121 |
| **iteration2** | + bounded agentic verify→refine loop (`MAX_STEPS=2`) | 0.717 | +0.139 |
| **iteration3** | + de-hedge prompts (lead with answer; stop demanding filing citations) | 0.715 | +0.137 |

**Latest best = iteration3** — equal train score but fixes test over-hedging (leading-refusal test
answers 4/23 → 1/23; the model now states retrieved facts instead of refusing). Mirrored at
`hackathon/submission.json`. Further improvements → `iteration4/`, etc.

Regenerate an iteration:
```
uv run python hackathon/make_submission.py \
  --seed-from hackathon/runs/train_scores_enhanced_verify.json \
  --out submissions/iterationN/submission.json \
  --checkpoint submissions/iterationN/checkpoint.json --no-resume
```
