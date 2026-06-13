# iteration2 — + bounded agentic verify→refine loop (current best)

Builds on iteration1 by adding a self-correcting loop inside `run_batch._call`:

1. **draft** — retrieve (EDGAR + Tavily) → one answer.
2. **verify** — a reviewer pass lists what's missing (unanswered sub-parts, missing/hedged figures)
   and proposes one focused web-search query.
3. **refine** — if gaps: re-retrieve with that query and re-answer to completion.
   Bounded by `MAX_STEPS=2` (toggle `AGENT_VERIFY`). Then exact SEC figures appended.

Model `gpt-5.4-nano`. **Train rubric mean = 0.717** (vs 0.699 iteration1, 0.578 baseline).

**Recommended file to submit:** `submission.json` (77 answers). Also mirrored at `hackathon/submission.json`.
