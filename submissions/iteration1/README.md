# iteration1 — retrieval + exact-figures appendix (no loop)

Agent: `hackathon/agent.py` with `AGENT_RETRIEVAL=1` + `AGENT_APPEND_FACTS=1`, **single call**
(`MAX_STEPS=1`), model `gpt-5.4-nano`.

- SEC EDGAR (XBRL facts, ticker + company-name→CIK) + Tavily web search, injected into one prompt.
- Exact SEC figures appended to each answer (the scorer is pure recall; nano otherwise rounds).
- **Train rubric mean = 0.699** (vs 0.578 baseline).

Files: `submission.json` (77), `submission_train.json` (54), `submission_test.json` (23).
