# iteration3 — de-hedged prompts (current best)

Same retrieval + agentic loop as iteration2, but fixes the **over-hedging** that was hurting the
test set. Diagnosis: the model was *refusing even when the answer was already in the retrieved
context* — e.g. it had KO's 64.6% payout and BBSI's "Mark S. Finn" nominee, but opened with
"I can't cite the exact filing date / accession number". The questions don't need citations — the
rubric wants the **fact**.

Changes (`hackathon/agent.py`):
- **System prompt:** LEAD with the answer; never refuse/hedge for missing filing citations, dates,
  accession numbers, page refs, or methodology — state the retrieved facts confidently.
- **Verifier:** stop flagging missing citations/metadata; only flag genuinely missing facts.
- **Refine step:** never open with a refusal.

Effect (gpt-5.4-nano):
- Leading-refusal **test** answers: **4/23 → 1/23** (only q71, the hard ASPI 8-K decomposition, remains).
- Answers now lead with the fact (q10 KO ranking, q19 "Mark S. Finn", Workday retention, etc.).
- **Train rubric mean = 0.715** (flat vs iteration2's 0.717 — the fix targets *test* behavior, which
  we cannot score locally).

**Recommended file to submit:** `submission.json` (77). Mirrored to `hackathon/submission.json`.
