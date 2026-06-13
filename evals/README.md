# Eval Toolkit

Two layers for fast, repeatable evals.

## 1. promptfoo — fast prompt/model comparison (global, Node)

Config: [`../promptfooconfig.yaml`](../promptfooconfig.yaml)

```bash
promptfoo eval     # run prompts x providers x tests -> scored matrix
promptfoo view     # open the web UI to compare runs side by side
```

Reads `OPENAI_API_KEY` from `../.env`. Add a prompt variant (or uncomment
`gpt-5.4-mini`) and rerun `promptfoo eval` to see the pass rate move — that is the
measured-improvement loop. Costs a few cents on nano.

## 2. Python frameworks — in the `eval` uv group

Run anything below with `uv run --group eval ...` (keeps the core `aio-harness` lean).

### DeepEval — LLM-as-judge metrics wired to YOUR agent
```bash
uv run --group eval deepeval test run evals/test_agent_deepeval.py
```
Judge model via `DEEPEVAL_JUDGE_MODEL` (default `gpt-5.4-mini`). Makes API calls.

### Inspect AI — agent / trajectory evals (UK AISI)
```bash
uv run --group eval inspect --help
```

### Ragas — RAG-only metrics (faithfulness, context precision/recall)
Use only if the task involves retrieval. Needs `langchain-community<0.4` (already
pinned in the `eval` group to fix a packaging bug in ragas 0.4.3).

## When to reach for what
| Goal | Tool |
|------|------|
| Compare prompts/models on a dataset, fast | **promptfoo** |
| Score your real agent in Python, custom rubrics | **DeepEval** |
| Multi-step, tool-using agent | **Inspect AI** |
| Retrieval/RAG answer quality | **Ragas** |
