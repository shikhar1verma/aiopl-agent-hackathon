"""DeepEval starter: LLM-as-judge over the baseline agent.

Run (makes OpenAI calls for the agent + the judge — a few cents on small models):

    uv run --group eval deepeval test run evals/test_agent_deepeval.py

The judge model defaults to gpt-5.4-mini; override with DEEPEVAL_JUDGE_MODEL.
If your DeepEval version rejects the model name, set DEEPEVAL_JUDGE_MODEL to a
model name it recognizes.

This wires DeepEval directly to YOUR agent (aio_agent_harness.task.baseline_agent),
so you are scoring the real harness output, not a toy string.
"""
from __future__ import annotations

import os

import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from aio_agent_harness.task import TaskExample, baseline_agent

JUDGE_MODEL = os.getenv("DEEPEVAL_JUDGE_MODEL", "gpt-5.4-mini")

# Mirrors data/sample.csv (input -> expected label).
CASES = [
    ("A customer says their invoice was charged twice and asks for urgent help.", "billing_escalation"),
    ("A sales lead asks for pricing, implementation time, and security details.", "sales_followup"),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_label_match(text: str, expected: str) -> None:
    prediction = baseline_agent(
        TaskExample(example_id="case", input_text=text, expected=expected)
    )
    test_case = LLMTestCase(
        input=text,
        actual_output=prediction.answer,
        expected_output=expected,
    )
    label_match = GEval(
        name="LabelMatch",
        criteria=(
            "Decide whether ACTUAL_OUTPUT assigns the same support label as "
            "EXPECTED_OUTPUT. Allowed labels: billing_escalation, sales_followup. "
            "Ignore extra words, casing, or formatting."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=JUDGE_MODEL,
        threshold=0.5,
    )
    assert_test(test_case, [label_match])
