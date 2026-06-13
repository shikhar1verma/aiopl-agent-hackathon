"""Generate the Kaggle submission: a JSON array of 77 answer strings.

Order = train (54) then test (23), matching submission_example.json (54 + 23 = 77).

  uv run python hackathon/make_submission.py --seed-from hackathon/runs/train_scores_enhanced_rag3.json

Resumable: answers are checkpointed by input-hash, so reruns only pay for new/changed questions.
--seed-from reads a score_train.py output (rows with input+prediction) to seed the 54 train answers
for free. Asserts length, non-empty strings, ordering, and that we didn't emit the placeholder.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

HACK = Path(__file__).resolve().parent
DATA = HACK / "data" / "iron-labs-ai-hackathon"
sys.path.insert(0, str(HACK))
import agent  # noqa: E402


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _ordered_inputs() -> tuple[list[str], int, int]:
    train = json.loads((DATA / "train.json").read_text())
    test = json.loads((DATA / "test.json").read_text())
    inputs = [it["input"] for it in train] + [it["input"] for it in test]
    return inputs, len(train), len(test)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HACK / "submission.json"))
    ap.add_argument("--checkpoint", default=str(HACK / "runs" / "submission_checkpoint.json"))
    ap.add_argument("--seed-from", default=None, help="a train_scores_*.json to seed train answers from")
    ap.add_argument("--no-resume", action="store_true", help="ignore existing checkpoint and re-run all")
    args = ap.parse_args()

    inputs, n_train, n_test = _ordered_inputs()
    example = json.loads((DATA / "submission_example.json").read_text())
    assert len(inputs) == len(example), f"input count {len(inputs)} != example {len(example)}"

    ckpt: dict[str, str] = {}
    ckpt_path = Path(args.checkpoint)
    if not args.no_resume and ckpt_path.exists():
        try:
            ckpt = json.loads(ckpt_path.read_text())
        except Exception:
            ckpt = {}

    if args.seed_from:
        try:
            seed = json.loads(Path(args.seed_from).read_text())
            for r in seed.get("rows", []):
                if r.get("input") and r.get("prediction"):
                    ckpt.setdefault(_h(r["input"]), r["prediction"])
            print(f"Seeded {len(ckpt)} answers from {Path(args.seed_from).name}")
        except Exception as exc:
            print(f"(could not seed from {args.seed_from}: {exc})")

    todo = [(i, inp) for i, inp in enumerate(inputs) if _h(inp) not in ckpt]
    print(f"{len(inputs)} questions | {len(inputs) - len(todo)} cached | {len(todo)} to run "
          f"(train 0-{n_train - 1}, test {n_train}-{len(inputs) - 1}).")

    if todo:
        answers = asyncio.run(agent.run_batch([inp for _, inp in todo]))
        for (i, inp), ans in zip(todo, answers):
            ckpt[_h(inp)] = ans
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False, indent=2))

    submission = [ckpt[_h(inp)] for inp in inputs]

    assert len(submission) == len(example), f"submission len {len(submission)} != {len(example)}"
    assert all(isinstance(s, str) and s.strip() for s in submission), "found empty/non-string answer"
    assert submission != example, "submission equals the placeholder example — agent did not run!"

    Path(args.out).write_text(json.dumps(submission, ensure_ascii=False, indent=2))
    out_dir = Path(args.out).parent
    (out_dir / "submission_train.json").write_text(json.dumps(submission[:n_train], ensure_ascii=False, indent=2))
    (out_dir / "submission_test.json").write_text(json.dumps(submission[n_train:], ensure_ascii=False, indent=2))
    print(f"\nWrote {len(submission)} answers -> {args.out}")
    print(f"  + submission_train.json ({n_train} train answers)")
    print(f"  + submission_test.json  ({n_test} test answers)\n")
    print("Order spot-check (idx : question -> answer):")
    for idx in (0, n_train - 1, n_train, len(inputs) - 1):
        print(f"  [{idx:2d}] {inputs[idx][:58]!r}\n        -> {submission[idx][:70]!r}")


if __name__ == "__main__":
    main()
