#!/usr/bin/env python3
"""Export one strategy from predictions JSONL to LongMemEval's question_id/hypothesis format."""
import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    seen = set()
    written = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("strategy") != args.strategy:
                continue
            question_id = row.get("question_id")
            hypothesis = row.get("hypothesis", row.get("prediction"))
            if not question_id or hypothesis is None:
                raise ValueError(f"Missing question_id/hypothesis on line {line_no}")
            if question_id in seen:
                raise ValueError(f"Duplicate question_id for selected strategy: {question_id}")
            seen.add(question_id)
            target.write(json.dumps({"question_id": question_id, "hypothesis": hypothesis}, ensure_ascii=False) + "\n")
            written += 1

    print(f"Strategy: {args.strategy}")
    print(f"Rows exported: {written}")
    print(f"Output: {args.output.resolve()}")
    return 0 if written else 2


if __name__ == "__main__":
    raise SystemExit(main())
