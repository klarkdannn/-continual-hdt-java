#!/usr/bin/env python3
"""Structural validation of HDT benchmark CSV/JSONL outputs (no external dependencies)."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--expected-questions", type=int, default=None)
    args = ap.parse_args()

    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    with args.details.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]

    expected_strategies = metadata.get("strategies", [])
    expected_questions = args.expected_questions if args.expected_questions is not None else metadata.get("questionsLoaded", 500)
    expected_rows = metadata.get("expectedRows", expected_questions * len(expected_strategies))
    key_counts = Counter((r["question_id"], r["strategy"]) for r in rows)
    type_counts = Counter(r["question_type"] for r in rows if r.get("question_type"))
    abstentions = sum(r.get("is_abstention", "").lower() == "true" for r in rows)
    bad_pairs = [k for k, v in key_counts.items() if v != 1]

    print("Questions loaded:", metadata.get("questionsLoaded"))
    print("Detail rows:", len(rows), "expected:", expected_rows)
    print("Prediction rows:", len(predictions))
    print("Strategies:", expected_strategies)
    print("Question types:", dict(type_counts))
    print("Abstention rows:", abstentions)
    print("Duplicate question/strategy pairs:", len(bad_pairs))
    print("Dataset SHA-256:", metadata.get("datasetSha256"))
    print("Run complete:", metadata.get("runComplete"))

    errors = []
    if len(rows) != expected_rows:
        errors.append("Details row count differs from expectedRows")
    if len(predictions) != expected_rows:
        errors.append("Predictions row count differs from expectedRows")
    if bad_pairs:
        errors.append("Duplicate question/strategy pairs found")
    if set(r.get("strategy") for r in rows) != set(expected_strategies):
        errors.append("Strategy set mismatch")
    if metadata.get("questionsLoaded") != expected_questions:
        errors.append(f"Question count differs from expected count ({expected_questions})")
    if not metadata.get("runComplete", False):
        errors.append("Run metadata does not mark the run complete")

    if errors:
        print("VALIDATION: FAILED")
        for error in errors:
            print(" -", error)
        return 1
    print("VALIDATION: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
