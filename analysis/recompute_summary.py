#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


CHECK_KEYS = (
    "top_level_class_correct",
    "final_action_correct",
    "document_type_correct",
    "response_mode_correct",
    "clarification_correct",
    "fields_exact_match",
)


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict, key: str) -> float:
    value = row.get(key)
    return float(value) if value not in (None, "") else 0.0


def as_int(row: dict, key: str) -> int:
    value = row.get(key)
    return int(float(value)) if value not in (None, "") else 0


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(math.ceil(q * len(ordered)) - 1, len(ordered) - 1))
    return ordered[index]


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x_mean = mean(xs)
    y_mean = mean(ys)
    dx = [x - x_mean for x in xs]
    dy = [y - y_mean for y in ys]
    denominator = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    if denominator == 0:
        return 0.0
    return sum(x * y for x, y in zip(dx, dy)) / denominator


def binomial_upper_tail(n: int, k: int, p0: float = 0.5) -> float:
    logs = []
    log_p = math.log(p0)
    log_q = math.log1p(-p0)
    for successes in range(k, n + 1):
        logs.append(
            math.lgamma(n + 1)
            - math.lgamma(successes + 1)
            - math.lgamma(n - successes + 1)
            + successes * log_p
            + (n - successes) * log_q
        )
    anchor = max(logs)
    return math.exp(anchor) * sum(math.exp(value - anchor) for value in logs)


def build_summary(rows: list[dict]) -> dict:
    turn_count = len(rows)
    successes = [as_int(row, "success_strict") for row in rows]
    success_count = sum(successes)
    latencies = [as_float(row, "latency_ms") for row in rows]
    steps = [as_int(row, "steps_count") for row in rows]
    partial_scores = [
        sum(as_int(row, key) for key in CHECK_KEYS) / len(CHECK_KEYS)
        for row in rows
    ]

    request_type_counts = Counter(row["request_type"] for row in rows)
    document_type_counts = Counter(row["document_type"] for row in rows)
    error_counts = Counter()
    for row in rows:
        for error in (row.get("error_type") or "нет_ошибки").split("|"):
            error_counts[error] += 1

    latency_by_request: dict[str, list[float]] = defaultdict(list)
    success_by_document: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        latency_by_request[row["request_type"]].append(as_float(row, "latency_ms"))
        success_by_document[row["document_type"]].append(as_int(row, "success_strict"))

    return {
        "turn_count": turn_count,
        "success_count": success_count,
        "failed_count": turn_count - success_count,
        "accuracy_strict": success_count / turn_count if turn_count else 0.0,
        "accuracy_partial": mean(partial_scores),
        "latency_mean_ms": mean(latencies),
        "latency_p95_ms": percentile(latencies, 0.95),
        "binomial_test": {
            "h0": "accuracy <= 0.5",
            "h1": "accuracy > 0.5",
            "n": turn_count,
            "successes": success_count,
            "p0": 0.5,
            "p_value": binomial_upper_tail(turn_count, success_count, 0.5),
        },
        "request_type_counts": dict(request_type_counts),
        "document_type_counts": dict(document_type_counts),
        "error_counts": dict(error_counts),
        "latency_by_request_type": {
            request_type: {
                "count": len(values),
                "mean": mean(values),
                "median": statistics.median(values),
                "p95": percentile(values, 0.95),
            }
            for request_type, values in sorted(latency_by_request.items())
        },
        "accuracy_by_document_type": {
            document_type: {
                "count": len(values),
                "accuracy_strict": mean(values),
            }
            for document_type, values in sorted(success_by_document.items())
        },
        "correlation": {
            "latency_ms__steps_count": pearson(latencies, steps),
            "latency_ms__success_strict": pearson(latencies, successes),
            "steps_count__success_strict": pearson(steps, successes),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute summary metrics from the sanitized CSV dataset.")
    parser.add_argument("--input", type=Path, default=Path("data/experiment_turns_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/analysis_summary.recomputed.json"))
    args = parser.parse_args()

    rows = read_rows(args.input)
    summary = build_summary(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}")
    print(f"accuracy_strict={summary['accuracy_strict']:.3f}")
    print(f"p_value={summary['binomial_test']['p_value']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
