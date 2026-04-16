#!/usr/bin/env python3
"""Method-agnostic score-file utilities for the ICCR benchmark.

This module deliberately does not load checkpoints or import method code.
Learned-method implementations should run their own inference and emit a JSON
payload shaped as:

    {"counterfactual_regression_main": {"method_name": {"mse": 1.23}}}

The reusable evaluator then validates that payload and can normalize it into a
target path for merging by scripts/evaluate.sh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate benchmark method scores")
    parser.add_argument("--input_json", type=Path, required=True)
    parser.add_argument("--output_json", type=Path, required=True)
    return parser.parse_args()


def validate_scores(payload: dict) -> None:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Score payload must be a non-empty JSON object")
    for experiment, methods in payload.items():
        if not isinstance(experiment, str) or not experiment:
            raise ValueError("Experiment keys must be non-empty strings")
        if not isinstance(methods, dict) or not methods:
            raise ValueError(f"Experiment {experiment!r} must contain method entries")
        for method, metrics in methods.items():
            if not isinstance(method, str) or not method:
                raise ValueError(f"Invalid method key under experiment {experiment!r}")
            if not isinstance(metrics, dict) or not metrics:
                raise ValueError(f"Method {experiment}/{method} must contain metric entries")
            for metric, value in metrics.items():
                if not isinstance(metric, str) or not metric:
                    raise ValueError(f"Invalid metric key under {experiment}/{method}")
                if not isinstance(value, (int, float, str, bool)):
                    raise ValueError(
                        f"Metric {experiment}/{method}/{metric} must be a scalar JSON value"
                    )


def main() -> None:
    args = parse_args()
    with open(args.input_json, "r") as f:
        payload = json.load(f)
    validate_scores(payload)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
