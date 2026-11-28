"""Run a live, isolated evaluation: python -m scripts.evaluate [--full] [--judge]."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from banking_support.config import load_settings
from banking_support.evaluation.runner import EvaluationRunner, call_estimate, select_cases
from banking_support.llm import create_model
from banking_support.observability import TraceStore


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run all 24 cases instead of three examples.")
    parser.add_argument("--judge", action="store_true", help="Make extra LLM quality-judging calls.")
    parser.add_argument("--output", type=Path, help="Write the redacted JSON report to this file.")
    args = parser.parse_args()
    settings = load_settings()
    try:
        store = TraceStore(settings.database_path, secrets=(settings.api_key,))
        model = create_model(settings)
        judge = create_model(replace(settings, model=settings.judge_model or settings.model)) if args.judge else None
        cases = select_cases(args.full)
        report = EvaluationRunner(model, store, judge_model=judge).run(cases)
        report["call_estimate"] = call_estimate(cases, args.judge)
        text = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0 if all(result["passed"] for result in report["results"]) else 1
    except Exception as exc:
        # Configuration may include credentials; never print exception bodies.
        print(json.dumps({"error": type(exc).__name__, "message": "Evaluation could not complete. Check configuration and provider availability."}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
