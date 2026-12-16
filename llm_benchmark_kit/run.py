from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml

from llm_benchmark_kit.loop import AgentLoop
from llm_benchmark_kit.providers import OpenAIProvider, AnthropicProvider
from llm_benchmark_kit.evaluator import evaluate_task, emit_summary


def load_tasks(tasks_dir: str | Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for path in sorted(Path(tasks_dir).glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            tasks.append(data)
    return tasks



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm_benchmark_kit",
        description="Run LLM agent evaluation tasks.",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", choices=["openai", "anthropic"], required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--tasks", default="tasks/")
    parser.add_argument("--output", default="results/")
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())