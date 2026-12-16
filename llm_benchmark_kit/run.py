from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml

from llm_benchmark_kit.loop import AgentLoop
from llm_benchmark_kit.providers import OpenAICompatibleProvider, AnthropicProvider
from llm_benchmark_kit.evaluator import evaluate_task, emit_summary


def load_tasks(tasks_dir: str | Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for path in sorted(Path(tasks_dir).glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            tasks.append(data)
    return tasks


def build_provider(provider: str, model: str, base_url: str | None):
    if provider == "openai":
        return OpenAICompatibleProvider(model=model, base_url=base_url)
    if provider == "anthropic":
        return AnthropicProvider(model=model)
    raise ValueError(f"Unknown provider: {provider}")


def run_cli(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks)
    if not tasks:
        print(f"No tasks found in {args.tasks}", file=sys.stderr)
        return 1

    run_id = args.run_id or uuid.uuid4().hex[:8]
    results_dir = args.output

    task_results: list[dict[str, Any]] = []
    for task in tasks:
        provider = build_provider(args.provider, args.model, args.base_url)
        max_iters = int(task.get("max_iterations") or args.max_iterations)
        loop = AgentLoop(
            provider,
            max_iterations=max_iters,
            trajectory_path=Path(results_dir) / args.model / run_id / "loop.jsonl",
            model=args.model,
            run_id=run_id,
            results_dir=results_dir,
            use_recorder=True,
        )
        try:
            result = loop.run(task)
        finally:
            loop.close()

        verdict = evaluate_task(
            called_tools=[c["name"] for c in result["tool_calls"]],
            final_output=result["final_text"],
            expected_tools=task.get("expected_tools", []),
            expected_output_contains=task.get("expected_output_contains", []),
        )
        task_results.append(
            {
                **verdict,
                "task_id": task["task_id"],
                "turns": result["turns"],
                "tokens": {
                    "total": result["prompt_tokens"] + result["completion_tokens"]
                },
            }
        )

    summary_path = emit_summary(
        model=args.model,
        run_id=run_id,
        results_dir=results_dir,
        task_results=task_results,
    )

    _print_summary_table(args.model, run_id, task_results)
    print(f"\nSummary written to {summary_path}")
    return 0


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