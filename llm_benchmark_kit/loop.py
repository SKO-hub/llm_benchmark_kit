"""The agent loop: model → parse tool call → execute → append observation → repeat."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_benchmark_kit.providers import OpenAICompatibleProvider, AnthropicProvider
from llm_benchmark_kit.tools import ToolError, call_tool
from .recorder import TrajectoryRecorder
from .evaluator import evaluate_task, emit_summary


OBSERVATION_MAX_CHARS = 2000

class AgentLoop:
    def __init__(
        self,
        provider: OpenAICompatibleProvider | AnthropicProvider,
        max_iterations: int,
        trajectory_path: Path,
        *,
        model: str | None = None,
        run_id: str | None = None,
        results_dir: str | Path = "results",
        use_recorder: bool = False,
    ) -> None:
        self.provider = provider
        self.max_iterations = max_iterations
        self.trajectory_path = trajectory_path
        self.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.trajectory_path.open("w", encoding="utf-8")
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.turns = 0

        self.recorder: TrajectoryRecorder | None = None
        if use_recorder:
            if not model or not run_id:
                raise ValueError("use_recorder=True requires model and run_id")
            self.recorder = TrajectoryRecorder(
                model=model, run_id=run_id, results_dir=results_dir
            )
        self._current_task_id: str = ""

    def close(self) -> None:
        self._fh.close()

    def _record(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def _truncate(self, text: str) -> str:
        if len(text) <= OBSERVATION_MAX_CHARS:
            return text
        return text[:OBSERVATION_MAX_CHARS] + f"...[truncated {len(text) - OBSERVATION_MAX_CHARS} chars]"

    def _parse_arguments(self, raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {}
        return {}

    def run(self, task: dict[str, Any]) -> dict[str, Any]:
        prompt = task["prompt"]
        self._current_task_id = task["task_id"]
        self.turns = 0
        state = self.provider.start(prompt)

        self._record(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "turn": 0,
                "event": "task_start",
                "task_id": task["task_id"],
                "prompt": prompt,
            }
        )

        final_text: str | None = None
        all_tool_calls: list[dict[str, Any]] = []

        for turn in range(1, self.max_iterations + 1):
            self.turns += 1
            step = self.provider.step(state)
            self.total_prompt_tokens += step["prompt_tokens"]
            self.total_completion_tokens += step["completion_tokens"]

            self._record(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "turn": turn,
                    "event": "model_response",
                    "tool_calls": step["tool_calls"],
                    "final_text": step["final_text"],
                    "prompt_tokens": step["prompt_tokens"],
                    "completion_tokens": step["completion_tokens"],
                }
            )

            if not step["tool_calls"]:
                final_text = step["final_text"] or ""
                self.provider.append_final(state, final_text)
                if self.recorder:
                    self.recorder.record_turn(
                        task_id=task["task_id"],
                        turn=turn,
                        prompt=prompt,
                        model_output=final_text,
                        tool_call=None,
                        observation=None,
                        token_counts={
                            "prompt": step["prompt_tokens"],
                            "completion": step["completion_tokens"],
                            "total": step["prompt_tokens"] + step["completion_tokens"],
                        },
                    )
                break

            tool_results: list[dict[str, Any]] = []
            for tc in step["tool_calls"]:
                args = self._parse_arguments(tc["arguments"])
                all_tool_calls.append({"turn": turn, "name": tc["name"], "arguments": args})

                started = time.perf_counter()
                try:
                    observation = call_tool(tc["name"], args)
                    error = None
                except ToolError as exc:
                    observation = f"ERROR: {exc}"
                    error = str(exc)
                elapsed_ms = int((time.perf_counter() - started) * 1000)

                observation = self._truncate(observation)
                tool_results.append({"id": tc["id"], "content": observation})

                self._record(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "turn": turn,
                        "event": "tool_result",
                        "tool_name": tc["name"],
                        "arguments": args,
                        "observation": observation,
                        "error": error,
                        "elapsed_ms": elapsed_ms,
                    }
                )


                if self.recorder:
                    self.recorder.record_turn(
                        task_id=task["task_id"],
                        turn=turn,
                        prompt=prompt,
                        model_output=step["final_text"] or "",
                        tool_call={"name": tc["name"], "arguments": args},
                        observation=observation,
                        token_counts={
                            "prompt": step["prompt_tokens"],
                            "completion": step["completion_tokens"],
                            "total": step["prompt_tokens"] + step["completion_tokens"],
                        },
                    )
            self.provider.append_tool_results(state, step, tool_results)

        if final_text is None:
            final_text = ""
            self._record(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "turn": self.max_iterations,
                    "event": "max_iterations_reached",
                }
            )

        self._record(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": "task_end",
                "task_id": task["task_id"],
                "final_text": final_text,
                "turns": self.turns,
            }
        )

        return {
            "task_id": task["task_id"],
            "final_text": final_text,
            "tool_calls": all_tool_calls,
            "turns": self.turns,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
        }