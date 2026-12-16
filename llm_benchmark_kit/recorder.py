"""JSONL trajectory recorder — one line per turn."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class TrajectoryRecorder:
    def __init__(self, model: str, run_id: str, results_dir: str | Path = "results"):
        self.model = model
        self.run_id = run_id
        self.dir = Path(results_dir) / model / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "trajectories.jsonl"

    def record_turn(
        self,
        *,
        task_id: str,
        turn: int,
        prompt: Any,
        model_output: Any,
        tool_call: Any,
        observation: Any,
        token_counts: dict | None = None,
    ) -> None:
        entry = {
            "task_id": task_id,
            "turn": turn,
            "prompt": prompt,
            "model_output": model_output,
            "tool_call": tool_call,
            "observation": observation,
            "token_counts": token_counts or {},
            "timestamp": time.time(),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")


    def record_task_result(self, *, task_id: str, final_output: str, turns: int, tokens: dict | None = None) -> None:
            entry = {
                "task_id": task_id,
                "type": "task_result",
                "final_output": final_output,
                "turns": turns,
                "token_counts": tokens or {},
                "timestamp": time.time(),
            }
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")