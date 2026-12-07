import json
from pathlib import Path

from llm_benchmark_kit.loop import AgentLoop


class FakeProvider:
    def __init__(self) -> None:
        self._step_count = 0

    def start(self, prompt):
        return {"messages": [{"role": "user", "content": prompt}], "prompt_tokens": 0, "completion_tokens": 0}

    def step(self, state):
        self._step_count += 1
        if self._step_count == 1:
            return {
                "assistant_message": {"role": "assistant", "content": ""},
                "tool_calls": [{"id": "c1", "name": "calculate", "arguments": '{"expression": "144 / 12"}'}],
                "final_text": None,
                "prompt_tokens": 10,
                "completion_tokens": 5,
            }
        return {
            "assistant_message": {"role": "assistant", "content": "12"},
            "tool_calls": [],
            "final_text": "12",
            "prompt_tokens": 10,
            "completion_tokens": 5,
        }

    def append_tool_results(self, state, step, tool_results):
        pass

    def append_final(self, state, text):
        pass


def test_loop_runs_tool_and_terminates(tmp_path: Path):
    traj = tmp_path / "t.jsonl"
    loop = AgentLoop(FakeProvider(), max_iterations=3, trajectory_path=traj)
    result = loop.run({"task_id": "t1", "prompt": "What is 144/12?"})
    loop.close()

    assert result["final_text"] == "12"
    assert result["tool_calls"][0]["name"] == "calculate"
    assert result["turns"] == 2

    lines = traj.read_text().strip().splitlines()
    events = [json.loads(line)["event"] for line in lines]
    assert "task_start" in events
    assert "tool_result" in events
    assert "task_end" in events


def test_loop_enforces_max_iterations(tmp_path: Path):
    class StuckProvider(FakeProvider):
        def step(self, state):
            return {
                "assistant_message": {"role": "assistant", "content": ""},
                "tool_calls": [{"id": "c1", "name": "calculate", "arguments": '{"expression": "1+1"}'}],
                "final_text": None,
                "prompt_tokens": 1,
                "completion_tokens": 1,
            }

    traj = tmp_path / "t.jsonl"
    loop = AgentLoop(StuckProvider(), max_iterations=2, trajectory_path=traj)
    result = loop.run({"task_id": "t2", "prompt": "loop forever"})
    loop.close()

    assert result["turns"] == 2
    assert result["final_text"] == ""