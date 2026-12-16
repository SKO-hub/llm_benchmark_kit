import json
from pathlib import Path

from llm_benchmark_kit.recorder import TrajectoryRecorder


def test_recorder_writes_turns_and_task_result(tmp_path: Path):
    rec = TrajectoryRecorder(model="fake-model", run_id="test_run", results_dir=tmp_path)

    rec.record_turn(
        task_id="t1",
        turn=1,
        prompt="What is 144/12?",
        model_output="",
        tool_call={"name": "calculate", "arguments": '{"expression": "144 / 12"}'},
        observation="12",
        token_counts={"prompt": 10, "completion": 5, "total": 15},
    )
    rec.record_turn(
        task_id="t1",
        turn=2,
        prompt="What is 144/12?",
        model_output="12",
        tool_call=None,
        observation=None,
        token_counts={"prompt": 10, "completion": 5, "total": 15},
    )
    rec.record_task_result(
        task_id="t1",
        final_output="12",
        turns=2,
        tokens={"total": 30},
    )

    # path is results/<model>/<run_id>/trajectories.jsonl
    assert rec.path == tmp_path / "fake-model" / "test_run" / "trajectories.jsonl"
    assert rec.path.exists()

    lines = rec.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3

    entries = [json.loads(line) for line in lines]

    # turn entries
    assert entries[0]["task_id"] == "t1"
    assert entries[0]["turn"] == 1
    assert entries[0]["tool_call"]["name"] == "calculate"
    assert entries[0]["observation"] == "12"
    assert entries[0]["token_counts"]["total"] == 15
    assert "timestamp" in entries[0]

    assert entries[1]["turn"] == 2
    assert entries[1]["tool_call"] is None

    # task_result entry
    assert entries[2]["type"] == "task_result"
    assert entries[2]["final_output"] == "12"
    assert entries[2]["turns"] == 2
    assert "timestamp" in entries[2]


def test_recorder_appends_across_calls(tmp_path: Path):
    rec = TrajectoryRecorder(model="m", run_id="r", results_dir=tmp_path)
    rec.record_turn(task_id="a", turn=1, prompt="p", model_output="o",
                    tool_call=None, observation=None)
    rec.record_turn(task_id="b", turn=1, prompt="p", model_output="o",
                    tool_call=None, observation=None)

    lines = rec.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert [json.loads(l)["task_id"] for l in lines] == ["a", "b"]