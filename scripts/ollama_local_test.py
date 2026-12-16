from pathlib import Path

from llm_benchmark_kit.loop import AgentLoop
from llm_benchmark_kit.providers import OpenAICompatibleProvider

p = OpenAICompatibleProvider(
    model="qwen3:8b",
    api_key="ollama",
    base_url="http://localhost:11434/v1",
)
loop = AgentLoop(
    p,
    max_iterations=3,
    trajectory_path=Path("results/_smoke/t.jsonl"),
)
r = loop.run(
    {
        "task_id": "smoke",
        "prompt": "What is 144 divided by 12? Use the calculate tool.",
    }
)
loop.close()
print(r)