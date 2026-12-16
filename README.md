# llm_benchmark_kit

> **Work in progress — not yet complete.** This project is under active development.
> APIs, task files, and result formats may change without notice.

A minimal, provider agnostic harness for evaluating tool use by LLM agents. It runs a
set of YAML defined tasks against a model, gives it a small list of tools, records
every turn of the interaction, and checks whether the model chose the right tools and
produced the expected answer.

## What exists so far

- **Packaging and tooling.** The project installs as a Python package via `pyproject.toml`
- **Task definitions.** Tasks live as YAML files under `tasks/`. Each one specifies a
prompt, the tools it expects the model to use, substrings the final answer should contain, and an iteration cap for the number of loops an agent can run before it must stop. A handful of the tests are intentionally designed to confuse the model
- **Tool registry.** Three tools are available to the model: a calculator restricted to  arithmetic, a keyword search over a local corpus, and a file reader confined to the workspace/ directory (it rejects .. and absolute paths so the model can't reach files outside the workspace/).
- **Agent loop.** The harness drives a model through a tool use loop: send the prompt, parse any tool calls, execute them, feed the observations back, and repeat until the model answers or hits the iteration limit. Observations are capped at 2000 characters to keep context small.
- **Trajectory recording.** Every turn is written as a JSONL line (prompt, model output, tool call, observation, timestamp, token counts) so runs are inspectable after the fact.
- **Evaluation.** An evaluator checks whether the tools the model called were a subset of the expected ones and whether the final answer contains the expected substrings. Failures are labeled (`wrong_tool`, `output_mismatch`, `no_tool_call`, etc.)
- **Local smoke test.** A smoke run against a local Ollama model runs the full loop end to end.

## Still in progress
- Generating a `summary.json` from a real run 
- A CLI entry point so runs can be kicked off with a single command.
- More test coverage for evaluator behavior, path-traversal rejection, calculator input validation.
- Runs against OpenAI and Anthropic
- A results table and a short write-up of the failure taxonomy in the README.


## Scope

The scope is intentionally narrow: no web UI, database, Docker, retry/backoff logic, or
hosted tracing.



## Quickstart (once complete)
### Providers

The toolkit accesses models through one of two adapters: 
1. **OpenAI-compatible path** — covers:
   - OpenAI
   - Azure
   - Ollama
   - Groq
   - DeepSeek
   - Mistral
   - xAI
   - Gemini-compat
   - any other endpoint that speaks the OpenAI Chat Completions API

2. **Native Anthropic path** — used for Anthropic models, since their message and tool format differs from OpenAI's.

#### Configuration details

**1.1. OpenAI**

- `providers.py`: no change required, the default `OpenAICompatibleProvider` function already defaults to OpenAI's endpoint.
- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_PROVDER_MODEL' --api-key 'YOUR_API_KEY'


**1.2. Azure**

- `providers.py`: no change required,  the default `OpenAICompatibleProvider` funciton already accepts `azure=True`, `azure_endpoint`, and `azure_api_version`.
- `run.py`: add `--azure`, `--azure-endpoint`, and `--azure-api-version` flags and pass them through in `build_provider` (not yet exposed).
- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_DEPLOYMENT_NAME' --azure --azure-endpoint 'https://YOUR_RESOURCE.openai.azure.com' --azure-api-version 'YOUR_API_VERSION' --api-key 'YOUR_API_KEY'


---

### OpenAI

If you're using an OpenAI API key, set `OPENAI_API_KEY` and run:

```bash
export OPENAI_API_KEY=sk-...
python -m llm_benchmark_kit.run --provider openai --model gpt-4o-mini

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
pip install -e ".[dev]"
pytest -v