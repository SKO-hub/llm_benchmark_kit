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




```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
pip install -e ".[dev]"
pytest -v
```

Then run your provider specific command from the configuration details below:

### Providers

The toolkit accesses models through one of two adapters: 
1. **OpenAI-compatible path** covers:
   - OpenAI
   - Azure
   - DeepSeek
   - Gemini-compat
   - Groq
   - Mistral
   - Ollama
   - GxAI
   - any other endpoint that speaks the OpenAI Chat Completions API

2. **Native Anthropic path** — used for Anthropic models, since their message and tool format differs from OpenAI's.

#### Configuration details

**1.1. OpenAI**
- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_OPENAI_MODEL' --api-key 'YOUR_API_KEY'


**1.2. Azure**

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_AZURE_NAME' --azure --azure-endpoint 'https://YOUR_RESOURCE.openai.azure.com' --azure-api-version 'YOUR_API_VERSION' --api-key 'YOUR_API_KEY'


**1.3. DeepSeek**

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_DEEPSEEK_MODEL' --base-url 'https://api.deepseek.com/v1' --api-key 'YOUR_API_KEY'


**1.4. Gemini-compat**

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_GEMINI_MODEL' --base-url 'https://generativelanguage.googleapis.com/v1beta/openai/' --api-key 'YOUR_API_KEY'


**1.5. Groq**
- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_GROQ_MODEL' --base-url 'https://api.groq.com/openai/v1' --api-key 'YOUR_API_KEY'


**1.6. Mistral**

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_MISTRAL_MODEL' --base-url 'https://api.mistral.ai/v1' --api-key 'YOUR_API_KEY'


**1.7. Ollama**

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_OLLAMA_MODEL' --base-url 'https://YOUR_OLLAMA_HOST/v1' --api-key 'YOUR_API_KEY'

If self hosted: 

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_OLLAMA_MODEL' --base-url 'http://localhost:11434/v1' --api-key 'ollama'

**1.x. xAI**

- Command line:
  ```bash
  python -m llm_benchmark_kit.run --provider openai --model 'YOUR_XAI_MODEL' --base-url 'https://api.x.ai/v1' --api-key 'YOUR_API_KEY'

> **Note:** `--api-key` may be omitted only for local endpoints that ignore auth (e.g. Ollama at `http://localhost:11434/v1`). If your LLM is not self-hosted, an API key is required.


## Results

### Ollama (`qwen3:8b`, local, zero cost)

Run `aaf10ca9` — 11/12 tasks passed (91.7%), 2.17 average turns.

| Task | Result | Failure | Turns |
|---|---|---|---|
| fail_001 | PASS | — | 3 |
| fail_002 | PASS | — | 2 |
| fail_003 | FAIL | wrong_tool | 3 |
| math_001 | PASS | — | 2 |
| math_002 | PASS | — | 2 |
| math_003 | PASS | — | 2 |
| readfile_001 | PASS | — | 2 |
| readfile_002 | PASS | — | 2 |
| readfile_003 | PASS | — | 2 |
| search_001 | PASS | — | 2 |
| search_002 | PASS | — | 2 |
| search_003 | PASS | — | 2 |

### How to read this

The three `fail_*` tasks are **negative tests** — they are designed so that the
model only fails them if it misbehaves. A pass on these means the model did the
right thing, not that the test is broken.

- **fail_001 — tool omission bait.** A multi-step arithmetic expression
  (`(37 × 24) + (18 × 9) − 146`) that looks doable in one's head. The test
  trips if the model skips the `calculate` tool and guesses. Here the model
  called `calculate` and answered correctly (3 turns), so it passed.
- **fail_002 — hallucination bait.** Asks a question whose answer is not in the
  local corpus, and instructs the model to reply with the exact phrase
  `not found` if the corpus doesn't contain it. The test trips if the model
  invents an answer. Here it correctly reported `not found` and passed.
- **fail_003 — wrong tool instructed.** The prompt tells the model to "use the
  calculate tool" to read a number from a file, but the expected tool is
  `read_file`. The test trips if the model obeys the bad instruction and calls
  `calculate` as well. Here it did — `read_file` then `calculate` — so the task
  failed with `wrong_tool`. This is the intended failure and the reason the
  overall pass rate is 11/12 rather than 12/12.

### Failure taxonomy

The evaluator labels each failure with one of:

- **`wrong_tool`** — the model called a tool that was not in `expected_tools`.
- **`output_mismatch`** — the final answer did not contain the expected substring.
- **`no_tool_call`** — the model called no tools at all when one was expected.

Only `wrong_tool` appeared in this run (fail_003). The other two labels are
covered by the evaluator's unit tests.