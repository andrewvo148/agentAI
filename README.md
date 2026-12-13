# agentAI

![agentAI: an AI agent with long-term memory](docs/thumbnail.png)

A small tool-calling AI agent built from scratch in Python, with long-term memory, permission-gated tools, and a desktop chat app. It runs fully local on [Ollama](https://ollama.com) by default and switches to OpenAI's `gpt-5-nano` when `OPENAI_API_KEY` is set.

Many of the design ideas (memory, compaction, permissions, the auto-approve reviewer) are adapted from [OpenWorker](https://github.com/andrewyng/openworker).

```
SessionManager -> ExecutionContext -> LlmRequest -> RequestProcessors -> LlmClient -> LlmResponse
                       ^                                                                  |
                       +------ Tool (Python function or MCP server) <---------------------+
```

## Features

- **Agent loop** ([agent.py](agent.py)): turns Python functions or MCP servers into tools, calls the model through LiteLLM, streams replies, and keeps sessions on disk so a run can pause for approval and resume later, even after a restart.
- **Long-term memory** ([memory.py](memory.py)): the agent saves durable facts with a `remember` tool and can update or forget them. Memories are global (per user) or per workspace, stored in SQLite with full-text search, and loaded into the instructions when a session starts. Users can turn saving off and add their own rules.
- **Context management**: oversized tool results are cut to head + tail with the full text spilled to a file ([toolresult.py](toolresult.py)); long histories are compacted into a structured summary near the context limit ([compaction.py](compaction.py)).
- **Permissions** ([permissions.py](permissions.py)): each tool declares a risk class (`read`, `egress`, `write_local`, `exec`, `external`). Four modes: `discuss` (read-only), `interactive` (ask before actions, the default), `auto-approve` (a reviewer model clears routine actions, see [reviewer.py](reviewer.py)), and `bypass-approvals`.
- **Shell tool** ([shell.py](shell.py)): runs commands on the machine, each one gated by approval and a timeout.
- **Small-model robustness** ([salvage.py](salvage.py)): recovers tool calls that local models write as text instead of structured calls.
- **Automations** ([automations.py](automations.py)): prompts that run on a schedule (hourly, daily, weekdays, weekly), each as its own chat.
- **Desktop app** ([desktop/](desktop/)): a Tauri + React chat UI with tool-call approval cards, an artifacts panel and automations, backed by a local FastAPI server ([server.py](server.py)).

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally (not needed if you use OpenAI)
- For the desktop app: Node.js and Rust (see [desktop/README.md](desktop/README.md))

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Local models used by the demos
ollama pull llama3.2:3b         # default for agent.py
ollama pull qwen2.5:7b          # the memory agent expects a 16k-context variant named qwen2.5:7b-16k
ollama pull nomic-embed-text
```

To create `qwen2.5:7b-16k`, write a `Modelfile` containing `FROM qwen2.5:7b` and `PARAMETER num_ctx 16384`, then run `ollama create qwen2.5:7b-16k -f Modelfile`.

Optional settings go in a `.env` file at the project root:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | not set | When set, `agent.py` uses `gpt-5-nano` instead of Ollama |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Ollama endpoint |
| `CHAT_MODEL` | `llama3.2:3b` | Ollama model for `agent.py` |

## Usage

```bash
# One-off question to the basic agent (arithmetic tools demo)
python agent.py "What is (6.7 + 3.3) * 2?"

# Terminal chat with the memory agent; type "exit" to end
python memory.py --user alice --session my_chat

# Backend for the desktop app (also started automatically by the app)
python server.py --port 8765
```

For the desktop app:

```bash
cd desktop
npm install
npm run tauri dev
```

## Project layout

| Path | Contents |
| --- | --- |
| `agent.py` | Core agent: tools, LLM client, sessions, run loop |
| `memory.py` | Long-term memory store and the chat agent used by the desktop app |
| `server.py` | FastAPI backend with server-sent events for the desktop app |
| `automations.py` | Scheduled prompts |
| `compaction.py`, `toolresult.py` | Keeping the context window under control |
| `permissions.py`, `reviewer.py` | Permission engine and auto-approve reviewer |
| `shell.py` | `run_shell` tool |
| `salvage.py` | Recovering tool calls written as text |
| `llm_models.py`, `tools.py`, `utilities.py` | Small helpers and examples |
| `datasets/` | Sample data (invoices, OCR pages, audio, text) and scripts that generate it |
| `desktop/` | Tauri + React desktop app |
| `output/` | Runtime data, git-ignored: sessions, `memory.db`, notes, automations |
