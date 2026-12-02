# Memory Agent desktop app

A desktop chat for the memory agent in `../memory.py`: React UI in a Tauri window, with the Python agent running behind it as a local HTTP server (`../server.py`).

```
Tauri (Rust, src-tauri/)  ── starts/stops ──▶  python server.py  (127.0.0.1:8765)
   └─ webview: React UI (src/)  ── fetch + server-sent events ──┘
                                                 └─ Agent: sessions, context budget, long-term memory (Chroma), Ollama
```

The UI has three panes: chats on the left (saved on disk, searchable, per user), the conversation in the middle (tool calls as they run, an approval card when a tool needs your OK), and a details panel on the right with the current run's progress step by step and the chat's **Artifacts**: files the agent produced (notes from `save_note`), which open in a preview.

**Automations** (sidebar → Automations) are prompts the agent runs on a schedule: every hour, every day, weekdays, or one day a week at a set time. Each run is a normal chat in RECENT (marked with a clock). A step that needs approval, like `save_note`, waits in that chat until you answer. The schedule lives in `server.py` (see `../automations.py`), so automations run only while the app or `server.py` is running. A run missed while it was down catches up once on the next start. They're stored in `../output/automations.json`.

## One-time setup (Ubuntu 24.04)

```bash
sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libayatana-appindicator3-dev libxdo-dev
cd desktop && npm install
```

Rust 1.92 is pinned in `rust-toolchain.toml`; rustup installs it automatically on the first build. The Python side uses the project's `.venv` (`pip install -r ../requirements.txt`), and Ollama must be running with `qwen2.5:7b-16k` and `nomic-embed-text`.

## Run

```bash
cd desktop
npm run tauri dev      # opens the app with hot reload; it starts server.py itself and stops it on exit
npm run app            # no file watchers at all: builds the UI into the app, then opens it
```

To work on the UI in a browser instead: run `../.venv/bin/python ../server.py` in one terminal and `npm run dev` in another, then open http://localhost:1420.

If a server is already listening on the port, the app uses it instead of starting its own.

**`tauri dev` panics with "Too many open files"**: the Tauri CLI's file watchers couldn't get an inotify instance. VS Code and its extensions use many, and Ubuntu allows 128 per user. `--no-watch` doesn't help, because the CLI still watches its config file. Raise the limit once:

```bash
echo fs.inotify.max_user_instances=1024 | sudo tee /etc/sysctl.d/60-inotify.conf
sudo sysctl --system
```

or skip the CLI, which is only a wrapper around these two commands:

```bash
npm run dev:poll                    # terminal 1: Vite on :1420, polling instead of inotify
cd src-tauri && cargo run           # terminal 2: the app window, which loads :1420 and starts server.py
```

After a crashed `tauri dev`, its Vite server can keep running and hold port 1420. Either use it as terminal 1, or stop it first (`lsof -i :1420`).

## Build an installer

```bash
npm run tauri build    # .deb and .AppImage under src-tauri/target/release/bundle/
```

The installer contains the window and UI only. The Python backend is not bundled: the app runs `server.py` from this project folder, so the folder and its `.venv` must stay on the machine. Point the app elsewhere with:

| Variable | Default |
| --- | --- |
| `MEMORY_AGENT_DIR` | the project folder this app was built from |
| `MEMORY_AGENT_PYTHON` | `<dir>/.venv/bin/python`, then `python3` |
| `MEMORY_AGENT_PORT` | `8765` |

## Files

- `src/App.tsx`: app state, waiting for the backend, streaming runs, approvals
- `src/Chat.tsx`, `src/Sidebar.tsx`, `src/MemoryPanel.tsx`: the three panes
- `src/api.ts`: typed client for `server.py`, including the event-stream reader
- `src-tauri/src/lib.rs`: starts and stops the backend, tells the UI its URL
