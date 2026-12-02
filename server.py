"""
Local HTTP backend for the desktop app in desktop/: the memory chat agent from memory.py behind a small API.

The Tauri app starts it on launch. To run it on its own (e.g. for `npm run dev` in a browser):
    python server.py [--port 8765]

Runs stream their progress as server-sent events (one JSON object per `data:` line):
    {"type": "delta", "text"}                     reply text as it is generated (replaced by the item)
    {"type": "item", "item": {...}}               a new assistant message or tool call
    {"type": "tool_result", "id", "name", "status", "result", "approval"}  approval: how the call was cleared
    {"type": "recalled" | "saved", "memories": [...]}  known at session start / saved or changed this run
    {"type": "compacted", "text"}                 older turns were summarized to fit the context window
    {"type": "notice", "text"}                    the agent loop stepped in (e.g. asked a cut-off reply to continue)
    {"type": "done", "status", "answer", "detail", "pending", "stopped"}  or  {"type": "error", "message"}
A running chat can be stopped (POST .../stop) or given another message without waiting (POST .../steer).
"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent import Event, Message, RunResult, Session, ToolCall, ToolResult
from permissions import Mode
from automations import Automation, AutomationStore, Schedule, Scheduler
from memory import DEFAULT_USER, MODEL, Scope, build_chat_agent, memory_dict

MAX_RESULT_CHARS = 2000  # tool output shown in the UI; the agent itself keeps all of it
MAX_PREVIEW_BYTES = 1_000_000

agent = build_chat_agent()
sessions = agent.session_manager
locks: Dict[str, asyncio.Lock] = {}
automations = AutomationStore()
scheduler = Scheduler(agent, automations)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    scheduler.start()  # runs due automations, and catches up once on any missed while the server was down
    yield
    await scheduler.stop()


app = FastAPI(title="Memory agent", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    # Vite dev server, and the Tauri webview on Linux/macOS (tauri://) and Windows (http://tauri.localhost).
    allow_origins=["http://localhost:1420", "tauri://localhost", "http://tauri.localhost"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MessageIn(BaseModel):
    user_id: str = DEFAULT_USER
    text: str
    mode: Optional[Mode] = None  # the chat's permission mode from now on


class ConfirmIn(BaseModel):
    user_id: str = DEFAULT_USER
    decisions: Dict[str, Union[bool, Literal["always"]]]  # "always": allow, and stop asking for this tool in this chat
    mode: Optional[Mode] = None


class SteerIn(BaseModel):
    user_id: str = DEFAULT_USER
    text: str


class MemoryIn(BaseModel):
    user_id: str = DEFAULT_USER
    content: str
    summary: Optional[str] = None


class MemorySettingsIn(BaseModel):
    user_id: str = DEFAULT_USER
    saving_enabled: Optional[bool] = None
    user_rules: Optional[str] = None


# --- Session events -> chat items ----------------------------------------------

def _result_text(result: ToolResult) -> str:
    text = "\n".join(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, default=str) for c in result.content)
    return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + " […]"


def _event_items(event: Event) -> List[dict]:
    """The chat items one event adds; tool results are updates to their call, not items.
    The agent loop's own nudges ("harness") are for the model, not the transcript."""
    items = []
    if event.author == "harness":
        return items
    for i, c in enumerate(event.content):
        if isinstance(c, Message) and c.role in ("user", "assistant"):
            items.append({"kind": c.role, "id": f"{event.id}-{i}", "text": c.content})
        elif isinstance(c, ToolCall):
            items.append({"kind": "tool", "id": c.tool_call_id, "name": c.name, "arguments": c.arguments,
                          "status": "running", "result": None})
    return items


def chat_items(session: Session) -> List[dict]:
    items, tools = [], {}
    for event in session.events:
        for item in _event_items(event):
            items.append(item)
            if item["kind"] == "tool":
                tools[item["id"]] = item
        for c in event.content:
            if isinstance(c, ToolResult) and c.tool_call_id in tools:
                tools[c.tool_call_id].update(status=c.status, result=_result_text(c), approval=c.approval)
    notes = session.state.get("review_notes", {})
    for call in session.pending_tool_calls:
        if call.tool_call_id in tools:
            # review_note: why the auto-approve reviewer left this one to the user.
            tools[call.tool_call_id].update(status="pending", review_note=notes.get(call.tool_call_id))
    return items


def session_summary(session: Session) -> dict:
    first = next(
        (c.content for e in session.events for c in e.content if isinstance(c, Message) and c.role == "user"), ""
    )
    return {
        "id": session.session_id,
        "title": (first[:60] + "…") if len(first) > 60 else (first or "New chat"),
        "updated_at": session.updated_at.isoformat(),
        "pending": len(session.pending_tool_calls),
        "automated": session.session_id.startswith("auto_"),
        "mode": session.state.get("permission_mode", agent.permission_mode.value),
    }


# --- Runs as server-sent events ------------------------------------------------

def _sse(message: dict) -> str:
    return f"data: {json.dumps(message, ensure_ascii=False, default=str)}\n\n"


def _updates(kind: str, data: Any) -> List[dict]:
    if kind == "event":
        messages = [{"type": "item", "item": item} for item in _event_items(data) if item["kind"] != "user"]
        for c in data.content:
            if isinstance(c, ToolResult):
                messages.append({"type": "tool_result", "id": c.tool_call_id, "name": c.name, "status": c.status,
                                 "result": _result_text(c), "approval": c.approval})
        return messages
    if kind == "delta":
        return [{"type": "delta", "text": data}]
    if kind == "continuation":
        return [{"type": "notice", "text": "The reply was cut off; asking the model to continue"}]
    if kind == "notice":
        return [{"type": "notice", "text": data}]
    if kind in ("memory_recalled", "memory_saved"):  # already dicts (memory.memory_dict)
        return [{"type": "recalled" if kind == "memory_recalled" else "saved", "memories": data}]
    if kind == "compacted":
        return [{"type": "compacted", "text": data["text"]}]
    return []


def stream_run(session_id: str, user_id: str, **run_args) -> StreamingResponse:
    lock = locks.setdefault(session_id, asyncio.Lock())
    if lock.locked():
        raise HTTPException(409, "This chat is still answering the previous message.")
    queue: asyncio.Queue = asyncio.Queue()

    async def run():
        async with lock:
            return await agent.run(
                session_id=session_id, user_id=user_id, on_update=lambda k, d: queue.put_nowait((k, d)), **run_args
            )

    # The run continues if the window closes mid-answer, so the session is still saved.
    task = asyncio.create_task(run())
    task.add_done_callback(lambda _: queue.put_nowait(("done", None)))

    async def body():
        while True:
            kind, data = await queue.get()
            if kind == "done":
                break
            for message in _updates(kind, data):
                yield _sse(message)
        try:
            result: RunResult = task.result()
        except Exception as e:
            yield _sse({"type": "error", "message": f"{type(e).__name__}: {e}"})
            return
        yield _sse({
            "type": "done",
            "status": result.status,
            "answer": result.answer,
            "detail": result.detail,
            "pending": result.status == "needs_approval",
            "stopped": result.status in ("max_steps", "truncated", "interrupted", "stuck"),
        })

    return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# --- Routes --------------------------------------------------------------------

async def _own_session(session_id: str, user_id: str) -> Session:
    try:
        session = await sessions.get(session_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if session is None:
        raise HTTPException(404, "No such chat.")
    if session.user_id not in (None, user_id):
        raise HTTPException(403, "This chat belongs to another user.")
    return session


async def _running_session(session_id: str, user_id: str):
    """Like _own_session, but a new chat's first answer has no saved session yet (it is saved when
    the run ends), so a missing one is fine here: stop and steer only touch a running turn."""
    try:
        session = await sessions.get(session_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if session is not None and session.user_id not in (None, user_id):
        raise HTTPException(403, "This chat belongs to another user.")


@app.get("/api/health")
async def health():
    return {"ok": True, "model": MODEL}


@app.get("/api/sessions")
async def list_sessions(user_id: str = DEFAULT_USER):
    return [session_summary(s) for s in await sessions.list(user_id)]


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, user_id: str = DEFAULT_USER):
    session = await _own_session(session_id, user_id)
    return {**session_summary(session), "items": chat_items(session)}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, user_id: str = DEFAULT_USER):
    await _own_session(session_id, user_id)
    await sessions.delete(session_id)
    return {"ok": True}


@app.post("/api/sessions/{session_id}/messages")
async def send_message(session_id: str, body: MessageIn):
    if not body.text.strip():
        raise HTTPException(400, "The message is empty.")
    # A message while actions wait for approval is fine: the waiting calls are closed as not run.
    return stream_run(session_id, body.user_id, question=body.text.strip(), permission_mode=body.mode)


@app.post("/api/sessions/{session_id}/confirm")
async def confirm(session_id: str, body: ConfirmIn):
    await _own_session(session_id, body.user_id)
    return stream_run(session_id, body.user_id, confirmations=body.decisions, permission_mode=body.mode)


@app.post("/api/sessions/{session_id}/stop")
async def stop(session_id: str, user_id: str = DEFAULT_USER):
    """Stop the running answer; what was done so far is kept."""
    await _running_session(session_id, user_id)
    return {"stopped": agent.request_interrupt(session_id)}


@app.post("/api/sessions/{session_id}/steer")
async def steer(session_id: str, body: SteerIn):
    """Add a message to the running answer; the model reads it at its next step.
    {"queued": false} when nothing is running: send it as a normal message instead."""
    if not body.text.strip():
        raise HTTPException(400, "The message is empty.")
    await _running_session(session_id, body.user_id)
    return {"queued": agent.queue_steering(session_id, body.text.strip())}


def _artifacts(session: Session) -> List[dict]:
    """Files this chat produced that still exist, newest first."""
    found = []
    for i, a in enumerate(session.state.get("artifacts", [])):
        path = Path(a["path"])
        if path.is_file():
            stat = path.stat()
            found.append({
                "index": i,
                "name": path.name,
                "title": a.get("title") or path.stem,
                "path": str(path),
                "size": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })
    return sorted(found, key=lambda a: a["modified_at"], reverse=True)


@app.get("/api/sessions/{session_id}/artifacts")
async def list_artifacts(session_id: str, user_id: str = DEFAULT_USER):
    return _artifacts(await _own_session(session_id, user_id))


@app.get("/api/sessions/{session_id}/artifacts/{index}")
async def read_artifact(session_id: str, index: int, user_id: str = DEFAULT_USER):
    """One artifact's text, for the preview. Only files the session itself recorded can be read."""
    artifact = next((a for a in _artifacts(await _own_session(session_id, user_id)) if a["index"] == index), None)
    if artifact is None:
        raise HTTPException(404, "That file no longer exists.")
    if artifact["size"] > MAX_PREVIEW_BYTES:
        raise HTTPException(413, "The file is too large to preview.")
    return {**artifact, "content": Path(artifact["path"]).read_text(encoding="utf-8", errors="replace")}


# --- Automations -----------------------------------------------------------------

class AutomationIn(BaseModel):
    user_id: str = DEFAULT_USER
    name: str
    prompt: str
    schedule: Schedule
    enabled: bool = True


class AutomationPatch(BaseModel):
    user_id: str = DEFAULT_USER
    name: Optional[str] = None
    prompt: Optional[str] = None
    schedule: Optional[Schedule] = None
    enabled: Optional[bool] = None


async def automation_dict(a: Automation) -> dict:
    data = a.model_dump(mode="json")
    data["running"] = scheduler.is_running(a.id)
    # A run that paused for approval is finished once the user answered it in the chat.
    for run in data["runs"]:
        if run["status"] == "needs_approval":
            session = await sessions.get(run["session_id"])
            if session and not session.pending_tool_calls:
                run["status"], run["summary"] = "done", "Approved in the chat"
    return data


def _own_automation(automation_id: str, user_id: str) -> Automation:
    automation = automations.get(automation_id)
    if automation is None or automation.user_id != user_id:
        raise HTTPException(404, "No such automation.")
    return automation


def _check_text(name: str, prompt: str):
    if not name.strip() or not prompt.strip():
        raise HTTPException(400, "An automation needs a name and something to do.")


@app.get("/api/automations")
async def list_automations(user_id: str = DEFAULT_USER):
    return [await automation_dict(a) for a in automations.list(user_id)]


@app.post("/api/automations")
async def create_automation(body: AutomationIn):
    _check_text(body.name, body.prompt)
    automation = Automation(
        user_id=body.user_id, name=body.name.strip(), prompt=body.prompt.strip(),
        schedule=body.schedule, enabled=body.enabled,
    )
    automation.next_run_at = automation.schedule.next_after(datetime.now())
    automations.save(automation)
    return await automation_dict(automation)


@app.patch("/api/automations/{automation_id}")
async def update_automation(automation_id: str, body: AutomationPatch):
    automation = _own_automation(automation_id, body.user_id)
    _check_text(body.name if body.name is not None else automation.name,
                body.prompt if body.prompt is not None else automation.prompt)
    if body.name is not None:
        automation.name = body.name.strip()
    if body.prompt is not None:
        automation.prompt = body.prompt.strip()
    if body.schedule is not None:
        automation.schedule = body.schedule
    if body.enabled is not None:
        automation.enabled = body.enabled
    if body.schedule is not None or body.enabled:
        # Count from now, so resuming a paused automation doesn't immediately "catch up".
        automation.next_run_at = automation.schedule.next_after(datetime.now())
    automations.save(automation)
    return await automation_dict(automation)


@app.delete("/api/automations/{automation_id}")
async def delete_automation(automation_id: str, user_id: str = DEFAULT_USER):
    _own_automation(automation_id, user_id)
    automations.delete(automation_id)
    return {"ok": True}


@app.post("/api/automations/{automation_id}/run")
async def run_automation_now(automation_id: str, user_id: str = DEFAULT_USER):
    automation = _own_automation(automation_id, user_id)
    try:
        session_id = scheduler.start_run(automation, manual=True)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"session_id": session_id}


# --- Memory ----------------------------------------------------------------------
# Changes here reach NEW chats: a running chat keeps what it knew when it started.

@app.get("/api/memories")
async def list_memories(user_id: str = DEFAULT_USER):
    """All of the user's memories, newest first."""
    return [memory_dict(m) for m in reversed(agent.memory.store.list(user_id))]


@app.post("/api/memories")
async def add_memory(body: MemoryIn):
    if not body.content.strip():
        raise HTTPException(400, "The memory is empty.")
    item = agent.memory.store.add(body.user_id, body.content.strip(), scope=Scope.GLOBAL,
                                  summary=(body.summary or "").strip() or None)
    return memory_dict(item)


@app.delete("/api/memories/{memory_id}")
async def forget_memory(memory_id: int, user_id: str = DEFAULT_USER):
    if not agent.memory.store.delete(user_id, memory_id):
        raise HTTPException(404, "No such memory.")
    return {"ok": True}


@app.get("/api/memory/settings")
async def get_memory_settings(user_id: str = DEFAULT_USER):
    return agent.memory.settings.get(user_id)


@app.put("/api/memory/settings")
async def put_memory_settings(body: MemorySettingsIn):
    return agent.memory.settings.set(body.user_id, saving_enabled=body.saving_enabled, user_rules=body.user_rules)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backend for the Memory Agent desktop app.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
