"""
Long-term memory for the agent in agent.py, the design of OpenWorker (github.com/andrewyng/openworker,
coworker/memory/): what it learns in one session, it knows in the next.

  write     the agent decides: it calls `remember` for durable facts, guided by conservative rules
            (MEMORY_GUIDANCE), and corrects or retires them with `memory_update` / `memory_forget` by the
            [#id] shown in its known-memories list, so corrections replace stale facts instead of piling
            up next to them. Nothing is extracted behind its back.
  retrieve  every memory of the user (global) and of the current project (workspace) goes into the
            instructions once, when a session starts. Past ~8k characters the list switches to index mode:
            the newest 10 in full, one-line summaries for the rest, details via `memory_read`.
            `memory_search` finds memories by keyword (SQLite FTS5).
  control   per user: a switch that stops saving (what is known stays usable) and the user's own rules,
            injected verbatim and outranking learned memories. The agent can't write either.

  agent = Agent(llm, memory=Memory(), session_manager=FileSessionManager(), context_window=16384)

Run:  python memory.py [--session ID] [--user NAME]     (chat; type "exit" to end)
"""
import argparse
import asyncio
import json
import re
import sqlite3
import threading
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel

from agent import (
    BASE_URL,
    OUTPUT_DIR,
    Agent,
    ExecutionContext,
    FileSessionManager,
    FunctionTool,
    LlmClient,
    ToolCall,
)
from permissions import RiskClass
from shell import shell_tool

DEFAULT_USER = "default"


# --- Store ----------------------------------------------------------------------

class Scope(str, Enum):
    GLOBAL = "global"  # about the user: applies everywhere
    WORKSPACE = "workspace"  # about one project


class MemoryItem(BaseModel):
    id: int
    user_id: str
    scope: Scope
    content: str
    summary: Optional[str] = None  # one-line gist, shown in index mode
    workspace: Optional[str] = None
    created_at: Optional[str] = None


class MemoryStore:
    """Memories in SQLite, with an FTS5 index for search (LIKE matching where FTS5 is missing).
    Every method is scoped to one user. Thread-safe: tools run in worker threads."""

    def __init__(self, path: Path = OUTPUT_DIR / "memory.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT,
                workspace TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )""")
        self._fts = True
        try:
            # A companion index kept in sync by triggers.
            self._conn.executescript("""
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
                    USING fts5(content, summary, content=memories, content_rowid=id);
                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, content, summary) VALUES (new.id, new.content, new.summary);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, summary)
                    VALUES ('delete', old.id, old.content, old.summary);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, summary)
                    VALUES ('delete', old.id, old.content, old.summary);
                    INSERT INTO memories_fts(rowid, content, summary) VALUES (new.id, new.content, new.summary);
                END;""")
        except sqlite3.OperationalError:
            self._fts = False
        self._conn.commit()

    def add(self, user_id: str, content: str, *, scope: Scope = Scope.GLOBAL, summary: str | None = None,
            workspace: str | None = None) -> MemoryItem:
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO memories (user_id, scope, content, summary, workspace) VALUES (?, ?, ?, ?, ?)",
                (user_id, Scope(scope).value, content, summary, workspace),
            )
            self._conn.commit()
            return self.get(user_id, cursor.lastrowid)

    def get(self, user_id: str, item_id: int) -> MemoryItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE id = ? AND user_id = ?", (item_id, user_id)
            ).fetchone()
        return MemoryItem(**row) if row else None

    def list(self, user_id: str, *, scope: Scope | None = None, workspace: str | None = None) -> List[MemoryItem]:
        """Oldest first."""
        sql, params = "SELECT * FROM memories WHERE user_id = ?", [user_id]
        if scope is not None:
            sql += " AND scope = ?"
            params.append(Scope(scope).value)
        if workspace is not None:
            sql += " AND workspace = ?"
            params.append(workspace)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY id", params).fetchall()
        return [MemoryItem(**row) for row in rows]

    def update(self, user_id: str, item_id: int, content: str, *, summary: str | None = None) -> MemoryItem | None:
        with self._lock:
            if summary is not None:
                self._conn.execute(
                    "UPDATE memories SET content = ?, summary = ? WHERE id = ? AND user_id = ?",
                    (content, summary, item_id, user_id),
                )
            else:
                self._conn.execute(
                    "UPDATE memories SET content = ? WHERE id = ? AND user_id = ?", (content, item_id, user_id)
                )
            self._conn.commit()
        return self.get(user_id, item_id)

    def delete(self, user_id: str, item_id: int) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (item_id, user_id))
            self._conn.commit()
        return cursor.rowcount > 0

    def search(self, user_id: str, query: str, *, limit: int = 5, workspace: str | None = None) -> List[MemoryItem]:
        """The user's global memories, and this workspace's, matching every word of `query` (as a prefix)."""
        words = re.findall(r"\w+", query or "")
        if not words:
            return []
        where = "m.user_id = ? AND (m.scope = 'global' OR (m.scope = 'workspace' AND m.workspace IS ?))"
        with self._lock:
            if self._fts:
                try:
                    rows = self._conn.execute(
                        "SELECT m.* FROM memories m JOIN memories_fts f ON m.id = f.rowid "
                        f"WHERE memories_fts MATCH ? AND {where} ORDER BY f.rank LIMIT ?",
                        (" ".join(f'"{w}"*' for w in words), user_id, workspace, limit),
                    ).fetchall()
                    return [MemoryItem(**row) for row in rows]
                except sqlite3.OperationalError:
                    pass
            pattern = f"%{query.strip()}%"
            rows = self._conn.execute(
                f"SELECT * FROM memories m WHERE (m.content LIKE ? OR m.summary LIKE ?) AND {where} "
                "ORDER BY m.id DESC LIMIT ?",
                (pattern, pattern, user_id, workspace, limit),
            ).fetchall()
        return [MemoryItem(**row) for row in rows]


class MemorySettings:
    """Per user: whether saving is on, and the user's own rules. Settings, not memories: the agent
    never writes them; only the user does (server.py's /api/memory/settings)."""

    MAX_RULES_CHARS = 20_000  # big enough for any real rule list; a paste accident can't bloat every prompt

    def __init__(self, path: Path = OUTPUT_DIR / "memory_settings.json"):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def get(self, user_id: str) -> dict:
        data = self._load().get(user_id) or {}
        return {"saving_enabled": bool(data.get("saving_enabled", True)), "user_rules": str(data.get("user_rules") or "")}

    def set(self, user_id: str, *, saving_enabled: bool | None = None, user_rules: str | None = None) -> dict:
        with self._lock:
            data = self._load()
            current = data.setdefault(user_id, {})
            if saving_enabled is not None:
                current["saving_enabled"] = bool(saving_enabled)
            if user_rules is not None:
                current["user_rules"] = user_rules[: self.MAX_RULES_CHARS]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.get(user_id)


# --- What goes into the instructions -----------------------------------------------

# When to remember. Without these rules models either never call `remember` or save noise. The
# conservative bias is deliberate: a wrong memory feels broken and creepy at once; a missing one
# merely means the user repeats themselves.
# One change from OpenWorker: its "when you save, say so in your reply" line made qwen2.5:7b write the
# sentence INSTEAD of calling the tool (0 of 4 saves in a test; 3 of 4 with the line below instead).
MEMORY_GUIDANCE = """Memory:
- You have persistent memory across sessions. Use `remember` for durable facts: the user's corrections and stated preferences (include the why), and project context you couldn't work out again from what you can see. Scope by what the fact is about: facts about the user -> "global"; facts about the current project -> "workspace". Always pass a one-line summary (15 words max) alongside the full content.
- Save conservatively - a wrong memory costs more than a missing one. Save only clearly durable facts ("from now on", "always", "in all my chats"). Ambiguous one-off phrasing ("I prefer simple talking"): apply it now, don't save it. But when the user explicitly asks you to remember something, always save it.
- Sensitive topics (health, finances, relationships, beliefs): never save silently. Ask first - "Want me to remember this for next time?" - and save only on a yes.
- Saving happens ONLY by calling the `remember` tool. Never say you will remember something without calling it in the same turn.
- Don't save details that only matter to the current task. Use absolute dates, never "yesterday".
- Before saving, check the known-memories list: if an entry already covers it, revise that entry with `memory_update` instead of adding a near-duplicate; retire wrong or obsolete entries with `memory_forget`.
- Memories reflect when they were written. If one names a file, flag, or URL, verify it still exists before relying on it."""

# Added (per call) when the user turned saving off. Off means "stop learning", not "forget": known
# memories stay usable. Without this notice a model asked to remember something, with tools that
# refuse, tends to pretend it saved it.
MEMORY_OFF_NOTICE = """Saving new memories is turned off in this user's settings. What you already know about them (the known-memories list, if any) is still true and you should keep using it - but you have no way to save, change, or delete anything, and nothing new from this conversation will carry over to future ones. If the user asks you to remember something new, state both halves plainly: you'll keep it in mind for the rest of this conversation, but it won't be saved once the conversation ends - they can turn saving back on in the memory settings. Never imply you saved, noted, or will remember anything new."""

# Below this rendered size every memory is shown in full; above it, index mode. ~2k tokens: a typical
# memory is 20-40 tokens, so this trips only past ~50-100 memories.
INDEX_THRESHOLD_CHARS = 8_000
INDEX_FULL_NEWEST = 10  # in index mode the newest stay in full: recent facts are the most relevant
_INDEX_NOTE = (
    "(Some memories above show only a one-line summary. Call memory_read with the [#id]s before acting on "
    "anything a summary hints at.)"
)


def _index_line(item: MemoryItem) -> str:
    text = (item.summary or "").strip()
    if not text:
        first = item.content.strip().splitlines()[0] if item.content.strip() else ""
        text = first if len(first) <= 80 else first[:77] + "..."
    return f"- [#{item.id}] {text}"


def format_memories(items: List[MemoryItem]) -> str:
    """All memories in full. Ids are shown so the agent can revise (memory_update) or retire (memory_forget) one."""
    if not items:
        return ""
    return "Known memories (from earlier sessions):\n" + "\n".join(f"- [#{i.id}] {i.content}" for i in items)


def format_memory_index(items: List[MemoryItem], full_newest: int = INDEX_FULL_NEWEST) -> str:
    if not items:
        return ""
    newest = {i.id for i in sorted(items, key=lambda i: i.id)[-full_newest:]}
    lines = [f"- [#{i.id}] {i.content}" if i.id in newest else _index_line(i) for i in items]
    return "Known memories (from earlier sessions):\n" + "\n".join(lines) + f"\n{_INDEX_NOTE}"


def render_memory_block(items: List[MemoryItem], threshold_chars: int = INDEX_THRESHOLD_CHARS) -> str:
    """Full while it's affordable; index mode once the full list is over the threshold."""
    full = format_memories(items)
    return full if len(full) <= threshold_chars else format_memory_index(items)


def format_user_rules(rules: str) -> str:
    text = (rules or "").strip()
    if not text:
        return ""
    return (
        "User rules (written by the user in their settings; always follow these - on any conflict they "
        f"outrank learned memories):\n{text}"
    )


def memory_dict(item: MemoryItem) -> dict:
    return item.model_dump(mode="json")


# --- The agent's side -------------------------------------------------------------

class Memory:
    """
    What Agent(memory=...) uses: tools() for the agent's explicit paths into memory, session_snapshot()
    for what it knows when a session starts, turn_notice() for the live saving switch.
    `workspace` is the project key for workspace-scoped memories; None (a plain chat) keeps everything global.
    """

    def __init__(self, store: MemoryStore | None = None, settings: MemorySettings | None = None,
                 workspace: str | None = None):
        self.store = store or MemoryStore()
        self.settings = settings or MemorySettings()
        self.workspace = workspace

    def saving_enabled(self, user_id: str | None) -> bool:
        return self.settings.get(user_id or DEFAULT_USER)["saving_enabled"]

    def known(self, user_id: str | None) -> List[MemoryItem]:
        user_id = user_id or DEFAULT_USER
        items = self.store.list(user_id, scope=Scope.GLOBAL)
        if self.workspace is not None:
            items += self.store.list(user_id, scope=Scope.WORKSPACE, workspace=self.workspace)
        return items

    def session_snapshot(self, user_id: str | None) -> dict:
        """{"instructions": user rules + guidance + known memories, "memories": [dicts]}, saved in the session."""
        items = self.known(user_id)
        rules = format_user_rules(self.settings.get(user_id or DEFAULT_USER)["user_rules"])
        parts = [rules, MEMORY_GUIDANCE, render_memory_block(items)]
        return {"instructions": "\n\n".join(p for p in parts if p), "memories": [memory_dict(i) for i in items]}

    def turn_notice(self, user_id: str | None) -> str | None:
        return None if self.saving_enabled(user_id) else MEMORY_OFF_NOTICE

    def tools(self) -> List[FunctionTool]:
        """
        remember / memory_update / memory_forget write; memory_read / memory_search read. The write tools
        are always registered and refuse while saving is off, so the switch applies to sessions that are
        already running, in both directions. Reading never stops (off = stop learning, not amnesia).
        """
        store, workspace = self.store, self.workspace
        off_error = (
            "Saving memories is turned off in the user's settings (they can turn it back on there). Nothing "
            "was saved - tell the user plainly instead of implying you remembered it."
        )

        def user(context: ExecutionContext) -> str:
            return context.user_id or DEFAULT_USER

        def announce(context: ExecutionContext, item: MemoryItem, previous: str | None = None):
            """Tell the UI (reported as "memory_saved" when the run ends), with the old text for an edit."""
            context.memory_writes.append({**memory_dict(item), "previous": previous})
            print(f"  [memory] {'updated' if previous is not None else 'saved'} #{item.id}: {item.content}")

        def remember(content: str, context: ExecutionContext, summary: str = "", scope: str = "global") -> dict:
            """Save a durable memory (a fact or preference) to recall in future sessions.
            Check the known-memories list first: if one already covers this, use memory_update instead of
            saving a near-duplicate.

            Args:
                content: The thing to remember, with the why.
                summary: One-line gist (15 words max) shown in compact listings.
                scope: "global" (facts about the user - applies everywhere) or "workspace" (facts about
                    this project only).
            """
            if not self.saving_enabled(user(context)):
                return {"saved": False, "error": off_error}
            chosen = Scope.WORKSPACE if scope == "workspace" and workspace is not None else Scope.GLOBAL
            item = store.add(
                user(context), content.strip(), scope=chosen, summary=summary.strip() or None,
                workspace=workspace if chosen is Scope.WORKSPACE else None,
            )
            announce(context, item)
            return {"id": item.id, "scope": item.scope.value, "saved": True}

        def memory_read(memory_ids: List[int], context: ExecutionContext) -> dict:
            """Read the full content of memories by id (use when the known-memories list shows only a
            one-line summary and you need the details before acting).

            Args:
                memory_ids: The [#id]s to fetch.
            """
            found, missing = [], []
            for memory_id in memory_ids:
                item = store.get(user(context), int(memory_id))
                if item is None:
                    missing.append(int(memory_id))
                else:
                    found.append({"id": item.id, "scope": item.scope.value, "content": item.content})
            return {"memories": found, **({"missing": missing} if missing else {})}

        def memory_update(memory_id: int, content: str, context: ExecutionContext, summary: str = "") -> dict:
            """Rewrite an existing memory with corrected or refined content.

            Args:
                memory_id: The memory's id, from the [#id] in the known-memories list.
                content: The full corrected memory text (replaces the old text).
                summary: Corrected one-line gist (15 words max).
            """
            if not self.saving_enabled(user(context)):
                return {"updated": False, "error": off_error}
            existing = store.get(user(context), memory_id)  # before the write, so the UI can show what changed
            if existing is None:
                return {"updated": False, "error": f"no memory with id {memory_id}"}
            item = store.update(user(context), memory_id, content.strip(), summary=summary.strip() or None)
            announce(context, item, previous=existing.content)
            return {"updated": True, "id": item.id}

        def memory_forget(memory_id: int, context: ExecutionContext) -> dict:
            """Delete a memory that turned out to be wrong or is no longer true.

            Args:
                memory_id: The memory's id, from the [#id] in the known-memories list.
            """
            if not self.saving_enabled(user(context)):
                return {"deleted": False, "error": off_error}
            if store.delete(user(context), memory_id):
                print(f"  [memory] forgot #{memory_id}")
                return {"deleted": True, "id": memory_id}
            return {"deleted": False, "error": f"no memory with id {memory_id}"}

        def memory_search(query: str, context: ExecutionContext, limit: int = 5) -> dict:
            """Search memories by keyword or topic.

            Args:
                query: Words or phrase to search for.
                limit: Maximum number of memories to return.
            """
            items = store.search(user(context), query, limit=limit, workspace=workspace)
            return {"memories": [
                {"id": i.id, "scope": i.scope.value, "content": i.content, "summary": i.summary} for i in items
            ]}

        # Writes to the user's own memory store: READ class (no outside effect, nothing to approve), but run in order.
        return [FunctionTool(f) for f in (remember, memory_update, memory_forget)] + [
            FunctionTool(f, parallel_safe=True) for f in (memory_read, memory_search)
        ]


# --- Demo: a chat that remembers ----------------------------------------------

MODEL = "qwen2.5:7b-16k"  # tool calling is much more reliable than llama3.2:3b
NUM_CTX = 16384
NOTES_DIR = OUTPUT_DIR / "notes"

INSTRUCTIONS = """You are a helpful assistant that remembers earlier conversations with the user.
You act only through your tools: run_shell runs commands on the user's machine (the user approves each one),
save_note writes a note when the user asks you to write something down.
When the user asks you to run or check something, call run_shell yourself instead of telling them to run it.
Never say you ran, saved or checked something unless you called the tool and saw its result."""


def save_note(title: str, text: str, context: ExecutionContext) -> str:
    """Save a note to a file. The user must approve each call."""
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    path = NOTES_DIR / (re.sub(r"[^\w-]+", "_", title).strip("_")[:60] or "note")
    path = path.with_suffix(".md")
    path.write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
    record_artifact(context, path, title)
    return f"Saved to {path}"


def record_artifact(context: ExecutionContext, path: Path, title: str):
    """Remember in the session which files this chat produced (shown as Artifacts in the desktop app)."""
    artifacts = [a for a in context.state.get("artifacts", []) if a["path"] != str(path)]
    artifacts.append({"path": str(path), "title": title, "created_at": datetime.now().isoformat()})
    context.state["artifacts"] = artifacts


async def ask_confirmations(calls: List[ToolCall]) -> Dict[str, bool]:
    decisions = {}
    for call in calls:
        answer = await asyncio.to_thread(input, f"Allow {call.name}({json.dumps(call.arguments, ensure_ascii=False)})? [y/N] ")
        decisions[call.tool_call_id] = answer.strip().lower() in ("y", "yes")
    return decisions


def build_chat_agent(session_manager=None) -> Agent:
    """The chat agent used by this demo and by server.py (the desktop app's backend)."""
    llm = LlmClient(f"ollama_chat/{MODEL}", api_base=BASE_URL.removesuffix("/v1"), num_ctx=NUM_CTX, temperature=0, num_retries=2)
    return Agent(
        llm=llm,
        tools=[
            FunctionTool(save_note, risk=RiskClass.WRITE_LOCAL),  # writes a file: asks first by default
            shell_tool(),  # runs commands: asks first, "always" covers only that exact command
        ],
        instructions=INSTRUCTIONS,
        name="assistant",
        session_manager=session_manager or FileSessionManager(),  # conversation survives between runs (and restarts)
        memory=Memory(),          # the agent saves with `remember`; known memories are fixed per session
        context_window=NUM_CTX,   # compacts at 80% of it, leaving the rest for the reply
    )


async def main(session_id: str, user_id: str):
    agent = build_chat_agent()
    sessions = agent.session_manager

    session = await sessions.get(session_id)
    if session and session.events:
        print(f"Continuing session {session_id} ({len(session.events)} events).")
    else:
        print(f"New session {session_id}.")
    print('Type "exit" to end; the session is kept.\n')

    while True:
        session = await sessions.get_or_create(session_id, user_id)
        if session.pending_tool_calls:  # paused, possibly in an earlier process
            result = await agent.run(
                session_id=session_id, user_id=user_id, confirmations=await ask_confirmations(session.pending_tool_calls)
            )
        else:
            question = (await asyncio.to_thread(input, "you> ")).strip()
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            result = await agent.run(question, session_id=session_id, user_id=user_id)
        if result.status == "completed":
            print(f"assistant> {result.answer}\n")
        elif result.status != "needs_approval":
            print(f"assistant> ({result.status}: {result.detail})\n")

    print(f"Resume with: python memory.py --session {session_id} --user {user_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with an agent that remembers.")
    parser.add_argument("--session", default=f"chat_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--user", default=DEFAULT_USER)
    args = parser.parse_args()
    asyncio.run(main(args.session, args.user))
