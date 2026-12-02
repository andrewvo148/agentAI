"""
Automations: prompts the agent runs on a schedule, each run as its own chat session.

The scheduler lives inside server.py and checks every POLL_SECONDS, so it only runs while the server
is up. A run missed while it was down catches up once on the next start; the next run is then
scheduled from that moment, so a long outage never causes a burst of runs.

A run is an ordinary agent run: a tool that needs approval pauses it, and the chat waits in the
desktop app until the user answers.
"""
import asyncio
import json
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from agent import OUTPUT_DIR, Agent

POLL_SECONDS = 30
MAX_RUNS_KEPT = 20


class Schedule(BaseModel):
    kind: Literal["hourly", "daily", "weekdays", "weekly"] = "daily"
    time: str = "09:00"  # HH:MM; for hourly only the minutes count
    weekday: int = Field(0, ge=0, le=6)  # Monday = 0, for weekly

    @field_validator("time")
    @classmethod
    def _valid_time(cls, value: str) -> str:
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", value)
        if not match or int(match[1]) > 23 or int(match[2]) > 59:
            raise ValueError("time must be HH:MM")
        return f"{int(match[1]):02d}:{match[2]}"

    def next_after(self, after: datetime) -> datetime:
        """The first scheduled moment strictly after `after`."""
        hour, minute = (int(x) for x in self.time.split(":"))
        if self.kind == "hourly":
            candidate = after.replace(minute=minute, second=0, microsecond=0)
            return candidate if candidate > after else candidate + timedelta(hours=1)
        candidate = after.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= after:
            candidate += timedelta(days=1)
        while not self._runs_on(candidate):
            candidate += timedelta(days=1)
        return candidate

    def _runs_on(self, day: datetime) -> bool:
        if self.kind == "weekdays":
            return day.weekday() < 5
        if self.kind == "weekly":
            return day.weekday() == self.weekday
        return True


class Run(BaseModel):
    session_id: str
    started_at: datetime
    finished_at: Optional[datetime] = None
    status: Literal["running", "done", "needs_approval", "stopped", "failed"] = "running"
    summary: Optional[str] = None  # start of the answer, or the error


class Automation(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    user_id: str
    name: str
    prompt: str
    schedule: Schedule = Field(default_factory=Schedule)
    enabled: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    next_run_at: Optional[datetime] = None
    last_run_at: Optional[datetime] = None
    run_count: int = 0
    runs: List[Run] = Field(default_factory=list)  # newest first


class AutomationStore:
    """All automations in one JSON file; small enough to rewrite on every change."""

    def __init__(self, path: Path = OUTPUT_DIR / "automations.json"):
        self.path = Path(path)

    def all(self) -> List[Automation]:
        if not self.path.exists():
            return []
        data = self.path.read_text(encoding="utf-8").strip()
        return [Automation.model_validate(a) for a in json.loads(data)] if data else []

    def list(self, user_id: str) -> List[Automation]:
        return sorted((a for a in self.all() if a.user_id == user_id), key=lambda a: a.created_at)

    def get(self, automation_id: str) -> Automation | None:
        return next((a for a in self.all() if a.id == automation_id), None)

    def save(self, automation: Automation) -> None:
        others = [a for a in self.all() if a.id != automation.id]
        self._write(others + [automation])

    def delete(self, automation_id: str) -> None:
        self._write([a for a in self.all() if a.id != automation_id])

    def _write(self, automations: List[Automation]):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")  # write then rename, so a crash never leaves half a file
        body = "[\n" + ",\n".join(a.model_dump_json(indent=2) for a in automations) + "\n]\n"
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(self.path)


class Scheduler:
    """Starts due automations. One background loop; each run is its own task."""

    def __init__(self, agent: Agent, store: AutomationStore):
        self.agent = agent
        self.store = store
        self._loop_task: asyncio.Task | None = None
        self._running: Dict[str, asyncio.Task] = {}  # automation id -> its current run

    def start(self):
        self._loop_task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._loop_task:
            self._loop_task.cancel()

    async def _loop(self):
        while True:
            try:
                self.tick()
            except Exception as e:  # a bad file or one broken automation must not stop the scheduler
                print(f"  [automations] check failed: {type(e).__name__}: {e}")
            await asyncio.sleep(POLL_SECONDS)

    def tick(self, now: datetime | None = None):
        now = now or datetime.now()
        for automation in self.store.all():
            due = automation.enabled and automation.next_run_at and automation.next_run_at <= now
            if due and automation.id not in self._running:
                self.start_run(automation, now)

    def start_run(self, automation: Automation, now: datetime | None = None, manual: bool = False) -> str:
        """Record the run, schedule the next one, and run the agent in the background. Returns the chat id."""
        if automation.id in self._running:
            raise RuntimeError("This automation is already running.")
        now = now or datetime.now()
        session_id = f"auto_{automation.id}_{now:%Y%m%d_%H%M%S}"
        automation.runs = [Run(session_id=session_id, started_at=now)] + automation.runs[: MAX_RUNS_KEPT - 1]
        automation.run_count += 1
        automation.last_run_at = now
        if not manual:
            automation.next_run_at = automation.schedule.next_after(now)
        self.store.save(automation)
        print(f"  [automations] running '{automation.name}' as {session_id}")
        task = asyncio.create_task(self._run(automation.id, automation.prompt, automation.user_id, session_id))
        self._running[automation.id] = task
        task.add_done_callback(lambda _: self._running.pop(automation.id, None))
        return session_id

    def is_running(self, automation_id: str) -> bool:
        return automation_id in self._running

    async def _run(self, automation_id: str, prompt: str, user_id: str, session_id: str):
        try:
            # attended=False: no one is watching, so no reviewer self-approves; asks wait in the chat.
            result = await self.agent.run(prompt, session_id=session_id, user_id=user_id, attended=False)
            if result.status == "needs_approval":
                # Unattended runs never self-approve: the ask waits in the chat until a person answers.
                status, summary = "needs_approval", f"Waiting for approval: {result.detail}"
            elif result.status != "completed":
                status, summary = "stopped", result.detail or "Stopped without an answer"
            else:
                status, summary = "done", (result.answer or "")[:240]
        except Exception as e:
            status, summary = "failed", f"{type(e).__name__}: {e}"

        # Reload: the automation may have been edited (or deleted) while the run was going.
        automation = self.store.get(automation_id)
        if automation is None:
            return
        for run in automation.runs:
            if run.session_id == session_id:
                run.status, run.summary, run.finished_at = status, summary, datetime.now()
        self.store.save(automation)
