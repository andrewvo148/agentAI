import { useState, type FormEvent } from "react";
import type { Automation, AutomationDraft, AutomationRun, RunStatus, Schedule } from "./api";
import { ChevronIcon, ClockIcon, InfoIcon, PlayIcon, PlusIcon, SidebarIcon } from "./icons";
import { describeSchedule, formatWhen, WEEKDAYS } from "./schedule";

interface Props {
  automations: Automation[];
  selectedId: string | null;
  sidebarOpen: boolean;
  onShowSidebar: () => void;
  onSelect: (id: string | null) => void;
  onCreate: (draft: AutomationDraft) => Promise<void>;
  onUpdate: (id: string, patch: Partial<AutomationDraft> & { enabled?: boolean }) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
  onRunNow: (id: string) => Promise<void>;
  onOpenChat: (sessionId: string) => void;
}

const RUN_LABEL: Record<RunStatus, string> = {
  running: "Running",
  done: "Done",
  needs_approval: "Needs approval",
  stopped: "Stopped",
  failed: "Failed",
};

export function AutomationsPage(props: Props) {
  const { automations } = props;
  const [creating, setCreating] = useState(false);

  return (
    <section className="page">
      {!props.sidebarOpen && (
        <div className="page-bar">
          <button className="icon-button" onClick={props.onShowSidebar} aria-label="Show sidebar" title="Show sidebar">
            <SidebarIcon />
          </button>
        </div>
      )}
      <div className="page-inner">
        <header className="page-head">
          <div>
            <h1>Automations</h1>
            <p>Prompts the agent runs on a schedule. Each run is a chat you can open.</p>
          </div>
          <button className="button with-icon" onClick={() => setCreating(true)} disabled={creating}>
            <PlusIcon size={14} />
            New automation
          </button>
        </header>
        <p className="page-note">
          <InfoIcon size={14} />
          Runs only while the agent's server is up (the app is open). A missed run catches up once when it next starts.
        </p>

        {creating && (
          <div className="card">
            <AutomationForm
              submitLabel="Create automation"
              onSubmit={async (draft) => {
                await props.onCreate(draft);
                setCreating(false);
              }}
              onCancel={() => setCreating(false)}
            />
          </div>
        )}

        {automations.length === 0 && !creating ? (
          <div className="card empty-card">
            <ClockIcon size={22} />
            <p>No automations yet.</p>
            <p className="hint">For example: every weekday at 8:30, save a note with today's priorities.</p>
          </div>
        ) : (
          <ul className="automation-list">
            {automations.map((a) => (
              <li key={a.id}>
                <AutomationCard
                  automation={a}
                  open={props.selectedId === a.id}
                  onToggle={() => props.onSelect(props.selectedId === a.id ? null : a.id)}
                  {...props}
                />
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

function summaryLine(a: Automation): string {
  const parts = [describeSchedule(a.schedule)];
  if (!a.enabled) parts.push("paused");
  else if (a.next_run_at) parts.push(`next ${formatWhen(a.next_run_at)}`);
  parts.push(`${a.run_count} ${a.run_count === 1 ? "run" : "runs"}`);
  return parts.join(" · ");
}

function AutomationCard({
  automation: a,
  open,
  onToggle,
  onUpdate,
  onDelete,
  onRunNow,
  onOpenChat,
}: Props & { automation: Automation; open: boolean; onToggle: () => void }) {
  const [editing, setEditing] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const act = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <article className={`card automation ${open ? "open" : ""} ${a.enabled ? "" : "paused"}`}>
      <button className="automation-head" onClick={onToggle} aria-expanded={open}>
        <span className="automation-title">
          {a.name}
          {a.running && <span className="pill running">Running</span>}
          {!a.enabled && <span className="pill">Paused</span>}
        </span>
        <span className="automation-meta">
          <ClockIcon size={13} />
          {summaryLine(a)}
        </span>
        <ChevronIcon size={14} className="automation-chevron" />
      </button>

      {open && (
        <div className="automation-body">
          {editing ? (
            <AutomationForm
              initial={a}
              submitLabel="Save changes"
              onSubmit={async (draft) => {
                await onUpdate(a.id, draft);
                setEditing(false);
              }}
              onCancel={() => setEditing(false)}
            />
          ) : (
            <>
              <div className="field-view">
                <span className="label">Prompt</span>
                <p className="prompt">{a.prompt}</p>
              </div>

              <div className="automation-actions">
                <button className="button primary with-icon" disabled={busy || a.running} onClick={() => act(() => onRunNow(a.id))}>
                  <PlayIcon size={13} />
                  {a.running ? "Running…" : "Run now"}
                </button>
                <button className="button" disabled={busy} onClick={() => setEditing(true)}>
                  Edit
                </button>
                <button className="button" disabled={busy} onClick={() => act(() => onUpdate(a.id, { enabled: !a.enabled }))}>
                  {a.enabled ? "Pause" : "Resume"}
                </button>
                <span className="spacer" />
                {confirmDelete ? (
                  <span className="confirm">
                    Delete this automation? Its past chats are kept.
                    <button className="text-button danger" onClick={() => act(() => onDelete(a.id))}>
                      Delete
                    </button>
                    <button className="text-button" onClick={() => setConfirmDelete(false)}>
                      Keep
                    </button>
                  </span>
                ) : (
                  <button className="text-button danger" onClick={() => setConfirmDelete(true)}>
                    Delete
                  </button>
                )}
              </div>
              {error && <p className="form-error">{error}</p>}

              <div className="field-view">
                <span className="label">Recent runs</span>
                {a.runs.length === 0 ? (
                  <p className="hint">No runs yet. Use Run now to try it.</p>
                ) : (
                  <ul className="runs">
                    {a.runs.map((run) => (
                      <RunRow key={run.session_id} run={run} onOpen={() => onOpenChat(run.session_id)} />
                    ))}
                  </ul>
                )}
              </div>
            </>
          )}
        </div>
      )}
    </article>
  );
}

function RunRow({ run, onOpen }: { run: AutomationRun; onOpen: () => void }) {
  return (
    <li className="run">
      <span className={`run-status ${run.status}`}>{RUN_LABEL[run.status]}</span>
      <span className="run-when">{formatWhen(run.started_at)}</span>
      <span className="run-summary">{run.summary ?? ""}</span>
      {run.status === "running" ? (
        <span className="hint">Opens when finished</span>
      ) : (
        <button className="text-button" onClick={onOpen}>
          Open chat
        </button>
      )}
    </li>
  );
}

const DEFAULT_SCHEDULE: Schedule = { kind: "daily", time: "09:00", weekday: 0 };

function AutomationForm({
  initial,
  submitLabel,
  onSubmit,
  onCancel,
}: {
  initial?: Automation;
  submitLabel: string;
  onSubmit: (draft: AutomationDraft) => Promise<void>;
  onCancel: () => void;
}) {
  const key = initial?.id ?? "new";
  const [name, setName] = useState(initial?.name ?? "");
  const [prompt, setPrompt] = useState(initial?.prompt ?? "");
  const [schedule, setSchedule] = useState<Schedule>(initial?.schedule ?? DEFAULT_SCHEDULE);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const minute = schedule.time.split(":")[1];

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!name.trim() || !prompt.trim()) {
      setError("Give it a name and say what the agent should do.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await onSubmit({ name: name.trim(), prompt: prompt.trim(), schedule });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setSaving(false);
    }
  };

  return (
    <form className="automation-form" onSubmit={submit}>
      <label htmlFor={`auto-name-${key}`}>Name</label>
      <input
        id={`auto-name-${key}`}
        value={name}
        onChange={(e) => setName(e.target.value)}
        placeholder="Morning priorities"
        autoFocus
      />

      <label htmlFor={`auto-prompt-${key}`}>What should the agent do?</label>
      <textarea
        id={`auto-prompt-${key}`}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        rows={3}
        placeholder="Save a note titled priorities with the three things I said matter most this week."
      />

      <span className="form-label">Schedule</span>
      <div className="schedule-row">
        <select
          id={`auto-kind-${key}`}
          aria-label="Repeat"
          value={schedule.kind}
          onChange={(e) => setSchedule({ ...schedule, kind: e.target.value as Schedule["kind"] })}
        >
          <option value="hourly">Every hour</option>
          <option value="daily">Every day</option>
          <option value="weekdays">Weekdays</option>
          <option value="weekly">Every week</option>
        </select>
        {schedule.kind === "weekly" && (
          <select
            id={`auto-day-${key}`}
            aria-label="Day"
            value={schedule.weekday}
            onChange={(e) => setSchedule({ ...schedule, weekday: Number(e.target.value) })}
          >
            {WEEKDAYS.map((d, i) => (
              <option key={d} value={i}>
                on {d}
              </option>
            ))}
          </select>
        )}
        {schedule.kind === "hourly" ? (
          <label className="inline">
            at minute
            <input
              id={`auto-minute-${key}`}
              type="number"
              min={0}
              max={59}
              value={Number(minute)}
              onChange={(e) => {
                const m = Math.min(59, Math.max(0, Number(e.target.value) || 0));
                setSchedule({ ...schedule, time: `00:${String(m).padStart(2, "0")}` });
              }}
            />
          </label>
        ) : (
          <label className="inline">
            at
            <input
              id={`auto-time-${key}`}
              type="time"
              value={schedule.time}
              onChange={(e) => e.target.value && setSchedule({ ...schedule, time: e.target.value })}
            />
          </label>
        )}
      </div>
      <p className="hint">
        {describeSchedule(schedule)}. Steps that need approval, like saving a note, wait for you in the run's chat.
      </p>

      {error && <p className="form-error">{error}</p>}
      <div className="form-actions">
        <button type="submit" className="button primary" disabled={saving}>
          {saving ? "Saving…" : submitLabel}
        </button>
        <button type="button" className="button" onClick={onCancel} disabled={saving}>
          Cancel
        </button>
      </div>
    </form>
  );
}
