import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import ReactMarkdown from "react-markdown";
import type { ChatItem, Decision, PermissionMode, ToolItem, ToolStatus } from "./api";
import { ArrowUpIcon, ChevronIcon, PanelRightIcon, ShieldIcon, SidebarIcon, SparkIcon, StopIcon } from "./icons";

interface Props {
  title: string;
  model: string;
  items: ChatItem[];
  busy: boolean;
  activity: string | null;
  error: string | null;
  pending: ToolItem[];
  decisions: Record<string, Decision>;
  mode: PermissionMode;
  sidebarOpen: boolean;
  panelOpen: boolean;
  onShowSidebar: () => void;
  onTogglePanel: () => void;
  onModeChange: (mode: PermissionMode) => void;
  onSend: (text: string) => void;
  onStop: () => void;
  onDecide: (toolCallId: string, decision: Decision) => void;
  onDismissError: () => void;
}

interface Starter {
  title: string;
  detail: string;
  prompt: string;
  tag?: string;
}

const STARTERS: Starter[] = [
  {
    title: "Introduce yourself",
    detail: "Your name, your work and how you like answers. I'll remember it next time.",
    prompt: "Hi! I'm a backend developer working in Python. Please keep answers short and include code examples.",
  },
  {
    title: "Save a note to disk",
    detail: "Writes a Markdown file to output/notes",
    prompt: "Save a note titled todo saying: test the memory module",
    tag: "Asks first",
  },
  {
    title: "What do you remember about me?",
    detail: "Lists what was learned in earlier chats",
    prompt: "What do you remember about me?",
  },
];

const MODES: { value: PermissionMode; label: string; hint: string }[] = [
  { value: "interactive", label: "Ask for approval", hint: "Reads run on their own; actions that change things wait for your OK" },
  {
    value: "auto-approve",
    label: "Auto-approve",
    hint: "A reviewer model runs actions that clearly match what you asked; anything else still asks you",
  },
  { value: "discuss", label: "Read only", hint: "Actions that change things are refused, not asked about" },
  { value: "bypass-approvals", label: "Don't ask", hint: "Every action runs without asking; each is still recorded" },
];

const STATUS_LABEL: Record<ToolStatus, string> = {
  running: "Running",
  pending: "Needs approval",
  success: "Done",
  error: "Failed",
};

export function Chat(props: Props) {
  const { items, busy, activity, error, pending } = props;
  const [draft, setDraft] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const waiting = pending.length > 0;
  // While busy, a message steers the running answer; while actions wait, it skips them.
  const canSend = !!draft.trim();

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [items, activity, pending.length]);

  const submit = () => {
    if (!canSend) return;
    props.onSend(draft.trim());
    setDraft("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  const pickStarter = (s: Starter) => {
    setDraft(s.prompt);
    input.current?.focus();
  };

  return (
    <section className="chat">
      <header className="chat-head">
        <div className="chat-head-side">
          {!props.sidebarOpen && (
            <button className="icon-button" onClick={props.onShowSidebar} aria-label="Show sidebar" title="Show sidebar">
              <SidebarIcon />
            </button>
          )}
        </div>
        <h1 className="chat-title">{props.title}</h1>
        <div className="chat-head-side end">
          <button
            className={`icon-button ${props.panelOpen ? "active" : ""}`}
            onClick={props.onTogglePanel}
            aria-label={props.panelOpen ? "Hide details panel" : "Show details panel"}
            aria-pressed={props.panelOpen}
            title="Progress and memory"
          >
            <PanelRightIcon />
          </button>
        </div>
      </header>

      <div className="transcript" ref={scroller}>
        {items.length === 0 && !busy ? (
          <div className="welcome">
            <h2>
              <SparkIcon className="spark" />
              What can I help with?
            </h2>
            <p className="welcome-lede">
              Pick a starting point, or just type below. Tell me what to remember and I'll bring it back in later
              chats.
            </p>
            <ul className="starters">
              {STARTERS.map((s) => (
                <li key={s.title}>
                  <button className="starter" onClick={() => pickStarter(s)}>
                    <span className="starter-text">
                      <span className="starter-title">{s.title}</span>
                      <span className="starter-detail">{s.detail}</span>
                    </span>
                    {s.tag && <span className="starter-tag">{s.tag}</span>}
                    <ChevronIcon size={14} className="starter-chevron" />
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <ol className="items">
            {items.map((item) => (
              <li key={item.id} className={`item ${item.kind}`}>
                {item.kind === "user" && <div className="bubble">{item.text}</div>}
                {item.kind === "assistant" && (
                  <div className="answer">
                    <ReactMarkdown>{item.text}</ReactMarkdown>
                  </div>
                )}
                {item.kind === "tool" && <ToolRow tool={item} />}
              </li>
            ))}
            {busy && activity && (
              <li className="activity" role="status">
                <span className="pulse" aria-hidden="true" />
                {activity}
              </li>
            )}
            {!busy &&
              pending.map((call) => (
                <li key={call.id}>
                  <Approval call={call} decided={props.decisions[call.id]} onDecide={props.onDecide} />
                </li>
              ))}
          </ol>
        )}
      </div>

      <div className="composer-wrap">
        {error && (
          <div className="error" role="alert">
            <span>{error}</span>
            <button className="text-button" onClick={props.onDismissError}>
              Dismiss
            </button>
          </div>
        )}
        <div className={`composer ${waiting ? "blocked" : ""}`}>
          <textarea
            id="message"
            ref={input}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder={
              busy ? "Add to the running answer…" : waiting ? "Answer the action above, or send a message to skip it" : "Ask the agent…"
            }
            rows={Math.min(8, Math.max(2, draft.split("\n").length))}
            aria-label="Message"
          />
          <div className="composer-bar">
            <label className="mode" title={MODES.find((m) => m.value === props.mode)?.hint}>
              <ShieldIcon size={14} />
              <select
                value={props.mode}
                onChange={(e) => props.onModeChange(e.target.value as PermissionMode)}
                aria-label="Permission mode"
              >
                {MODES.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
            <span className="composer-end">
              <span className="model-chip" title="Local model served by Ollama">
                <span className="model-dot" aria-hidden="true" />
                {props.model}
              </span>
              {busy && !draft.trim() ? (
                <button className="send stop" onClick={props.onStop} aria-label="Stop" title="Stop the answer">
                  <StopIcon />
                </button>
              ) : (
                <button className="send" onClick={submit} disabled={!canSend} aria-label="Send" title="Send (Enter)">
                  <ArrowUpIcon />
                </button>
              )}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

function formatArgs(args: Record<string, unknown>): string {
  return Object.entries(args)
    .map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`)
    .join(", ");
}

function ToolRow({ tool }: { tool: ToolItem }) {
  return (
    <details className={`tool ${tool.status}`}>
      <summary>
        <ChevronIcon size={13} className="tool-chevron" />
        <span className="tool-name">{tool.name}</span>
        <span className="tool-args">{formatArgs(tool.arguments)}</span>
        <span className={`status ${tool.status}`}>{STATUS_LABEL[tool.status]}</span>
      </summary>
      <div className="tool-body">
        <span className="label">Arguments</span>
        <pre>{JSON.stringify(tool.arguments, null, 2)}</pre>
        {tool.result !== null && (
          <>
            <span className="label">{tool.status === "error" ? "Error" : "Result"}</span>
            <pre>{tool.result}</pre>
          </>
        )}
        {tool.approval && <span className="label">Approval: {tool.approval}</span>}
      </div>
    </details>
  );
}

function Approval({
  call,
  decided,
  onDecide,
}: {
  call: ToolItem;
  decided: Decision | undefined;
  onDecide: (id: string, decision: Decision) => void;
}) {
  return (
    <div className="approval" role="group" aria-label={`Approve ${call.name}`}>
      <p className="approval-title">
        <ShieldIcon size={15} />
        <span>
          Allow <code>{call.name}</code>?
        </span>
      </p>
      {call.review_note && <p className="hint">Reviewer: {call.review_note}</p>}
      <dl className="approval-args">
        {Object.entries(call.arguments).map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{typeof v === "string" ? v : JSON.stringify(v)}</dd>
          </div>
        ))}
      </dl>
      {decided === undefined ? (
        <div className="approval-actions">
          <button className="button primary" onClick={() => onDecide(call.id, true)}>
            Allow
          </button>
          <button className="button" onClick={() => onDecide(call.id, "always")}>
            {/* A command tool can do anything, so "always" covers only this exact command. */}
            {call.name === "run_shell" ? "Always allow this command" : "Always allow in this chat"}
          </button>
          <button className="button" onClick={() => onDecide(call.id, false)}>
            Decline
          </button>
        </div>
      ) : (
        <p className="hint">{decided ? "Allowed" : "Declined"} · waiting for your other decisions</p>
      )}
    </div>
  );
}
