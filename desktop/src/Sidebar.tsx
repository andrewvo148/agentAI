import { useEffect, useRef, useState } from "react";
import type { Automation, SessionSummary } from "./api";
import { ChevronUpIcon, ClockIcon, PlusIcon, SearchIcon, SidebarIcon, TrashIcon } from "./icons";
import { describeSchedule } from "./schedule";
import { relativeTime } from "./time";

interface Props {
  view: "chat" | "automations";
  sessions: SessionSummary[];
  automations: Automation[];
  currentId: string;
  userId: string;
  onNew: () => void;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onUserChange: (userId: string) => void;
  onCollapse: () => void;
  onShowAutomations: (automationId?: string) => void;
}

export function Sidebar(props: Props) {
  const { sessions, automations, currentId, userId, view } = props;
  const [searching, setSearching] = useState(false);
  const [query, setQuery] = useState("");
  const [confirming, setConfirming] = useState<string | null>(null);
  const [editingUser, setEditingUser] = useState(false);
  const [draftUser, setDraftUser] = useState(userId);
  const searchInput = useRef<HTMLInputElement>(null);

  useEffect(() => setDraftUser(userId), [userId]);
  useEffect(() => {
    if (searching) searchInput.current?.focus();
  }, [searching]);

  const shown = query.trim()
    ? sessions.filter((s) => s.title.toLowerCase().includes(query.trim().toLowerCase()))
    : sessions;

  const commitUser = () => {
    setEditingUser(false);
    props.onUserChange(draftUser);
  };

  return (
    <aside className="sidebar">
      <div className="brand-row">
        <button className="icon-button" onClick={props.onCollapse} aria-label="Hide sidebar" title="Hide sidebar">
          <SidebarIcon />
        </button>
        <span className="brand">Memory Agent</span>
        <span className="badge">LOCAL</span>
      </div>

      <button className="new-chat" onClick={props.onNew}>
        <PlusIcon />
        New chat
      </button>

      <nav className="nav">
        {searching ? (
          <div className="search-field">
            <SearchIcon />
            <input
              id="search-chats"
              ref={searchInput}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setQuery("");
                  setSearching(false);
                }
              }}
              onBlur={() => !query && setSearching(false)}
              placeholder="Search chats"
              aria-label="Search chats"
              autoComplete="off"
            />
          </div>
        ) : (
          <button className="nav-item" onClick={() => setSearching(true)}>
            <SearchIcon />
            Search
          </button>
        )}
        <button
          className={`nav-item ${view === "automations" ? "active" : ""}`}
          onClick={() => props.onShowAutomations()}
          aria-current={view === "automations" ? "page" : undefined}
        >
          <ClockIcon />
          Automations
        </button>
      </nav>

      {automations.length > 0 && (
        <>
          <div className="section-label">
            <span>Scheduled</span>
          </div>
          <div className="scheduled" role="list">
            {automations.map((a) => (
              <button
                key={a.id}
                role="listitem"
                className={`scheduled-item ${a.enabled ? "" : "paused"}`}
                onClick={() => props.onShowAutomations(a.id)}
              >
                <span className="session-title">
                  {a.name}
                  {a.running && <span className="running-dot" aria-label="running" />}
                </span>
                <span className="session-meta">{a.enabled ? describeSchedule(a.schedule) : "Paused"}</span>
              </button>
            ))}
          </div>
        </>
      )}

      <div className="section-label">
        <span>{query.trim() ? "Results" : "Recent"}</span>
      </div>

      <div className="sessions" role="list">
        {shown.length === 0 && (
          <p className="empty-note">{query.trim() ? "No chats match." : "No conversations yet."}</p>
        )}
        {shown.map((s) => (
          <div key={s.id} role="listitem" className={`session ${view === "chat" && s.id === currentId ? "current" : ""}`}>
            <button className="session-open" onClick={() => props.onOpen(s.id)} aria-current={s.id === currentId}>
              <span className="session-title">
                {s.automated && <ClockIcon size={12} className="automated-mark" />}
                {s.title}
              </span>
              <span className="session-meta">
                {s.pending > 0 ? <span className="waiting-dot">Needs approval</span> : relativeTime(s.updated_at)}
              </span>
            </button>
            {confirming === s.id ? (
              <span className="session-confirm">
                <button
                  className="text-button danger"
                  onClick={() => {
                    setConfirming(null);
                    props.onDelete(s.id);
                  }}
                >
                  Delete
                </button>
                <button className="text-button" onClick={() => setConfirming(null)}>
                  Keep
                </button>
              </span>
            ) : (
              <button
                className="icon-button session-delete"
                aria-label={`Delete chat: ${s.title}`}
                title="Delete chat"
                onClick={() => setConfirming(s.id)}
              >
                <TrashIcon size={14} />
              </button>
            )}
          </div>
        ))}
      </div>

      <div className="account">
        {editingUser ? (
          <form
            className="account-edit"
            onSubmit={(e) => {
              e.preventDefault();
              commitUser();
            }}
          >
            <label htmlFor="user-id">Switch user</label>
            <input
              id="user-id"
              value={draftUser}
              onChange={(e) => setDraftUser(e.target.value)}
              onBlur={commitUser}
              onKeyDown={(e) => {
                if (e.key === "Escape") {
                  setDraftUser(userId);
                  setEditingUser(false);
                }
              }}
              autoFocus
              spellCheck={false}
              autoComplete="off"
            />
            <span className="hint">Chats and memories are kept per user.</span>
          </form>
        ) : (
          <button className="account-button" onClick={() => setEditingUser(true)} title="Switch user">
            <span className="avatar" aria-hidden="true">
              {userId.slice(0, 1).toUpperCase()}
            </span>
            <span className="account-name">{userId}</span>
            <ChevronUpIcon size={14} />
          </button>
        )}
      </div>
    </aside>
  );
}
