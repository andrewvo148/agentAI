// Client for server.py. In the desktop app the Rust side says where the backend runs;
// in a plain browser (npm run dev) it is expected at the default port.
import { invoke } from "@tauri-apps/api/core";

export type MemoryScope = "global" | "workspace";

export interface Memory {
  id: number;
  user_id: string;
  scope: MemoryScope;
  content: string;
  summary: string | null;
  workspace: string | null;
  created_at: string;
  /** Set on a "saved" message when the agent edited an existing memory: its old text. */
  previous?: string | null;
}

export interface MemorySettings {
  saving_enabled: boolean;
  user_rules: string;
}

export type ToolStatus = "running" | "pending" | "success" | "error";

export type ChatItem =
  | { kind: "user" | "assistant"; id: string; text: string }
  | {
      kind: "tool";
      id: string;
      name: string;
      arguments: Record<string, unknown>;
      status: ToolStatus;
      result: string | null;
      /** How the call was cleared, e.g. "approved by the user" or "allowed by the reviewer: …". */
      approval?: string | null;
      /** On a pending call in auto-approve mode: why the reviewer left it to the user. */
      review_note?: string | null;
    };

/** Permission modes: read-only, ask before actions (default), a reviewer approves clear ones, or run everything. */
export type PermissionMode = "discuss" | "interactive" | "auto-approve" | "bypass-approvals";

/** One approval answer; "always" also stops asking for that tool in this chat. */
export type Decision = boolean | "always";

export type ToolItem = Extract<ChatItem, { kind: "tool" }>;

export interface SessionSummary {
  id: string;
  title: string;
  updated_at: string;
  pending: number;
  automated: boolean;
  mode: PermissionMode;
}

export interface SessionDetail extends SessionSummary {
  items: ChatItem[];
}

export interface Artifact {
  index: number;
  name: string;
  title: string;
  path: string;
  size: number;
  modified_at: string;
}

export interface ArtifactContent extends Artifact {
  content: string;
}

export interface Schedule {
  kind: "hourly" | "daily" | "weekdays" | "weekly";
  time: string; // HH:MM; for hourly only the minutes count
  weekday: number; // Monday = 0
}

export type RunStatus = "running" | "done" | "needs_approval" | "stopped" | "failed";

export interface AutomationRun {
  session_id: string;
  started_at: string;
  finished_at: string | null;
  status: RunStatus;
  summary: string | null;
}

export interface Automation {
  id: string;
  name: string;
  prompt: string;
  schedule: Schedule;
  enabled: boolean;
  created_at: string;
  next_run_at: string | null;
  last_run_at: string | null;
  run_count: number;
  runs: AutomationRun[];
  running: boolean;
}

export interface AutomationDraft {
  name: string;
  prompt: string;
  schedule: Schedule;
}

export type EndStatus = "completed" | "needs_approval" | "max_steps" | "truncated" | "interrupted" | "stuck";

export type StreamMessage =
  | { type: "delta"; text: string }
  | { type: "item"; item: ChatItem }
  | { type: "tool_result"; id: string; name: string; status: ToolStatus; result: string; approval: string | null }
  | { type: "recalled" | "saved"; memories: Memory[] }
  | { type: "compacted" | "notice"; text: string }
  | {
      type: "done";
      status: EndStatus;
      answer: string | null;
      detail: string | null;
      pending: boolean;
      stopped: boolean;
    }
  | { type: "error"; message: string };

export interface BackendInfo {
  url: string;
  started_by_app: boolean;
  error: string | null;
}

const DEFAULT_URL = "http://127.0.0.1:8765";

export async function backendInfo(): Promise<BackendInfo> {
  if ("__TAURI_INTERNALS__" in window) {
    return invoke<BackendInfo>("backend_info");
  }
  // In a browser, ?backend=http://127.0.0.1:8766 points the UI at another server.py.
  const override = new URLSearchParams(window.location.search).get("backend");
  return { url: override || DEFAULT_URL, started_by_app: false, error: null };
}

export class Api {
  constructor(private base: string) {}

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(this.base + path, init);
    if (!res.ok) throw new Error(await errorText(res));
    return res.json() as Promise<T>;
  }

  health() {
    return this.request<{ ok: boolean; model: string }>("/api/health");
  }

  sessions(userId: string) {
    return this.request<SessionSummary[]>(`/api/sessions?user_id=${encodeURIComponent(userId)}`);
  }

  session(id: string, userId: string) {
    return this.request<SessionDetail>(`/api/sessions/${id}?user_id=${encodeURIComponent(userId)}`);
  }

  deleteSession(id: string, userId: string) {
    return this.request(`/api/sessions/${id}?user_id=${encodeURIComponent(userId)}`, { method: "DELETE" });
  }

  artifacts(sessionId: string, userId: string) {
    return this.request<Artifact[]>(`/api/sessions/${sessionId}/artifacts?user_id=${encodeURIComponent(userId)}`);
  }

  artifact(sessionId: string, index: number, userId: string) {
    return this.request<ArtifactContent>(
      `/api/sessions/${sessionId}/artifacts/${index}?user_id=${encodeURIComponent(userId)}`,
    );
  }

  automations(userId: string) {
    return this.request<Automation[]>(`/api/automations?user_id=${encodeURIComponent(userId)}`);
  }

  createAutomation(userId: string, draft: AutomationDraft) {
    return this.request<Automation>("/api/automations", json("POST", { user_id: userId, ...draft }));
  }

  updateAutomation(id: string, userId: string, patch: Partial<AutomationDraft> & { enabled?: boolean }) {
    return this.request<Automation>(`/api/automations/${id}`, json("PATCH", { user_id: userId, ...patch }));
  }

  deleteAutomation(id: string, userId: string) {
    return this.request(`/api/automations/${id}?user_id=${encodeURIComponent(userId)}`, { method: "DELETE" });
  }

  runAutomation(id: string, userId: string) {
    return this.request<{ session_id: string }>(`/api/automations/${id}/run?user_id=${encodeURIComponent(userId)}`, {
      method: "POST",
    });
  }

  memories(userId: string) {
    return this.request<Memory[]>(`/api/memories?user_id=${encodeURIComponent(userId)}`);
  }

  forget(memoryId: number, userId: string) {
    return this.request(`/api/memories/${memoryId}?user_id=${encodeURIComponent(userId)}`, { method: "DELETE" });
  }

  memorySettings(userId: string) {
    return this.request<MemorySettings>(`/api/memory/settings?user_id=${encodeURIComponent(userId)}`);
  }

  updateMemorySettings(userId: string, patch: Partial<MemorySettings>) {
    return this.request<MemorySettings>("/api/memory/settings", json("PUT", { user_id: userId, ...patch }));
  }

  send(sessionId: string, userId: string, text: string, mode: PermissionMode, onMessage: (m: StreamMessage) => void) {
    return this.stream(`/api/sessions/${sessionId}/messages`, { user_id: userId, text, mode }, onMessage);
  }

  confirm(
    sessionId: string,
    userId: string,
    decisions: Record<string, Decision>,
    mode: PermissionMode,
    onMessage: (m: StreamMessage) => void,
  ) {
    return this.stream(`/api/sessions/${sessionId}/confirm`, { user_id: userId, decisions, mode }, onMessage);
  }

  /** Stop the running answer; what was done so far is kept. */
  stop(sessionId: string, userId: string) {
    return this.request<{ stopped: boolean }>(`/api/sessions/${sessionId}/stop?user_id=${encodeURIComponent(userId)}`, {
      method: "POST",
    });
  }

  /** Add a message to the running answer; queued: false means nothing is running anymore. */
  steer(sessionId: string, userId: string, text: string) {
    return this.request<{ queued: boolean }>(`/api/sessions/${sessionId}/steer`, json("POST", { user_id: userId, text }));
  }

  /** POST, then read the server-sent events as they arrive (EventSource can't POST). */
  private async stream(path: string, body: unknown, onMessage: (m: StreamMessage) => void) {
    const res = await fetch(this.base + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok || !res.body) throw new Error(await errorText(res));

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const chunk = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        for (const line of chunk.split("\n")) {
          if (line.startsWith("data: ")) onMessage(JSON.parse(line.slice(6)) as StreamMessage);
        }
      }
    }
  }
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

async function errorText(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    // FastAPI validation errors: [{loc, msg}, ...]
    if (Array.isArray(body?.detail) && body.detail[0]?.msg) return String(body.detail[0].msg).replace(/^Value error, /, "");
  } catch {
    // not JSON
  }
  return `The agent answered ${res.status} ${res.statusText}`;
}

export function newSessionId(): string {
  return "chat_" + crypto.randomUUID().replace(/-/g, "").slice(0, 16);
}
