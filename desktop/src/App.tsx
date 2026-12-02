import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Api,
  backendInfo,
  newSessionId,
  type Artifact,
  type ArtifactContent,
  type Automation,
  type AutomationDraft,
  type ChatItem,
  type Decision,
  type PermissionMode,
  type SessionSummary,
  type StreamMessage,
  type ToolItem,
} from "./api";
import { ArtifactPreview } from "./ArtifactPreview";
import { AutomationsPage } from "./AutomationsPage";
import { Chat } from "./Chat";
import { SparkIcon } from "./icons";
import { RightPanel, type Step } from "./RightPanel";
import { Sidebar } from "./Sidebar";

type Boot =
  | { state: "starting" }
  | { state: "ready"; model: string }
  | { state: "down"; url: string; error: string | null };

const BOOT_TIMEOUT_MS = 90_000; // first start loads Chroma and the embedding client
const WIDE = 1180;

function stored(key: string, fallback: string): string {
  try {
    return localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}

function store(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage unavailable: the setting just isn't remembered
  }
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const plural = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
const finishRunning = (steps: Step[]): Step[] =>
  steps.map((s) => (s.state === "running" ? { ...s, state: "done" } : s));
/** The reply being streamed: shown as it arrives, replaced by the real item when it is complete. */
const STREAMING_ID = "streaming-reply";
const STOPPED_LABEL: Record<string, string> = {
  max_steps: "Ran out of steps without an answer",
  truncated: "Replies kept getting cut off",
  stuck: "Kept repeating the same action",
};
const withoutStreaming = (items: ChatItem[]) => items.filter((i) => i.id !== STREAMING_ID);

export default function App() {
  const [boot, setBoot] = useState<Boot>({ state: "starting" });
  const [bootAttempt, setBootAttempt] = useState(0);
  const [api, setApi] = useState<Api | null>(null);

  const [userId, setUserId] = useState(() => stored("memory-agent.user", "default"));
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [sessionId, setSessionId] = useState(newSessionId);
  const sessionRef = useRef(sessionId);
  sessionRef.current = sessionId;
  const [items, setItems] = useState<ChatItem[]>([]);

  const [busy, setBusy] = useState(false);
  const [activity, setActivity] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [decisions, setDecisions] = useState<Record<string, Decision>>({});
  const [mode, setMode] = useState<PermissionMode>("interactive");
  const [steps, setSteps] = useState<Step[]>([]);
  const stepId = useRef(0);

  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [preview, setPreview] = useState<{ content: ArtifactContent | null; error: string | null } | null>(null);

  const [view, setView] = useState<"chat" | "automations">("chat");
  const [automations, setAutomations] = useState<Automation[]>([]);
  const [selectedAutomation, setSelectedAutomation] = useState<string | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [panelOpen, setPanelOpen] = useState(() => window.innerWidth >= WIDE);

  // Wait for the backend: the desktop app starts it, and loading takes a few seconds.
  useEffect(() => {
    let cancelled = false;
    setBoot({ state: "starting" });
    (async () => {
      const info = await backendInfo();
      const client = new Api(info.url);
      const deadline = Date.now() + BOOT_TIMEOUT_MS;
      while (!cancelled) {
        try {
          const health = await client.health();
          if (cancelled) return;
          setApi(client);
          setBoot({ state: "ready", model: health.model });
          return;
        } catch {
          if (info.error || Date.now() > deadline) {
            if (!cancelled) setBoot({ state: "down", url: info.url, error: info.error });
            return;
          }
          await sleep(700);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [bootAttempt]);

  const refreshSessions = useCallback(async () => {
    if (api) setSessions(await api.sessions(userId));
  }, [api, userId]);

  /** The files a chat produced; a chat that was never saved has none. */
  const refreshArtifacts = useCallback(
    async (id: string) => {
      if (!api) return;
      try {
        const found = await api.artifacts(id, userId);
        if (sessionRef.current === id) setArtifacts(found);
      } catch {
        if (sessionRef.current === id) setArtifacts([]);
      }
    },
    [api, userId],
  );

  const refreshAutomations = useCallback(async () => {
    if (api) setAutomations(await api.automations(userId));
  }, [api, userId]);

  useEffect(() => {
    refreshSessions().catch((e) => setError(message(e)));
    refreshAutomations().catch((e) => setError(message(e)));
  }, [refreshSessions, refreshAutomations]);

  // Automations run on the server's schedule: poll while one is running or the page is open,
  // and pick up the chats their runs create.
  const anyRunning = automations.some((a) => a.running);
  useEffect(() => {
    if (!api || (view !== "automations" && !anyRunning)) return;
    const timer = setInterval(() => {
      refreshAutomations().catch(() => {});
      refreshSessions().catch(() => {});
    }, anyRunning ? 3000 : 15000);
    return () => clearInterval(timer);
  }, [api, view, anyRunning, refreshAutomations, refreshSessions]);

  const resetTurn = () => {
    setArtifacts([]);
    setError(null);
    setDecisions({});
    setSteps([]);
  };

  const newChat = () => {
    setView("chat");
    setSessionId(newSessionId());
    setItems([]);
    setMode("interactive");
    resetTurn();
  };

  const openSession = async (id: string) => {
    if (!api) return;
    setView("chat");
    setSessionId(id);
    resetTurn();
    try {
      const detail = await api.session(id, userId);
      if (sessionRef.current === id) {
        setItems(detail.items);
        setMode(detail.mode);
      }
    } catch (e) {
      setError(message(e));
    }
    refreshArtifacts(id);
  };

  const closePreview = useCallback(() => setPreview(null), []);

  const openArtifact = async (artifact: Artifact) => {
    if (!api) return;
    setPreview({ content: null, error: null });
    try {
      setPreview({ content: await api.artifact(sessionId, artifact.index, userId), error: null });
    } catch (e) {
      setPreview({ content: null, error: message(e) });
    }
  };

  const deleteSession = async (id: string) => {
    if (!api) return;
    try {
      await api.deleteSession(id, userId);
      if (id === sessionId) newChat();
      await refreshSessions();
    } catch (e) {
      setError(message(e));
    }
  };

  const changeUser = (next: string) => {
    const id = next.trim() || "default";
    if (id === userId) return;
    store("memory-agent.user", id);
    setUserId(id);
    newChat();
  };

  /** Start a new running step, finishing whatever was running before it. */
  const beginStep = (label: string, toolId?: string) =>
    setSteps((prev) => [...finishRunning(prev), { id: ++stepId.current, label, state: "running", toolId }]);

  /** Run the agent for the current chat, showing its progress as it streams in. */
  const run = async (start: (api: Api, id: string, onMessage: (m: StreamMessage) => void) => Promise<void>) => {
    if (!api || busy) return;
    const id = sessionId;
    const here = () => sessionRef.current === id;
    setBusy(true);
    setError(null);
    setActivity("Recalling memories…");
    stepId.current = 0;
    setSteps([{ id: ++stepId.current, label: "Recalling memories", state: "running" }]);

    const onMessage = (m: StreamMessage) => {
      if (!here()) return;
      switch (m.type) {
        case "delta":
          setActivity("Writing…");
          setItems((prev) => {
            const last = prev[prev.length - 1];
            return last?.id === STREAMING_ID && last.kind === "assistant"
              ? [...prev.slice(0, -1), { ...last, text: last.text + m.text }]
              : [...prev, { kind: "assistant", id: STREAMING_ID, text: m.text }];
          });
          break;
        case "item":
          setItems((prev) => [...withoutStreaming(prev), m.item]);
          if (m.item.kind === "tool") {
            setActivity(`Running ${m.item.name}…`);
            // Text that came with a tool call wasn't the final answer, so nothing is being saved yet.
            setSteps((prev) =>
              prev.filter((s) => !(s.state === "running" && ["Thinking", "Saving what I learned"].includes(s.label))),
            );
            beginStep(`Running ${m.item.name}`, m.item.id);
          } else {
            setActivity("Saving what I learned…");
            setSteps((prev) =>
              prev.map((s): Step => (s.state === "running" && s.label === "Thinking" ? { ...s, label: "Wrote the answer" } : s)),
            );
            beginStep("Saving what I learned");
          }
          break;
        case "tool_result":
          setItems((prev) =>
            prev.map((i) =>
              i.kind === "tool" && i.id === m.id ? { ...i, status: m.status, result: m.result, approval: m.approval } : i,
            ),
          );
          setActivity("Thinking…");
          setSteps((prev) => {
            const declined = m.status === "error" && m.result.startsWith("The user declined");
            const label = declined ? `Declined ${m.name}` : m.status === "error" ? `${m.name} failed` : `Ran ${m.name}`;
            const state: Step["state"] = m.status === "error" && !declined ? "error" : "done";
            const rest = prev.filter((s) => !(s.state === "running" && s.label === "Thinking"));
            // A call approved in an earlier run has no step in this one yet.
            const updated = rest.some((s) => s.toolId === m.id)
              ? rest.map((s): Step => (s.toolId === m.id ? { ...s, label, state } : s))
              : [...rest, { id: ++stepId.current, label, state, toolId: m.id }];
            return [...updated, { id: ++stepId.current, label: "Thinking", state: "running" }];
          });
          break;
        case "recalled":
          setActivity("Thinking…");
          setSteps((prev) => [
            ...prev.filter((s) => !(s.state === "running" && s.label === "Thinking")).map((s): Step =>
              s.label === "Recalling memories"
                ? {
                    ...s,
                    label: m.memories.length ? `Recalled ${plural(m.memories.length, "memory", "memories")}` : "No memories needed",
                    state: "done",
                  }
                : s,
            ),
            { id: ++stepId.current, label: "Thinking", state: "running" },
          ]);
          break;
        case "saved":
          setSteps((prev) =>
            prev.map((s): Step =>
              s.label === "Saving what I learned"
                ? {
                    ...s,
                    label: m.memories.length ? `Learned ${plural(m.memories.length, "new thing", "new things")}` : "Nothing new to remember",
                    state: "done",
                  }
                : s,
            ),
          );
          break;
        case "done":
          setSteps((prev) => {
            if (m.pending) {
              // The paused tool calls are the ones still "running".
              return prev
                .filter((s) => !(s.state === "running" && !s.toolId))
                .map((s): Step =>
                  s.state === "running" ? { ...s, label: s.label.replace("Running ", "") + " needs your approval", state: "waiting" } : s,
                );
            }
            const next = finishRunning(prev.filter((s) => !(s.label === "Thinking" && s.state === "running")));
            if (m.status === "interrupted") return [...next, { id: ++stepId.current, label: "Stopped by you", state: "done" }];
            return m.stopped ? [...next, { id: ++stepId.current, label: STOPPED_LABEL[m.status], state: "error" }] : next;
          });
          // A stop the user asked for is not an error; running out of steps or room is.
          if (m.stopped && m.status !== "interrupted") setError(m.detail ?? "The agent stopped without an answer.");
          break;
        case "notice":
        case "compacted":
          setSteps((prev) => [...prev, { id: ++stepId.current, label: m.text, state: "done" }]);
          break;
        case "error":
          setError(m.message);
          setSteps((prev) => [...finishRunning(prev), { id: ++stepId.current, label: "Failed", state: "error" }]);
          break;
      }
    };

    try {
      await start(api, id, onMessage);
    } catch (e) {
      if (here()) {
        setError(message(e));
        setSteps((prev) => [...finishRunning(prev), { id: ++stepId.current, label: "Failed", state: "error" }]);
      }
    } finally {
      setBusy(false);
      setActivity(null);
      setDecisions({});
      // Reload the saved session: it is the source of truth (pending calls, final statuses).
      api
        .session(id, userId)
        .then((detail) => here() && setItems(detail.items))
        .catch(() => {});
      refreshSessions().catch(() => {});
      refreshArtifacts(id);
    }
  };

  const send = async (text: string) => {
    setItems((prev) => [...prev, { kind: "user", id: `local-${Date.now()}`, text }]);
    if (busy && api) {
      // Steering: the running answer reads it at its next step instead of waiting for the end.
      try {
        const { queued } = await api.steer(sessionId, userId, text);
        if (!queued) setError("The answer had already finished, so that message wasn't read. Send it again.");
      } catch (e) {
        setError(message(e));
      }
      return;
    }
    // Sent while actions wait for approval: those actions are closed as not run.
    run((api, id, onMessage) => api.send(id, userId, text, mode, onMessage));
  };

  const stop = () => {
    if (api && busy) api.stop(sessionId, userId).catch((e) => setError(message(e)));
  };

  const pending = useMemo(
    () => items.filter((i): i is ToolItem => i.kind === "tool" && i.status === "pending"),
    [items],
  );

  const decide = (toolCallId: string, decision: Decision) => {
    const next = { ...decisions, [toolCallId]: decision };
    setDecisions(next);
    if (pending.every((call) => call.id in next)) {
      run((api, id, onMessage) => api.confirm(id, userId, next, mode, onMessage));
    }
  };

  const showAutomations = (automationId?: string) => {
    setView("automations");
    if (automationId) setSelectedAutomation(automationId);
    refreshAutomations().catch((e) => setError(message(e)));
  };

  // Errors from these surface in the automation's own card or form.
  const createAutomation = async (draft: AutomationDraft) => {
    if (!api) return;
    const created = await api.createAutomation(userId, draft);
    setSelectedAutomation(created.id);
    await refreshAutomations();
  };

  const updateAutomation = async (id: string, patch: Partial<AutomationDraft> & { enabled?: boolean }) => {
    if (!api) return;
    await api.updateAutomation(id, userId, patch);
    await refreshAutomations();
  };

  const deleteAutomation = async (id: string) => {
    if (!api) return;
    await api.deleteAutomation(id, userId);
    await refreshAutomations();
  };

  const runAutomation = async (id: string) => {
    if (!api) return;
    await api.runAutomation(id, userId);
    await refreshAutomations();
  };

  if (boot.state !== "ready") {
    return (
      <main className="boot">
        <SparkIcon className={`spark ${boot.state === "starting" ? "breathing" : ""}`} />
        {boot.state === "starting" ? (
          <>
            <h1>Starting the agent</h1>
            <p>Loading long-term memory and connecting to the local model. This takes a few seconds.</p>
          </>
        ) : (
          <>
            <h1>Can't reach the agent</h1>
            <p>
              Nothing answered at <code>{boot.url}</code>.{" "}
              {boot.error ?? "The backend may have failed to start, or Ollama isn't running."}
            </p>
            <p>Start it yourself from the project folder, then try again:</p>
            <pre>.venv/bin/python server.py</pre>
            <button className="button primary" onClick={() => setBootAttempt((n) => n + 1)}>
              Try again
            </button>
          </>
        )}
      </main>
    );
  }

  const title = sessions.find((s) => s.id === sessionId)?.title ?? "New chat";
  const showPanel = panelOpen && view === "chat";
  const layout = `app ${sidebarOpen ? "" : "no-sidebar"} ${showPanel ? "with-panel" : ""}`;

  return (
    <div className={layout}>
      {sidebarOpen && (
        <Sidebar
          view={view}
          sessions={sessions}
          automations={automations}
          currentId={sessionId}
          userId={userId}
          onNew={newChat}
          onOpen={openSession}
          onDelete={deleteSession}
          onUserChange={changeUser}
          onCollapse={() => setSidebarOpen(false)}
          onShowAutomations={showAutomations}
        />
      )}
      {view === "automations" ? (
        <AutomationsPage
          automations={automations}
          selectedId={selectedAutomation}
          sidebarOpen={sidebarOpen}
          onShowSidebar={() => setSidebarOpen(true)}
          onSelect={setSelectedAutomation}
          onCreate={createAutomation}
          onUpdate={updateAutomation}
          onDelete={deleteAutomation}
          onRunNow={runAutomation}
          onOpenChat={openSession}
        />
      ) : (
        <Chat
          title={title}
          model={boot.model}
          items={items}
          busy={busy}
          activity={activity}
          error={error}
          pending={pending}
          decisions={decisions}
          sidebarOpen={sidebarOpen}
          panelOpen={panelOpen}
          onShowSidebar={() => setSidebarOpen(true)}
          onTogglePanel={() => setPanelOpen((v) => !v)}
          mode={mode}
          onModeChange={setMode}
          onSend={send}
          onStop={stop}
          onDecide={decide}
          onDismissError={() => setError(null)}
        />
      )}
      {showPanel && (
        <RightPanel
          steps={steps}
          artifacts={artifacts}
          onOpenArtifact={openArtifact}
          onRefreshArtifacts={() => refreshArtifacts(sessionId)}
        />
      )}
      {preview && <ArtifactPreview artifact={preview.content} error={preview.error} onClose={closePreview} />}
    </div>
  );
}
