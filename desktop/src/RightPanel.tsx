import { useState, type ReactNode } from "react";
import type { Artifact } from "./api";
import { AlertIcon, CheckIcon, ChevronIcon, FileIcon, RefreshIcon, ShieldIcon } from "./icons";
import { relativeTime } from "./time";

export type StepState = "running" | "done" | "waiting" | "error";

export interface Step {
  id: number;
  label: string;
  state: StepState;
  toolId?: string;
}

interface Props {
  steps: Step[];
  artifacts: Artifact[];
  onOpenArtifact: (artifact: Artifact) => void;
  onRefreshArtifacts: () => void;
}

export function RightPanel({ steps, artifacts, onOpenArtifact, onRefreshArtifacts }: Props) {
  return (
    <aside className="panel" aria-label="Progress and artifacts">
      <Section title="Progress">
        {steps.length === 0 ? (
          <p className="panel-note">
            While the agent works, its steps appear here: recalling memories, running tools, waiting for your approval,
            and saving what it learned.
          </p>
        ) : (
          <ol className="steps">
            {steps.map((s) => (
              <li key={s.id} className={`step ${s.state}`}>
                <StepMark state={s.state} />
                <span>{s.label}</span>
              </li>
            ))}
          </ol>
        )}
      </Section>

      <Section
        title="Artifacts"
        meta={artifacts.length ? String(artifacts.length) : undefined}
        action={
          <button className="icon-button" onClick={onRefreshArtifacts} aria-label="Reload artifacts" title="Reload">
            <RefreshIcon size={14} />
          </button>
        }
      >
        {artifacts.length === 0 ? (
          <p className="panel-note">No files yet. Notes the agent saves in this chat appear here.</p>
        ) : (
          <ul className="artifacts">
            {artifacts.map((a) => (
              <li key={a.path}>
                <button className="artifact" onClick={() => onOpenArtifact(a)} title={a.path}>
                  <FileIcon size={18} className="artifact-icon" />
                  <span className="artifact-text">
                    <span className="artifact-title">{a.title}</span>
                    <span className="artifact-meta">
                      {a.name} · {formatSize(a.size)} · {relativeTime(a.modified_at)}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </Section>
    </aside>
  );
}

export function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function Section({
  title,
  meta,
  action,
  children,
}: {
  title: string;
  meta?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(true);
  return (
    <section className={`section ${open ? "open" : ""}`}>
      <div className="section-head">
        <button className="section-toggle" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          <ChevronIcon size={13} className="section-chevron" />
          {title}
        </button>
        {meta && <span className="section-meta">{meta}</span>}
        {action}
      </div>
      {open && <div className="section-body">{children}</div>}
    </section>
  );
}

function StepMark({ state }: { state: StepState }) {
  if (state === "running") return <span className="step-mark spinner" aria-label="In progress" />;
  if (state === "waiting") return <ShieldIcon size={14} className="step-mark" aria-label="Waiting for you" />;
  if (state === "error") return <AlertIcon size={14} className="step-mark" aria-label="Failed" />;
  return <CheckIcon size={14} className="step-mark" aria-label="Done" />;
}
