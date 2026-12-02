import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import type { ArtifactContent } from "./api";
import { CloseIcon, FileIcon } from "./icons";
import { formatSize } from "./RightPanel";

interface Props {
  artifact: ArtifactContent | null;
  error: string | null;
  onClose: () => void;
}

/** A file the agent produced, shown over the chat. Markdown is rendered; other text is shown as is. */
export function ArtifactPreview({ artifact, error, onClose }: Props) {
  const close = useRef<HTMLButtonElement>(null);
  const [showSource, setShowSource] = useState(false);
  const markdown = !!artifact && /\.(md|markdown)$/i.test(artifact.name);

  useEffect(() => {
    close.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="preview" role="dialog" aria-modal="true" aria-label={artifact?.title ?? "Artifact"}>
        <header className="preview-head">
          <FileIcon size={18} className="artifact-icon" />
          <div className="preview-title">
            <h2>{artifact?.title ?? "Opening…"}</h2>
            {artifact && (
              <span className="preview-path">
                {artifact.path} · {formatSize(artifact.size)}
              </span>
            )}
          </div>
          {markdown && (
            <button className="text-button" onClick={() => setShowSource((v) => !v)}>
              {showSource ? "Rendered" : "Source"}
            </button>
          )}
          <button ref={close} className="icon-button" onClick={onClose} aria-label="Close preview" title="Close (Esc)">
            <CloseIcon />
          </button>
        </header>
        <div className="preview-body">
          {error ? (
            <p className="preview-error">{error}</p>
          ) : !artifact ? (
            <p className="panel-note">Loading…</p>
          ) : markdown && !showSource ? (
            <div className="answer">
              <ReactMarkdown>{artifact.content}</ReactMarkdown>
            </div>
          ) : (
            <pre className="preview-source">{artifact.content}</pre>
          )}
        </div>
      </div>
    </div>
  );
}
