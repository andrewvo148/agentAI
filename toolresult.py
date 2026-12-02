"""
Bound every tool result before it enters the conversation (ported from OpenWorker's coworker/toolresult.py).

A tool result is re-sent to the model on every later call, so one oversized result taxes the rest of
the session. Rule, applied in one place for all tools (Agent._run_tool): if the result, as it would be
sent to the model, is over `max_bytes`, the full text is written to a spill file and the result is
replaced by its head, a marker naming the file and the number of bytes left out, and its tail.
Head AND tail, because a log needs both its first error and its final verdict.

The marker carries no timestamp, so a bounded result is byte-identical on every later request and
never disturbs the provider's prompt cache. A dict result stays a dict: only its largest string
field(s) are bounded.
"""
import json
import re
from pathlib import Path
from typing import Any, Optional

DEFAULT_TOOL_RESULT_MAX_BYTES = 10_000
_MARKER_RESERVE = 400  # bytes set aside for the marker line and JSON escaping
_MIN_KEEP = 1_000  # never shrink a field below this many bytes of head + tail
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def serialize_result(result: Any) -> str:
    """What the agent sends to the model for this result (same rule as agent._result_to_text)."""
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


def _nbytes(text: str) -> int:
    return len(text.encode("utf-8"))


def head_tail(text: str, keep_bytes: int, *, spill_path: Optional[Path], total_bytes: int) -> str:
    """First half of `keep_bytes`, a marker, last half. Cuts are byte-based and decoded with errors
    ignored, so a multi-byte character split at the boundary is dropped, never corrupted."""
    keep = max(int(keep_bytes), _MIN_KEEP)
    raw = text.encode("utf-8")
    half = keep // 2
    head = raw[:half].decode("utf-8", errors="ignore")
    tail = raw[-half:].decode("utf-8", errors="ignore") if half else ""
    omitted = max(0, len(raw) - _nbytes(head) - _nbytes(tail))
    where = (
        f'full text saved to {spill_path} (read it with read_file(path="{spill_path}", start_line=...))'
        if spill_path is not None
        else "full text not saved"
    )
    marker = f"\n[... {omitted} bytes omitted here; this result was {total_bytes} bytes; {where} ...]\n"
    return head + marker + tail


def _fit(cut, keep: int, overshoot) -> str:
    """`cut(keep)`, shrinking `keep` until `overshoot(result)` <= 0. One retry is not enough: a byte
    cut drops a character split at the boundary, and head_tail halves `keep` with floor division.
    Bounded: head_tail never keeps less than _MIN_KEEP."""
    bounded = cut(keep)
    for _ in range(8):
        over = overshoot(bounded)
        if over <= 0:
            break
        keep -= max(over, 2)
        bounded = cut(keep)
    return bounded


def bound_tool_result(
    result: Any, *, max_bytes: Optional[int], spill_dir: Optional[Path], step: int, tool_name: str
) -> Any:
    """`result` unchanged when it fits, else a bounded copy. `max_bytes` None or <= 0 disables
    bounding. Spill files are written only when `spill_dir` is given."""
    if not max_bytes or max_bytes <= 0:
        return result
    text = serialize_result(result)
    if _nbytes(text) <= max_bytes:
        return result

    safe_tool = _SAFE_NAME.sub("_", tool_name or "tool")[:40] or "tool"

    def spill(name: str, payload: str) -> Optional[Path]:
        if spill_dir is None:
            return None
        try:
            spill_dir.mkdir(parents=True, exist_ok=True)
            path = spill_dir / name
            path.write_text(payload, encoding="utf-8", errors="replace")
            return path
        except OSError:
            return None

    if isinstance(result, dict):
        out = dict(result)
        # Bound the largest string field, re-measure, and repeat for the next largest if the
        # whole result is still over budget (a result can carry two big fields).
        for _ in range(4):
            key = max(
                (k for k, v in out.items() if isinstance(v, str)), key=lambda k: _nbytes(out[k]), default=None
            )
            if key is None or _nbytes(out[key]) < _MIN_KEEP:
                break
            others = _nbytes(serialize_result({k: v for k, v in out.items() if k != key}))
            budget = max_bytes - others - _MARKER_RESERVE
            original = out[key]
            path = spill(f"{step:04d}-{safe_tool}-{_SAFE_NAME.sub('_', str(key))[:30]}.txt", original)
            # JSON escaping (newlines, quotes) grows the serialized size; tighten to fit.
            out[key] = _fit(
                lambda keep: head_tail(original, keep, spill_path=path, total_bytes=_nbytes(original)),
                budget,
                lambda b: _nbytes(serialize_result({**out, key: b})) - max_bytes,
            )
            if _nbytes(serialize_result(out)) <= max_bytes:
                break
        return out

    path = spill(f"{step:04d}-{safe_tool}.txt", text)
    # The marker names the spill file, and a long path can outgrow the reserve; tighten to fit.
    return _fit(
        lambda keep: head_tail(text, keep, spill_path=path, total_bytes=_nbytes(text)),
        max_bytes - _MARKER_RESERVE,
        lambda b: _nbytes(b) - max_bytes,
    )
