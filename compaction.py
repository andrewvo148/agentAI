"""
Auto-compaction of long session histories (ported from OpenWorker's coworker/compaction.py).

When the outbound history approaches the model's context limit, the older events are replaced, in
the request only, by one block: (a) an LLM-written structured summary and (b) state extracted by code
(tools used, files written, the user's own messages verbatim with the first one pinned whole). The
newest slice is kept verbatim. The session's events are never edited; the compaction point is saved
in session.state, so a restart keeps the same view.

Pure functions over events as dicts (Event.model_dump(mode="json")); agent.Agent owns *when* (its
run loop) and *with what* (its model), both injected here.
"""
import json
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, List, Optional

# Trigger: min(threshold_pct x context_window, cap_tokens). The cap makes 1M-context models
# compact early: quality and latency degrade well before the nominal limit.
DEFAULT_THRESHOLD_PCT = 0.8
DEFAULT_CAP_TOKENS = 250_000
DEFAULT_CONTEXT_WINDOW = 128_000  # models whose window nobody told us
# The newest slice kept verbatim, as a fraction of the trigger: a token budget, not an item
# count, so one huge tool loop doesn't starve the working set.
KEEP_RECENT_FRACTION = 0.25
# The summarizer call (tools off). Scaled down for small windows by summarizer_budget().
SUMMARY_MAX_TOKENS = 16_000
# A summary is the agent's ONLY memory of the span, so "not empty" is too low a bar.
# Below this, or missing the sections, it is refused and retried.
SUMMARY_MIN_CHARS = 400
# Lowercase fragments of the eight section headings. The first is the anchor: a reply that
# slipped into continuing the session never has it.
SUMMARY_SECTION_MARKERS = (
    "primary request",
    "key concepts",
    "artifacts and files",
    "errors and fixes",
    "user messages",
    "pending tasks",
    "current work",
    "next step",
)
# Per-item clip when rendering the span for the summarizer; tool results go first (huge and
# mostly stale: a file read 40 turns ago is better read again).
_SPAN_TOOL_RESULT_CLIP = 400
_SPAN_BUDGET_CHARS = 400_000
# User messages kept verbatim in the block. The FIRST is the session's mandate and never goes
# stale, so it is pinned whole (up to a cap); the rest fill a token budget newest-first.
_USER_PIN_MAX_TOKENS = 4_000
_USER_BUDGET_FRACTION = 0.08  # of the trigger, so a lowered trigger scales too
_USER_BUDGET_MIN = 2_000
_USER_BUDGET_MAX = 20_000
_TRIM_FRACTION = 0.10
# Room for the summarizer's system prompt and closing instruction, in tokens.
_SUMMARIZER_OVERHEAD_TOKENS = 2_000


# --- Token math -----------------------------------------------------------------

def _chars(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return len(str(value))


def estimate_tokens(values: List[Any]) -> int:
    """chars/4 over the serialized values (events, items or API messages): the fallback signal for
    providers that don't report usage, and the floor for ones that under-report it."""
    return sum(_chars(v) for v in values) // 4


def trigger_tokens(context_window: Optional[int], *, threshold_pct: float = DEFAULT_THRESHOLD_PCT,
                   cap_tokens: int = DEFAULT_CAP_TOKENS) -> int:
    window = context_window or DEFAULT_CONTEXT_WINDOW
    return min(int(threshold_pct * window), int(cap_tokens))


def should_compact(signal: int, context_window: Optional[int], *, threshold_pct: float = DEFAULT_THRESHOLD_PCT,
                   cap_tokens: int = DEFAULT_CAP_TOKENS) -> bool:
    return signal >= trigger_tokens(context_window, threshold_pct=threshold_pct, cap_tokens=cap_tokens)


def summarizer_budget(context_window: Optional[int]) -> tuple[int, int]:
    """(max reply tokens, max transcript chars) for the summarizer call. OpenWorker's defaults
    (16k reply, 400k chars) assume a big window; on a 16k local model they would not fit, so
    both shrink until prompt + reply fit the same window."""
    window = context_window or DEFAULT_CONTEXT_WINDOW
    max_tokens = min(SUMMARY_MAX_TOKENS, window // 4)
    span_chars = min(_SPAN_BUDGET_CHARS, max(4_000, (window - max_tokens - _SUMMARIZER_OVERHEAD_TOKENS) * 4))
    return max_tokens, span_chars


def user_message_budget(trigger: int) -> int:
    """Token budget for the preserved user messages: a fraction of the trigger, bounded. A fixed
    budget would be wrong at both ends: 20k tokens against a 13k trigger is more than it freed."""
    return max(_USER_BUDGET_MIN, min(_USER_BUDGET_MAX, int(_USER_BUDGET_FRACTION * trigger)))


# --- State ----------------------------------------------------------------------

@dataclass
class CompactionState:
    """One compaction point. `boundary_index` indexes the session's events: those before it are
    represented by the compacted block, those from it on are sent verbatim."""
    boundary_index: int
    summary_text: str
    working_state: str
    user_messages: List[str] = field(default_factory=list)
    user_messages_dropped: int = 0  # across all compactions, so "N omitted" stays honest
    created_at: float = 0.0
    trimmed: bool = False  # came from the no-summary trim fallback
    transcript_path: str = ""  # verbatim transcript of the compacted events, if written

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["CompactionState"]:
        if not isinstance(raw, dict) or "boundary_index" not in raw:
            return None
        return cls(
            boundary_index=int(raw.get("boundary_index", 0)),
            summary_text=str(raw.get("summary_text", "")),
            working_state=str(raw.get("working_state", "")),
            user_messages=[str(u) for u in raw.get("user_messages") or []],
            user_messages_dropped=int(raw.get("user_messages_dropped", 0)),
            created_at=float(raw.get("created_at", 0.0)),
            trimmed=bool(raw.get("trimmed", False)),
            transcript_path=str(raw.get("transcript_path", "") or ""),
        )


# --- Boundary -------------------------------------------------------------------

def _items(events: List[dict]):
    for event in events:
        yield from event.get("content") or []


def pick_boundary(events: List[dict], *, keep_tokens: int) -> Optional[int]:
    """The event index where the verbatim tail begins: the earliest turn start whose suffix fits
    the keep budget. Prefers user events; falls back to agent steps when the newest turn alone is
    over budget (a long tool loop). Never a tool event: its result would lose its call.
    None when there is nothing meaningful to summarize."""
    users, steps = [], []
    for i, event in enumerate(events):
        author = event.get("author")
        if author == "user":
            users.append(i)
        elif author != "tool":
            steps.append(i)

    # suffix[i] = serialized chars of events[i:], in one backward pass (measuring each candidate
    # separately is O(n^2) on a long session).
    suffix = [0] * (len(events) + 1)
    for i in range(len(events) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + _chars(events[i])

    def fit(candidates: List[int]) -> Optional[int]:
        for i in candidates:  # earliest first: keep as much verbatim as fits
            if suffix[i] // 4 <= keep_tokens:
                return i
        return None

    boundary = fit(users)
    if boundary is None and users:
        # The newest user turn alone is over budget: cut inside it at an agent step,
        # keeping at least the most recent one.
        inside = [i for i in steps if i > users[-1]]
        boundary = fit(inside)
        if boundary is None:
            boundary = inside[-1] if inside else users[-1]
    if boundary is None:
        fitted = fit(steps)
        boundary = fitted if fitted is not None else (steps[-1] if steps else None)
    if boundary is None or boundary <= 0:  # a boundary at the first event summarizes nothing
        return None
    return boundary


# --- Mechanical extraction (no LLM, so nothing made up) --------------------------

_WRITE_HINTS = ("write", "edit", "append", "save", "create", "patch")
_ARTIFACT_HINTS = ("artifact", "publish", "deploy")


def _iter_tool_calls(events: List[dict]):
    """(name, arguments, result item) for every tool call in the events, in order."""
    results = {i.get("tool_call_id"): i for i in _items(events) if i.get("type") == "tool_result"}
    for item in _items(events):
        if item.get("type") == "tool_call":
            yield str(item.get("name") or ""), item.get("arguments") or {}, results.get(item.get("tool_call_id"))


def _shell_status(result: Optional[dict]) -> str:
    """"ok", "exit N", "timed out" or "error" from a run_shell result item."""
    if not result:
        return ""
    if result.get("status") == "error":
        return "error"
    output = (result.get("content") or [None])[0]
    if isinstance(output, dict):
        if output.get("timed_out"):
            return "timed out"
        if "exit_code" in output:
            return "ok" if output["exit_code"] == 0 else f"exit {output['exit_code']}"
    return ""


def extract_working_state(events: List[dict]) -> str:
    """The block appended to the summary by CODE, from the tool calls: files written, recent
    shell commands (+ status), artifacts, tools used."""
    files, commands, artifacts, tools = [], [], [], []
    for name, args, result in _iter_tool_calls(events):
        if name and name not in tools:
            tools.append(name)
        lowered = name.lower()
        path = args.get("path") or args.get("file_path")
        if path and any(h in lowered for h in _WRITE_HINTS):
            files.append(str(path))
        if lowered == "run_shell" and args.get("command"):
            status = _shell_status(result)
            line = " ".join(str(args["command"]).split())[:160]
            commands.append(line + (f"  [{status}]" if status else ""))
        if any(h in lowered for h in _ARTIFACT_HINTS):
            location = args.get("url") or args.get("path") or args.get("title")
            if location:
                artifacts.append(str(location))

    def dedupe_recent_first(values: List[str], limit: int) -> List[str]:
        seen = []
        for value in reversed(values):
            if value not in seen:
                seen.append(value)
            if len(seen) >= limit:
                break
        return seen

    lines = ["## Working state (extracted mechanically from tool records)"]
    if written := dedupe_recent_first(files, 20):
        lines += ["Files written/edited (most recent first):"] + [f"- {p}" for p in written]
    if recent := commands[-10:]:
        lines += ["Recent shell commands:"] + [f"- {c}" for c in recent]
    if made := dedupe_recent_first(artifacts, 10):
        lines += ["Artifacts produced:"] + [f"- {a}" for a in made]
    if tools:
        lines.append("Tools used in the summarized span: " + ", ".join(sorted(tools)))
    return "\n".join(lines) if len(lines) > 1 else ""


def _result_text(item: dict) -> str:
    return "\n".join(
        c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, default=str) for c in item.get("content") or []
    )


def extract_user_messages(events: List[dict]) -> List[str]:
    """Every user message in the events, in order, VERBATIM (whitespace normalized). Kept by code:
    the user's words are the ground truth of intent and must not depend on the summarizer.
    Nothing is clipped here; fitting them to a budget is fit_user_messages' job."""
    out = []
    for item in _items(events):
        if item.get("type") == "message" and item.get("role") == "user":
            text = " ".join(str(item.get("content") or "").split())
            if text:
                out.append(text)
    return out


def _clip_to_tokens(text: str, tokens: int) -> str:
    limit = max(1, tokens) * 4  # the chars/4 estimate used everywhere in this module
    return text if len(text) <= limit else text[: limit - 1] + "…"


def fit_user_messages(messages: List[str], *, prior_dropped: int, budget_tokens: int,
                      pin_tokens: int = _USER_PIN_MAX_TOKENS) -> tuple[List[str], int]:
    """The FIRST message pinned whole, then the newest filling `budget_tokens` backwards.
    Returns (kept, running total ever dropped). Unlike a chat, an agent session's opening message
    stays load-bearing to the last turn; newest-first alone would eventually push it out."""
    if not messages:
        return [], prior_dropped
    kept_first = _clip_to_tokens(messages[0], pin_tokens)
    rest = messages[1:]
    if not rest:
        return [kept_first], prior_dropped
    tail, spent = [], 0
    for text in reversed(rest):
        cost = max(1, len(text) // 4)
        if tail and spent + cost > budget_tokens:
            break
        # The newest is kept even if it alone exceeds the budget (clipped, never dropped):
        # it is the most recent thing the user actually said.
        tail.append(_clip_to_tokens(text, budget_tokens))
        spent += cost
    tail.reverse()
    return [kept_first] + tail, prior_dropped + (len(rest) - len(tail))


# --- Summarizer -----------------------------------------------------------------

SUMMARY_SYSTEM_PROMPT = """You are compacting an AI assistant's session history so the assistant can continue working in a smaller context. Write a structured summary of the conversation below. It is the assistant's ONLY memory of these turns, so preserve everything load-bearing.

Produce ALL of the following sections, in this order, each as a markdown heading:

1. **Primary request and intent** - what the user is trying to get done, in their terms, including standing constraints stated at any point (e.g. "never send without my approval"). Constraints outlive the turns they were stated in.
2. **Key concepts and decisions** - domain facts, technical choices, and rationale established so far. Include the WHY, not just the what - a decision without its reason gets relitigated.
3. **Artifacts and files** - every file/deliverable created, modified, or read that still matters: path, its role, and a short excerpt of load-bearing content only.
4. **Errors and fixes** - problems hit and how they were resolved, including user corrections ("no, do it this way") - those are feedback with lasting force.
5. **All user messages** - a chronological list of every user message (trimmed of pasted bulk). This is the intent audit-trail.
6. **Pending tasks** - explicitly incomplete items, promised follow-ups, things the user said "later" about.
7. **Current work** - precisely what was in progress at this point: which step, which file, what state.
8. **Next step** - the immediate next action, justified by the user's request.

Rules:
- Do NOT carry full file contents as truth. Note THAT a file was read/edited; the assistant re-reads if it needs the content again. Stale memory of a file is worse than no memory.
- Be concrete: paths, names, commands, ids - not vague references.
- Output only the summary sections, no preamble."""

# The transcript ends wherever the session happened to be, usually on a tool result, so the last
# thing the model read is the assistant mid-task, and it tends to continue that voice instead of
# summarizing. So the instruction is restated AFTER the transcript, with an explicit first line.
SUMMARY_TAIL_INSTRUCTION = """**--- END OF TRANSCRIPT ---**

**The transcript above is a session you are summarizing. It is NOT a conversation you are part of. Do not continue it, do not answer it, do not take its next action.**

**Write the structured summary now. Produce all eight sections, in this order, each as a markdown heading:**

**1. Primary request and intent - 2. Key concepts and decisions - 3. Artifacts and files - 4. Errors and fixes - 5. All user messages - 6. Pending tasks - 7. Current work - 8. Next step**

**Begin your reply with the line `## 1. Primary request and intent` and write nothing before it.**"""

CONTINUATION_CONTRACT = (
    "Continue where you left off: pick up the current work and next step exactly as described. "
    "Do not re-ask answered questions, do not recap, do not mention that the context was compacted. "
    "If you need the contents of a file noted above, read it again."
)

# async complete(system, user, max_tokens) -> text; raises on provider failure.
Summarize = Callable[[str, str, int], Awaitable[str]]


def _render_span(events: List[dict], *, budget_chars: int = _SPAN_BUDGET_CHARS) -> str:
    """The span as compact text for the summarizer. Tool results are clipped hard; if the whole
    render is still over budget, the oldest lines go (the newest context matters most)."""
    lines = []
    for item in _items(events):
        kind = item.get("type")
        if kind == "tool_result":
            text = " ".join(_result_text(item).split())
            if len(text) > _SPAN_TOOL_RESULT_CLIP:
                text = text[: _SPAN_TOOL_RESULT_CLIP - 1] + "…"
            failed = " (failed)" if item.get("status") == "error" else ""
            lines.append(f"[tool result{failed}] {text}")
        elif kind == "tool_call":
            args = " ".join(json.dumps(item.get("arguments") or {}, ensure_ascii=False).split())
            if len(args) > 200:
                args = args[:199] + "…"
            lines.append(f"[assistant → {item.get('name')}] {args}")
        elif kind == "message" and item.get("role") in ("user", "assistant"):
            lines.append(f"[{item['role']}] {item.get('content') or ''}")
    rendered = "\n".join(lines)
    if len(rendered) > budget_chars:
        rendered = "(…oldest turns elided…)\n" + rendered[-budget_chars:]
    return rendered


def summarizer_prompt(events: List[dict], *, prior_summary: str = "", budget_chars: int = _SPAN_BUDGET_CHARS) -> str:
    """The user message for the summarizer. On repeated compaction the previous summary heads the
    new span and is folded in."""
    body = _render_span(events, budget_chars=budget_chars)
    if prior_summary:
        body = (
            "[previous compaction summary - fold its still-relevant content into the new summary]\n"
            + prior_summary + "\n\n[conversation since]\n" + body
        )
    return "**--- BEGIN TRANSCRIPT TO SUMMARIZE ---**\n\n" + body + "\n\n" + SUMMARY_TAIL_INSTRUCTION


def summary_quality_problem(text: Optional[str]) -> Optional[str]:
    """Why this summary can't stand in for the span, or None if it can. Coarse on purpose (a thin
    summary still beats the no-summary trim), aimed at the two failures seen in practice: nothing
    at all, and one next-action sentence in the assistant's voice (which never has the headings)."""
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if len(stripped) < SUMMARY_MIN_CHARS:
        return f"too short ({len(stripped)} chars, minimum {SUMMARY_MIN_CHARS})"
    low = stripped.lower()
    if SUMMARY_SECTION_MARKERS[0] not in low:
        return f"does not open the sections (no '{SUMMARY_SECTION_MARKERS[0]}' heading)"
    found = sum(1 for marker in SUMMARY_SECTION_MARKERS if marker in low)
    if found * 2 < len(SUMMARY_SECTION_MARKERS):
        return f"only {found} of {len(SUMMARY_SECTION_MARKERS)} sections present"
    return None


async def summarize_span(complete: Summarize, events: List[dict], *, prior_summary: str = "",
                         max_tokens: int = SUMMARY_MAX_TOKENS, budget_chars: int = _SPAN_BUDGET_CHARS) -> str:
    """One summarizer round trip. Raises on provider failure or an UNUSABLE summary; the caller
    owns the retry/trim policy."""
    prompt = summarizer_prompt(events, prior_summary=prior_summary, budget_chars=budget_chars)
    text = (await complete(SUMMARY_SYSTEM_PROMPT, prompt, max_tokens) or "").strip()
    problem = summary_quality_problem(text)
    if problem:
        raise RuntimeError(f"summarizer returned an unusable summary: {problem}")
    return text


# --- Building and applying a compaction ------------------------------------------

async def build_state(events: List[dict], *, complete: Summarize, keep_tokens: int,
                      prior: Optional[CompactionState] = None, summary_max_tokens: int = SUMMARY_MAX_TOKENS,
                      span_budget_chars: int = _SPAN_BUDGET_CHARS,
                      user_budget_tokens: int = _USER_BUDGET_MAX) -> Optional[CompactionState]:
    """Summarize everything older than the picked boundary into a new CompactionState. None when
    there is nothing (new) to compact; raises when the summarizer fails."""
    boundary = pick_boundary(events, keep_tokens=keep_tokens)
    if boundary is None or (prior is not None and boundary <= prior.boundary_index):
        return None
    span_start = prior.boundary_index if prior is not None else 0
    span = events[span_start:boundary]
    summary = await summarize_span(
        complete, span, prior_summary=prior.summary_text if prior is not None else "",
        max_tokens=summary_max_tokens, budget_chars=span_budget_chars,
    )
    users, dropped = fit_user_messages(
        (list(prior.user_messages) if prior is not None else []) + extract_user_messages(span),
        prior_dropped=prior.user_messages_dropped if prior is not None else 0,
        budget_tokens=user_budget_tokens,
    )
    return CompactionState(
        boundary_index=boundary,
        summary_text=summary,
        working_state=extract_working_state(span),
        user_messages=users,
        user_messages_dropped=dropped,
        created_at=time.time(),
    )


def trim_state(events: List[dict], *, prior: Optional[CompactionState] = None, fraction: float = _TRIM_FRACTION,
               user_budget_tokens: int = _USER_BUDGET_MAX) -> Optional[CompactionState]:
    """The no-LLM fallback: move the boundary past ~`fraction` of the remaining events. No summary,
    but the working state and the user messages are free, so the model still gets them."""
    start = prior.boundary_index if prior is not None else 0
    remaining = len(events) - start
    if remaining <= 2:
        return None
    target = start + max(1, int(remaining * fraction))
    # Land on a legal head at or after the target (never a tool event).
    boundary = next((i for i in range(target, len(events)) if events[i].get("author") != "tool"), None)
    if boundary is None or boundary <= start or boundary >= len(events):
        return None
    span = events[start:boundary]
    summary = (
        (prior.summary_text + "\n\n" if prior is not None and prior.summary_text else "")
        + "(Older turns were trimmed to fit the context window; no summary is available for them. "
        "Read files and call tools again if earlier results are needed.)"
    )
    users, dropped = fit_user_messages(
        (list(prior.user_messages) if prior is not None else []) + extract_user_messages(span),
        prior_dropped=prior.user_messages_dropped if prior is not None else 0,
        budget_tokens=user_budget_tokens,
    )
    return CompactionState(
        boundary_index=boundary,
        summary_text=summary,
        working_state=extract_working_state(span),
        user_messages=users,
        user_messages_dropped=dropped,
        created_at=time.time(),
        trimmed=True,
    )


def compacted_block(state: CompactionState) -> str:
    """The single message standing in for every event before the boundary."""
    parts = [
        "<compacted-history>",
        "Earlier turns of this session were compacted. The summary below is your memory of them.",
        "",
        state.summary_text,
    ]
    if state.working_state:
        parts += ["", state.working_state]
    if state.user_messages:
        parts += ["", "## User messages in the compacted span (verbatim, chronological)", f"- {state.user_messages[0]}"]
        # The first is pinned, so an omission is a gap in the MIDDLE; say so there.
        if state.user_messages_dropped:
            parts.append(
                f"- ({state.user_messages_dropped} older user messages omitted here - "
                "their intent is covered by the summary above)"
            )
        parts += [f"- {u}" for u in state.user_messages[1:]]
    if state.transcript_path:
        parts += [
            "",
            "The verbatim transcript of the compacted turns (every message, tool call and tool result) is "
            f"saved at {state.transcript_path}. If a detail you need is missing from the summary, read that "
            "file with read_file instead of guessing.",
        ]
    parts += ["", CONTINUATION_CONTRACT, "</compacted-history>"]
    return "\n".join(parts)


def render_transcript(events: List[dict], upto: int) -> str:
    """The events before `upto` as readable Markdown: every message, tool call and full tool result."""
    lines = [
        "# Compacted transcript",
        "",
        f"Events 0 to {max(0, upto - 1)} of this session, verbatim, written when they were summarized "
        "into the compacted history block.",
        "",
    ]
    for i, event in enumerate(events[:upto]):
        lines += [f"## [{i}] {event.get('author')}", ""]
        for item in event.get("content") or []:
            kind = item.get("type")
            if kind == "message":
                lines += [str(item.get("content") or ""), ""]
            elif kind == "tool_call":
                args = json.dumps(item.get("arguments") or {}, ensure_ascii=False, indent=2)
                lines += [f"tool call: {item.get('name')}", "```", args, "```", ""]
            elif kind == "tool_result":
                lines += [f"tool result ({item.get('name')}, {item.get('status')}):", "```", _result_text(item), "```", ""]
    return "\n".join(lines)


def apply_to_outbound(events: List[Any], state: Optional[CompactionState]) -> tuple[Optional[str], List[Any]]:
    """(compacted block or None, the events sent verbatim). No-op when state is absent or stale."""
    if state is None or state.boundary_index <= 0 or state.boundary_index >= len(events):
        return None, events
    return compacted_block(state), events[state.boundary_index:]


# --- Overflow detection ----------------------------------------------------------

_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "longer than the context length",  # Ollama, when context shift is disabled
    "input is too long",
    "too many tokens",
    "input length and `max_tokens` exceed",
    "exceeds the maximum number of tokens",
)


def is_context_overflow(error: str) -> bool:
    """A context-overflow error from the main model (the estimate was off): routed into the
    compaction policy instead of failing the run."""
    text = str(error).lower()
    return any(marker in text for marker in _OVERFLOW_MARKERS)


# The limit a provider states in its overflow error, when it states one.
_LIMIT_PATTERNS = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"maximum context length is (\d[\d,]*) tokens",  # OpenAI and compatible
        r"\d[\d,]* tokens > (\d[\d,]*) maximum",  # Anthropic
        r"context length of (?:only )?(\d[\d,]*)",  # vLLM / llama.cpp
        r"maximum (?:context|input)(?: length| size| tokens)? (?:of|is) (\d[\d,]*)",
        r"exceeds the (?:model's )?maximum (?:context length|input length|number of tokens)(?: of)? (\d[\d,]*)",
        r"limit(?: of|:)? (\d[\d,]*) tokens",
    )
)


def overflow_limit(error: str) -> Optional[int]:
    """The context window the provider named in its overflow error, or None. The provider's own
    refusal is the one source that is never wrong about its own limit."""
    for pattern in _LIMIT_PATTERNS:
        if m := pattern.search(str(error)):
            try:
                value = int(m.group(1).replace(",", ""))
            except ValueError:
                continue
            if value >= 1000:
                return value
    return None
