"""
Tool calls written as text (ported from OpenWorker's coworker/providers/openai_provider.py).

Small local models over Ollama often fail to fill the structured `tool_calls` field and write the
call as TEXT instead: a `<tool_call>{...}</tool_call>` block, Qwen's `<function=NAME><parameter=K>V
</parameter></function>`, a bare `{"name", "arguments"}` object amid prose, or `toolname {args}`.
The agent loop needs structured calls, so they are recovered here, using the offered tool schemas
to recognize names and to drop anything that isn't a real tool (no false positives).
What can't be recovered is detected, so the turn fails as retriable instead of presenting a
half-written call as the answer.
"""
import json
import re
from typing import Any, Iterator, List, Optional

_TOOLCALL_OPEN = re.compile(r"<tool_call>\s*", re.IGNORECASE)
# Qwen/Hermes native template, not JSON: <function=NAME><parameter=KEY>VAL</parameter></function>.
_FUNCTION_BLOCK = re.compile(r"<function\s*=\s*(?P<name>[^>\s]+)\s*>(?P<body>.*?)</function\s*>", re.IGNORECASE | re.DOTALL)
_PARAM_BLOCK = re.compile(r"<parameter\s*=\s*(?P<key>[^>\s]+)\s*>(?P<val>.*?)</parameter\s*>", re.IGNORECASE | re.DOTALL)
# A <function=NAME> that never closes: the model ran out of tokens partway through the call.
_FUNCTION_OPEN_TRUNCATED = re.compile(
    r"<function\s*=\s*(?P<name>[^>\s]+)\s*>(?P<body>(?:(?!</function\s*>).)*)$", re.IGNORECASE | re.DOTALL
)
# Text that IS a tool call nobody could parse. Fenced code is stripped first: a model explaining
# tool-call syntax in a ``` block is answering, not calling.
_LEAKED_TOOL_SYNTAX = (
    "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>",
    "<function_calls>", "<invoke ",
)
_FENCED = re.compile(r"```.*?```|~~~.*?~~~|`[^`\n]*`", re.DOTALL)
# A finished answer with one stray tool tag at its very end: the answer is fine, the tag goes.
_DANGLING_TOOL_TAG = re.compile(r"\s*</?tool_call>\s*$", re.IGNORECASE)


def strip_dangling_tool_tag(text: Optional[str]) -> tuple[Optional[str], bool]:
    """(text without a trailing empty tool tag, whether one was removed)."""
    if not text:
        return text, False
    stripped = _DANGLING_TOOL_TAG.sub("", text, count=1)
    if stripped == text or not stripped.strip():
        return text, False
    return stripped.rstrip(), True


def looks_like_unparsed_tool_call(text: Optional[str], tools: Optional[List[dict]] = None) -> bool:
    """True when assistant text still carries tool-call markup that salvage couldn't turn into a call."""
    if not tools or not text:
        return False
    return any(m in _FENCED.sub("", text).lower() for m in _LEAKED_TOOL_SYNTAX)


def _coerce_param(raw: str) -> Any:
    """Free text stays verbatim; a whole no-whitespace JSON token (3, true, {"a":1}) becomes its value."""
    s = raw.strip()
    if s and not any(c.isspace() for c in s):
        v = _loads(s)
        if isinstance(v, (dict, list, int, float, bool)):
            return v
    return s


def _tool_index(tools: Optional[List[dict]]) -> tuple[Optional[set], dict]:
    """(known tool names, {name: its sole parameter}) from OpenAI-format tool schemas."""
    if not tools:
        return None, {}
    names, single = set(), {}
    for t in tools:
        fn = (t or {}).get("function") or {}
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        names.add(name)
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        if len(props) == 1:
            single[name] = next(iter(props))
        else:
            required = params.get("required") or []
            single[name] = required[0] if len(required) == 1 else None
    return names, single


def _loads(s: Optional[str]) -> Any:
    try:
        return json.loads(s)
    except (TypeError, json.JSONDecodeError):
        return None


def _extract_balanced(text: str, start: int) -> Optional[str]:
    """The balanced {...} / [...] starting at text[start] (string-aware), or None if it never closes."""
    open_ch = text[start]
    close_ch = "]" if open_ch == "[" else "}"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start: i + 1]
    return None


def _iter_top_objects(text: str) -> Iterator[str]:
    i = 0
    while i < len(text):
        if text[i] == "{":
            sub = _extract_balanced(text, i)
            if sub:
                yield sub
                i += len(sub)
                continue
        i += 1


def _call_from_dict(d: Any, names: Optional[set]) -> Optional[tuple[str, dict]]:
    if not isinstance(d, dict):
        return None
    name = d.get("name")
    if not isinstance(name, str) or not name or (names is not None and name not in names):
        return None
    args = d.get("arguments", d.get("parameters"))
    if args is None:
        args = {}
    if isinstance(args, str):
        args = _loads(args)
        if not isinstance(args, dict):
            args = {"_raw": d.get("arguments")}
    if not isinstance(args, dict):
        args = {"_raw": args}
    return name, args


def salvage_tool_calls(content: str, tools: Optional[List[dict]] = None) -> List[tuple[str, dict]]:
    """
    (name, arguments) for each tool call embedded in assistant text, trying in order:
    1. <tool_call>...</tool_call> blocks; 1b. Qwen XML calls; 1c. a truncated Qwen XML call (only the
    parameters that closed); 2. {"name", "arguments"} objects amid prose; 3. `toolname {args}`.
    [] when nothing tool-shaped is found (treat it as plain text).
    """
    text = (content or "").strip()
    if not text:
        return []
    names, single = _tool_index(tools)

    calls = []
    for m in _TOOLCALL_OPEN.finditer(text):
        j = m.end()
        if j < len(text) and text[j] in "{[":
            sub = _extract_balanced(text, j)
            parsed = _loads(sub) if sub else None
            for d in parsed if isinstance(parsed, list) else [parsed]:
                if c := _call_from_dict(d, names):
                    calls.append(c)
    if calls:
        return calls

    for fm in _FUNCTION_BLOCK.finditer(text):
        name = fm.group("name").strip()
        if names is not None and name not in names:
            continue
        calls.append((name, {
            pm.group("key").strip(): _coerce_param(pm.group("val")) for pm in _PARAM_BLOCK.finditer(fm.group("body"))
        }))
    if calls:
        return calls

    # A half-written trailing parameter is dropped, never guessed: if that leaves a required argument
    # missing, the call fails validation and the model gets a corrective error.
    if tm := _FUNCTION_OPEN_TRUNCATED.search(text):
        name = tm.group("name").strip()
        if names is None or name in names:
            return [(name, {
                pm.group("key").strip(): _coerce_param(pm.group("val")) for pm in _PARAM_BLOCK.finditer(tm.group("body"))
            })]

    for sub in _iter_top_objects(text):
        d = _loads(sub)
        if isinstance(d, dict) and "name" in d and (c := _call_from_dict(d, names)):
            calls.append(c)
    if calls:
        return calls

    for name in names or ():
        for m in re.finditer(re.escape(name) + r"\s*[:=]?\s*", text):
            j = m.end()
            if j >= len(text) or text[j] not in "{[":
                continue
            sub = _extract_balanced(text, j)
            parsed = _loads(sub) if sub else None
            if parsed is None:
                continue
            if isinstance(parsed, dict):
                args = parsed
            elif param := single.get(name):
                args = {param: parsed}
            else:
                continue
            calls.append((name, args))
            break  # one salvaged call per tool name
    return calls
