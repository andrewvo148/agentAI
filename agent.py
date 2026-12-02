"""
A small tool-calling agent built from parts:

  SessionManager -> ExecutionContext -> LlmRequest -> RequestProcessors -> LlmClient -> LlmResponse
                         ^                                                                  |
                         +------ Tool (Python function or MCP server) <---------------------+

Memory at three time scales (the design of OpenWorker, github.com/andrewyng/openworker):
  within a run      every tool result is bounded when it arrives (toolresult.py), and when the request
                    nears the context window (context_window=...) older events are compacted into a
                    structured summary (compaction.py).
  across runs       Session + SessionManager (session_id=...) keep the conversation between run() calls,
                    which also lets a run pause for tool approval and resume later.
  across sessions   memory.Memory (memory=...): the agent saves durable facts with its `remember` tool;
                    what it knows is fixed into the instructions when a session starts.
The ExecutionContext is the record of what happened and is never edited; compaction and processors only
change the LlmRequest built from it for one call.

Run:  python agent.py "What is (6.7 + 3.3) * 2?"
"""
import asyncio
import inspect
import json
import os
import re
import sys
import uuid
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Union, get_type_hints

import litellm
from dotenv import load_dotenv
from litellm import acompletion, stream_chunk_builder, token_counter
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, create_model

import compaction
from permissions import Mode, PermissionEngine, RiskClass, always_allow_key
from reviewer import AGENT_DENY_MESSAGE, Reviewer, user_turns
from salvage import looks_like_unparsed_tool_call, salvage_tool_calls, strip_dangling_tool_tag
from toolresult import DEFAULT_TOOL_RESULT_MAX_BYTES, bound_tool_result

load_dotenv()
litellm.suppress_debug_info = True  # stream_chunk_builder prints a "Provider List" banner for every reply otherwise
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
OUTPUT_DIR = Path(__file__).parent / "output"


# --- Conversation items -------------------------------------------------------

class Message(BaseModel):
    """A text message in the conversation."""
    type: Literal["message"] = "message"
    role: Literal["system", "user", "assistant"]
    content: str


class ToolCall(BaseModel):
    """LLM's request to execute a tool."""
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    arguments: dict
    # Set only when the model's arguments were not valid JSON; the agent answers with an error.
    raw_arguments: Optional[str] = None


class ToolResult(BaseModel):
    """Result from tool execution."""
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    status: Literal["success", "error"]
    content: list
    # How the call was cleared ("auto: read-only tool", "approved by the user", "blocked: ...", ...):
    # the audit trail of who let each action happen.
    approval: Optional[str] = None


ContentItem = Annotated[Union[Message, ToolCall, ToolResult], Field(discriminator="type")]


class Event(BaseModel):
    """One entry in the run history: who produced it and what they produced."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    author: str  # "user", the agent's name, "tool", or "harness" (the agent loop's own nudges, not shown in a UI)
    content: List[ContentItem] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)
    # "stub": a reply cut off at the output-token limit with no action; the model sees a short
    # stub instead of the fragment, so it doesn't continue a half-written thought.
    replay: Optional[Literal["stub"]] = None


@dataclass
class ExecutionContext:
    """Central storage for all execution state."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    events: List[Event] = field(default_factory=list)
    current_step: int = 0
    state: Dict[str, Any] = field(default_factory=dict)
    final_result: Optional[str | BaseModel] = None
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    # Tool calls waiting for the user's approval; run() resumes them when given `confirmations`.
    pending_tool_calls: List[ToolCall] = field(default_factory=list)
    # Progress callback for a UI: on_update(kind, data) with kind "event", "delta" (streamed reply text),
    # "memory_recalled", "memory_saved", "compacted" or "continuation".
    on_update: Optional[Callable[[str, Any], None]] = field(default=None, repr=False)
    # Memories the agent saved or changed during this run (dicts), reported as "memory_saved" at the end.
    memory_writes: List[dict] = field(default_factory=list)

    def add_event(self, event: Event):
        """Append an event to the execution history."""
        self.events.append(event)
        self.emit("event", event)

    def emit(self, kind: str, data: Any):
        """Tell the on_update listener, if any. A failing listener never breaks the run."""
        if self.on_update is not None:
            try:
                self.on_update(kind, data)
            except Exception as e:
                print(f"  [agent] on_update failed: {type(e).__name__}: {e}")

    def increment_step(self):
        """Move to the next execution step."""
        self.current_step += 1


# --- Tools --------------------------------------------------------------------

def format_tool_definition(name: str, description: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Tool definition in the OpenAI function-calling format (LiteLLM converts it per provider)."""
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def _args_model(func: Callable) -> type[BaseModel]:
    """Pydantic model of func's parameters; `context` is injected by the agent, so it is left out."""
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}
    fields = {}
    for name, param in inspect.signature(func).parameters.items():
        if name == "context" or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        default = ... if param.default is param.empty else param.default
        fields[name] = (hints.get(name, Any), default)
    return create_model(f"{func.__name__}_args", **fields)


def function_to_input_schema(func: Callable) -> Dict[str, Any]:
    """JSON schema of func's parameters, built from its type hints."""
    schema = _args_model(func).model_json_schema()
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return schema


class BaseTool(ABC):
    """Abstract base class for all tools."""

    def __init__(
        self,
        name: str | None = None,
        description: str | None = None,
        tool_definition: Dict[str, Any] | None = None,
        requires_confirmation: bool = False,
        risk: RiskClass | None = None,
        parallel_safe: bool = False,
    ):
        """
        risk:           the tool's side effects, which drive permissions (permissions.PermissionEngine):
                        anything but READ asks the user first in the default mode. Default READ.
        requires_confirmation: shorthand for risk=EXTERNAL (always ask in the default mode).
        parallel_safe:  several calls in one step may run at the same time (only for READ tools).
        """
        self.name = name or self.__class__.__name__
        self.description = description if description is not None else inspect.cleandoc(self.__doc__ or "")
        self._tool_definition = tool_definition
        self.risk = risk or (RiskClass.EXTERNAL if requires_confirmation else RiskClass.READ)
        self.requires_confirmation = requires_confirmation
        self.parallel_safe = parallel_safe and self.risk is RiskClass.READ

    @property
    def tool_definition(self) -> Dict[str, Any] | None:
        return self._tool_definition

    @abstractmethod
    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        pass

    async def __call__(self, context: ExecutionContext, **kwargs) -> Any:
        return await self.execute(context, **kwargs)


class FunctionTool(BaseTool):
    """Wraps a Python function (sync or async) as a BaseTool."""

    def __init__(
        self,
        func: Callable,
        name: str | None = None,
        description: str | None = None,
        tool_definition: Dict[str, Any] | None = None,
        requires_confirmation: bool = False,
        risk: RiskClass | None = None,
        parallel_safe: bool = False,
    ):
        self.func = func
        params = inspect.signature(func).parameters
        self.needs_context = "context" in params
        # Validating against the signature coerces "6.7" -> 6.7 and drops arguments the model invented.
        # A **kwargs function accepts anything, so its arguments are passed through unchecked.
        takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        self._args_model = None if takes_kwargs else _args_model(func)

        name = name or func.__name__
        description = description or inspect.cleandoc(func.__doc__ or "")
        tool_definition = tool_definition or format_tool_definition(
            name, description, function_to_input_schema(func)
        )
        super().__init__(
            name=name,
            description=description,
            tool_definition=tool_definition,
            requires_confirmation=requires_confirmation,
            risk=risk,
            parallel_safe=parallel_safe,
        )

    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        """Execute the wrapped function; sync functions run in a thread so they don't block the loop."""
        if self._args_model is not None:
            args = self._args_model.model_validate(kwargs)
            kwargs = {name: getattr(args, name) for name in type(args).model_fields}
        if self.needs_context:
            kwargs["context"] = context
        if inspect.iscoroutinefunction(self.func):
            return await self.func(**kwargs)
        return await asyncio.to_thread(self.func, **kwargs)


class McpTool(BaseTool):
    """
    A tool served by an MCP server, called over a session that stays open between calls.
    Written for mcp 2.x (input_schema, is_error, float timeout); mcp 1.x used inputSchema, isError, timedelta.
    """

    def __init__(self, mcp_tool, session: ClientSession, timeout_seconds: float = 60):
        description = mcp_tool.description or ""
        super().__init__(
            name=mcp_tool.name,
            description=description,
            tool_definition=format_tool_definition(mcp_tool.name, description, mcp_tool.input_schema),
            # A third-party server's tool: we can't tell its reads from a write wearing a read's name.
            risk=RiskClass.EXTERNAL,
        )
        self.session = session
        self.timeout_seconds = timeout_seconds

    async def execute(self, context: ExecutionContext, **kwargs) -> str:
        result = await self.session.call_tool(self.name, kwargs, read_timeout_seconds=self.timeout_seconds)
        text = "\n".join(c.text for c in getattr(result, "content", []) if c.type == "text")
        if getattr(result, "is_error", False):  # MCP reports tool failures in the result, not as an exception
            raise RuntimeError(text or "MCP tool failed")
        return text


async def load_mcp_tools(connection: dict, stack: AsyncExitStack) -> list[BaseTool]:
    """
    Start an MCP server and return its tools. The server stays up until `stack` closes,
    so stateful servers (e.g. a Playwright browser) keep their state between calls.

    connection: StdioServerParameters fields, e.g. {"command": "npx", "args": ["-y", "@playwright/mcp", "--headless"]}.
    Without "env", the server only gets a minimal environment (HOME, PATH, ...), not your API keys.
    """
    read, write = await stack.enter_async_context(stdio_client(StdioServerParameters(**connection)))
    session = await stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
    mcp_tools = await session.list_tools()
    return [McpTool(t, session) for t in mcp_tools.tools]


# --- LLM ----------------------------------------------------------------------

class LlmRequest(BaseModel):
    """Request object for LLM calls."""
    model_config = ConfigDict(arbitrary_types_allowed=True)  # BaseTool is not a pydantic model

    instructions: List[str] = Field(default_factory=list)
    contents: List[ContentItem] = Field(default_factory=list)
    tools: List[BaseTool] = Field(default_factory=list)
    tool_choice: Optional[str | dict] = None
    max_tokens: Optional[int] = None  # cap on the reply (the summarizer's budget)


class LlmResponse(BaseModel):
    """Response object from LLM calls."""
    content: List[ContentItem] = Field(default_factory=list)
    finish_reason: Optional[str] = None  # "stop", "tool_calls", or "length" (output was cut off)
    error_message: Optional[str] = None
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)


def _result_to_text(content: list) -> str:
    """Tool output as text for the model; non-strings are sent as JSON."""
    return "\n".join(
        c if isinstance(c, str) else json.dumps(c, ensure_ascii=False, default=str) for c in content
    )


class LlmClient:
    """Client for LLM API calls using LiteLLM."""

    def __init__(self, model: str, **config):
        self.model = model
        self.config = config

    async def generate(self, request: LlmRequest, on_delta: Callable[[str], None] | None = None) -> LlmResponse:
        """
        Generate a response from the LLM. API failures come back as error_message; bugs here still raise.
        With on_delta, the reply is streamed: on_delta(text) gets each piece of text as it arrives, and
        the same LlmResponse is built from the chunks at the end.
        """
        call_args = {
            "model": self.model,
            "messages": self._build_messages(request),
            "tools": [t.tool_definition for t in request.tools] or None,
        }
        if request.tool_choice:
            call_args["tool_choice"] = request.tool_choice
        if request.max_tokens:
            call_args["max_tokens"] = request.max_tokens

        try:
            if on_delta is None:
                response = await acompletion(**{**self.config, **call_args})
            else:
                chunks = []
                async for chunk in await acompletion(**{**self.config, **call_args}, stream=True):
                    chunks.append(chunk)
                    text = chunk.choices[0].delta.content if chunk.choices else None
                    if text:
                        on_delta(text)
                response = stream_chunk_builder(chunks, messages=call_args["messages"])
        except Exception as e:
            return LlmResponse(error_message=f"{type(e).__name__}: {e}")
        return self._parse_response(response)

    def count_tokens(self, request: LlmRequest) -> int:
        """Prompt size of `request` in tokens. Falls back to tiktoken for models LiteLLM has no tokenizer for."""
        return token_counter(
            model=self.model,
            messages=self._build_messages(request),
            tools=[t.tool_definition for t in request.tools] or None,
        )

    def _build_messages(self, request: LlmRequest) -> List[dict]:
        """Convert LlmRequest to API message format."""
        messages = []

        # One system message: some chat templates only use the first.
        if request.instructions:
            messages.append({"role": "system", "content": "\n\n".join(request.instructions)})

        for item in request.contents:
            if isinstance(item, Message):
                messages.append({"role": item.role, "content": item.content})

            elif isinstance(item, ToolCall):
                tool_call_dict = {
                    "id": item.tool_call_id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": item.raw_arguments or json.dumps(item.arguments, ensure_ascii=False),
                    },
                }
                # Calls from one response share one assistant message (after its text, if any).
                if messages and messages[-1]["role"] == "assistant":
                    messages[-1].setdefault("tool_calls", []).append(tool_call_dict)
                else:
                    messages.append({"role": "assistant", "content": None, "tool_calls": [tool_call_dict]})

            elif isinstance(item, ToolResult):
                text = _result_to_text(item.content)
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": f"Error: {text}" if item.status == "error" else text,
                })

            else:
                raise TypeError(f"Unknown content item: {type(item).__name__}")

        return messages

    def _parse_response(self, response) -> LlmResponse:
        """Convert the API response to LlmResponse."""
        choice = response.choices[0]
        message = choice.message
        content: List[ContentItem] = []

        # Content is None when the model only calls tools.
        if message.content:
            content.append(Message(role="assistant", content=message.content))

        for tc in message.tool_calls or []:
            raw = tc.function.arguments
            arguments, raw_arguments = {}, None
            if isinstance(raw, dict):
                arguments = raw
            else:
                try:
                    arguments = json.loads(raw or "{}")
                except json.JSONDecodeError:
                    raw_arguments = raw
                if not isinstance(arguments, dict):
                    arguments, raw_arguments = {}, raw
            content.append(ToolCall(
                tool_call_id=tc.id or f"call_{uuid.uuid4().hex[:12]}",
                name=tc.function.name,
                arguments=arguments,
                raw_arguments=raw_arguments,
            ))

        usage = getattr(response, "usage", None)
        return LlmResponse(
            content=content,
            finish_reason=choice.finish_reason,
            usage_metadata={
                "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                "completion_tokens": getattr(usage, "completion_tokens", 0),
            },
        )


def default_llm() -> LlmClient:
    """gpt-5-nano when OPENAI_API_KEY is set, otherwise the local Ollama model (same rule as llm_models.get_llm)."""
    if os.getenv("OPENAI_API_KEY"):
        return LlmClient("gpt-5-nano", num_retries=2)
    return LlmClient(
        f"ollama_chat/{CHAT_MODEL}",  # ollama_chat/ uses /api/chat, which supports tool calling
        api_base=BASE_URL.removesuffix("/v1"),
        num_ctx=8192,  # Ollama's default context silently truncates long histories
        temperature=0,
        num_retries=2,
    )


# --- Request processors -------------------------------------------------------

class RequestProcessor(ABC):
    """Changes what the LLM sees on each call: trimming history, adding retrieved memories, ...

    The request is built fresh for every call, so a processor may edit it freely. It must not
    edit the context's events: they are the record of what happened.
    """

    @abstractmethod
    async def process_llm_request(self, request: LlmRequest, context: ExecutionContext) -> None:
        pass


async def complete_text(llm: LlmClient, instructions: str, text: str, max_tokens: int | None = None) -> str:
    """One plain LLM call (no tools): instructions plus one user message, text back."""
    response = await llm.generate(LlmRequest(
        instructions=[instructions], contents=[Message(role="user", content=text)], max_tokens=max_tokens
    ))
    if response.error_message:
        raise RuntimeError(f"LLM call failed: {response.error_message}")
    return "\n".join(c.content for c in response.content if isinstance(c, Message)).strip()


# --- Memory across runs: sessions ---------------------------------------------

class Session(BaseModel):
    """What survives between run() calls: the conversation, the state, and calls awaiting approval."""
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: Optional[str] = None
    events: List[Event] = Field(default_factory=list)
    state: Dict[str, Any] = Field(default_factory=dict)
    pending_tool_calls: List[ToolCall] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class SessionManager(ABC):
    """Loads and saves sessions. Agent.run(session_id=...) uses get_or_create() and save()."""

    @abstractmethod
    async def get(self, session_id: str) -> Session | None:
        pass

    @abstractmethod
    async def save(self, session: Session) -> None:
        pass

    async def get_or_create(self, session_id: str, user_id: str | None = None) -> Session:
        session = await self.get(session_id)
        if session is None:
            return Session(session_id=session_id, user_id=user_id)
        if user_id is not None and session.user_id != user_id:
            raise PermissionError(f"Session {session_id} belongs to another user")
        return session

    async def list(self, user_id: str | None = None) -> List[Session]:
        """Sessions (of one user, if given), most recently updated first."""
        raise NotImplementedError

    async def delete(self, session_id: str) -> None:
        raise NotImplementedError

    @staticmethod
    def _newest_first(sessions, user_id: str | None) -> List[Session]:
        found = [s for s in sessions if user_id is None or s.user_id == user_id]
        return sorted(found, key=lambda s: s.updated_at, reverse=True)


class InMemorySessionManager(SessionManager):
    """Sessions in a dict: gone when the process exits. Copies on the way in and out, like a real store."""

    def __init__(self):
        self._sessions: Dict[str, Session] = {}

    async def get(self, session_id: str) -> Session | None:
        session = self._sessions.get(session_id)
        return session.model_copy(deep=True) if session else None

    async def save(self, session: Session) -> None:
        session.updated_at = datetime.now()
        self._sessions[session.session_id] = session.model_copy(deep=True)

    async def list(self, user_id: str | None = None) -> List[Session]:
        return [s.model_copy(deep=True) for s in self._newest_first(self._sessions.values(), user_id)]

    async def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


class FileSessionManager(SessionManager):
    """
    One JSON file per session, so a conversation (or a tool call waiting for approval) survives a
    restart and can be resumed by another process. Values that aren't JSON are saved as strings.
    """

    def __init__(self, directory: Path = OUTPUT_DIR / "sessions"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        if not re.fullmatch(r"[\w.-]+", session_id):
            raise ValueError(f"Invalid session id: {session_id!r}")
        return self.directory / f"{session_id}.json"

    async def get(self, session_id: str) -> Session | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        return Session.model_validate_json(path.read_text(encoding="utf-8"))

    async def save(self, session: Session) -> None:
        session.updated_at = datetime.now()
        path = self._path(session.session_id)
        tmp = path.with_suffix(".tmp")  # write then rename, so a crash never leaves half a file
        tmp.write_text(session.model_dump_json(indent=2, fallback=str), encoding="utf-8")
        tmp.replace(path)

    async def list(self, user_id: str | None = None) -> List[Session]:
        sessions = []
        for path in self.directory.glob("*.json"):
            try:
                sessions.append(Session.model_validate_json(path.read_text(encoding="utf-8")))
            except ValueError:
                print(f"  [sessions] skipping unreadable {path.name}")
        return self._newest_first(sessions, user_id)

    async def delete(self, session_id: str) -> None:
        self._path(session_id).unlink(missing_ok=True)


# --- Agent --------------------------------------------------------------------

# A reply cut off at the output-token limit with no tool call is not an answer (typically the model
# rambled until the limit). The loop asks it to act instead, at most this many times in a row; then
# the run ends as "truncated", so callers can tell "finished" from "gave up".
MAX_TRUNCATION_CONTINUATIONS = 2
TRUNCATION_NUDGE = (
    "Your previous reply hit the output-token limit before you took an action or finished. Do not repeat "
    "the long reasoning. Decide the next concrete step and call a tool now, or give the final answer briefly."
)
TRUNCATION_STUB = "(reply cut off at the output-token limit before any action)"
UNPARSED_TOOL_CALL = (
    "{model} replied with a tool call that couldn't be parsed, so the turn was stopped rather than answered "
    "from a partial call. Retry, or switch to a larger model - smaller local models drift off the tool-call "
    "format, especially with many tools in play."
)
INTERRUPTED = "Interrupted by the user before this call ran."
NOT_RUN_PENDING = (
    "Not run: this call was waiting for the user's approval when the user sent a new message instead. "
    "Call it again if it is still needed."
)
NOT_RUN_LOST = "Tool call interrupted: no result was recorded. Call it again if it is still needed."
# The reviewer pauses for the rest of the turn after this many denials IN A ROW: approvals then come
# to the user, so a reviewer that is wrong (or an agent that keeps trying) can't loop forever.
REVIEWER_TRIP = 5
REVIEWER_PAUSED = (
    f"Auto-approve is paused for the rest of this answer: the reviewer blocked {REVIEWER_TRIP} actions in a row, "
    "so approvals now come to you."
)

# An identical tool call (same tool, same arguments) is run once per answer. Small models otherwise retry
# a failing command unchanged until max_steps, writing the same text each time; with "always allow" no
# approval stops them. A repeat isn't run, the model is told why; after this many, the answer ends.
REPEAT_LIMIT = 3
REPEATED_CALL = (
    "Not run: you already made this exact call in this answer, and its result is above. Running it again "
    "gives the same result. Do something different (fix the command or arguments), or tell the user what "
    "went wrong and what they could do."
)

RunStatus = Literal["completed", "needs_approval", "max_steps", "truncated", "interrupted", "stuck"]


@dataclass
class RunResult:
    """How a run ended. `answer` is set when it completed; `detail` says why it stopped otherwise."""
    status: RunStatus
    answer: Optional[str] = None
    detail: Optional[str] = None


@dataclass
class _RunControl:
    """The live handles of a running turn: the Stop flag and messages the user sent meanwhile."""
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    steering: List[str] = field(default_factory=list)
    attended: bool = True  # someone can answer an approval now (not an automation)
    reviewer_denials: int = 0  # in a row, this turn
    calls_made: set = field(default_factory=set)  # (tool, arguments as JSON) run in this turn
    repeats: int = 0  # identical calls refused in this turn


class Agent:
    """Calls the LLM, runs the tools it asks for, and repeats until it answers without tools."""

    def __init__(
        self,
        llm: LlmClient,
        tools: List[BaseTool | Callable] = (),
        instructions: str | List[str] = (),
        name: str = "agent",
        max_steps: int = 10,
        request_processors: List[RequestProcessor] = (),
        session_manager: SessionManager | None = None,
        memory=None,
        context_window: int | None = None,
        compact: bool = True,
        tool_result_max_bytes: int | None = DEFAULT_TOOL_RESULT_MAX_BYTES,
        files_dir: Path = OUTPUT_DIR / "agent_files",
        permission_mode: Mode | str = Mode.INTERACTIVE,
        stream: bool = True,
        reviewer: Reviewer | None = None,
    ):
        """
        session_manager:        keeps conversations between run() calls; needed for run(session_id=...).
        memory:                 a memory.Memory. Adds its tools (remember, memory_update, ...) and puts what
                                the agent remembers into the instructions when a session starts.
        context_window:         the model's window in tokens. Default: the num_ctx sent to Ollama, else 128k.
        compact:                summarize older events when a request nears 80% of the window.
        tool_result_max_bytes:  tool results over this size keep their head and tail; the full text is
                                saved under files_dir, where the read_file tool can read it back. None: off.
        permission_mode:        the default for sessions that didn't choose one (permissions.Mode).
        stream:                 stream reply text to on_update as "delta" while it is generated.
        reviewer:               judges would-be approvals in Mode.AUTO_APPROVE. Default: one using `llm`.
        """
        tools = list(tools)
        if memory is not None:
            tools += memory.tools()
        if tool_result_max_bytes or compact:
            tools.append(self._read_file_tool(files_dir))

        self.llm = llm
        self.tools = [t if isinstance(t, BaseTool) else FunctionTool(t) for t in tools]
        self.instructions = [instructions] if isinstance(instructions, str) else list(instructions)
        self.name = name
        self.max_steps = max_steps
        self.request_processors = list(request_processors)  # run in order before every LLM call
        self.session_manager = session_manager
        self.memory = memory
        # Ollama's window is the num_ctx we send, not a guess: compact before Ollama silently cuts.
        self.context_window = context_window or llm.config.get("num_ctx") or compaction.DEFAULT_CONTEXT_WINDOW
        self.compact = compact
        self.tool_result_max_bytes = tool_result_max_bytes
        self.files_dir = Path(files_dir)
        self.permission_mode = Mode.parse(permission_mode)
        self.permissions = PermissionEngine()
        self.reviewer = reviewer or Reviewer(llm)
        self.stream = stream
        self._active: Dict[str, _RunControl] = {}  # session (or execution) id -> its running turn

        self._tools_by_name = {}
        for tool in self.tools:
            if tool.tool_definition is None:
                raise ValueError(f"Tool '{tool.name}' has no tool_definition, so the model can't call it")
            if tool.name in self._tools_by_name:
                raise ValueError(f"Duplicate tool name '{tool.name}'")
            self._tools_by_name[tool.name] = tool

    async def run(
        self,
        question: str | None = None,
        context: ExecutionContext | None = None,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        confirmations: Dict[str, bool | Literal["always"]] | None = None,
        permission_mode: Mode | str | None = None,
        attended: bool = True,
        on_update: Callable[[str, Any], None] | None = None,
    ) -> RunResult:
        """Answer `question`. `context` keeps the full history.

        With `session_id`, the history comes from the session manager and is saved back afterwards,
        so the next run() with the same id continues the conversation.

        Returns how the run ended (RunResult.status):
          completed       answered; RunResult.answer is the reply.
          needs_approval  paused: context.pending_tool_calls (or the session's) lists the calls. Continue with
                          run(confirmations={tool_call_id: True / False / "always"}); "always" also allows that
                          tool for the rest of the session. A new question instead closes the waiting calls.
          max_steps       ran out of steps without an answer.
          truncated       the model's replies kept hitting the output-token limit.
          interrupted     request_interrupt() stopped it.
          stuck           the model kept repeating the same tool call (REPEAT_LIMIT times).
        permission_mode sets the session's mode (permissions.Mode) from this run on.
        attended=False (automations): nobody is there to answer, so the auto-approve reviewer is not used
        and every approval waits for a person.
        on_update(kind, data) is called as the run progresses (see ExecutionContext.on_update).
        """
        if session_id is None:
            context = context or ExecutionContext()
            if on_update is not None:
                context.on_update = on_update
            return await self._run(question, context, confirmations, permission_mode, attended)
        if context is not None:
            raise ValueError("Pass either context or session_id, not both")
        if self.session_manager is None:
            raise ValueError("run(session_id=...) needs an Agent created with a session_manager")

        session = await self.session_manager.get_or_create(session_id, user_id=user_id)
        context = ExecutionContext(
            session_id=session.session_id,
            user_id=session.user_id,
            events=list(session.events),
            state=session.state,
            pending_tool_calls=list(session.pending_tool_calls),
            on_update=on_update,
        )
        try:
            return await self._run(question, context, confirmations, permission_mode, attended)
        finally:
            # Saved even if the run fails, so the events up to the failure are kept.
            session.events = context.events
            session.state = context.state
            session.pending_tool_calls = context.pending_tool_calls
            await self.session_manager.save(session)

    def request_interrupt(self, run_id: str) -> bool:
        """Stop the running turn of this session (or execution) id as soon as possible: mid-reply, mid-tool
        or between steps. Every call that won't run still gets a result, so the history has no orphans.
        False if nothing is running."""
        control = self._active.get(run_id)
        if control is None:
            return False
        control.cancel.set()
        return True

    def queue_steering(self, run_id: str, text: str) -> bool:
        """Add a user message to the running turn: the model sees it at its next step, without waiting
        for the turn to end. False if nothing is running (send it as a new question instead)."""
        control = self._active.get(run_id)
        if control is None or control.cancel.is_set():
            return False
        control.steering.append(text)
        return True

    async def _run(
        self,
        question: str | None,
        context: ExecutionContext,
        confirmations: Dict[str, bool | Literal["always"]] | None,
        permission_mode: Mode | str | None,
        attended: bool = True,
    ) -> RunResult:
        run_id = context.session_id or context.execution_id
        if run_id in self._active:
            raise RuntimeError("This session is already running; stop it or steer it instead")
        control = self._active[run_id] = _RunControl(attended=attended)
        try:
            return await self._turn(question, context, confirmations, permission_mode, control)
        finally:
            self._active.pop(run_id, None)

    async def _turn(
        self,
        question: str | None,
        context: ExecutionContext,
        confirmations: Dict[str, bool | Literal["always"]] | None,
        permission_mode: Mode | str | None,
        control: _RunControl,
    ) -> RunResult:
        if permission_mode is not None:
            context.state["permission_mode"] = Mode.parse(permission_mode).value
        if confirmations:
            if not context.pending_tool_calls:
                raise ValueError("No tool call is waiting for confirmation")
            await self._resolve_pending(context, confirmations, control)
        elif context.pending_tool_calls and not question:
            waiting = ", ".join(f"{c.name} ({c.tool_call_id})" for c in context.pending_tool_calls)
            raise ValueError(f"Waiting for confirmation of {waiting}; pass confirmations={{id: True/False}}")
        elif not question:
            raise ValueError("A question is required")

        if question:
            # A new message while calls wait for approval (or after a crash between a call and its
            # result) would leave calls without results, which providers reject. Close them first.
            self._repair_dangling_tool_calls(context)
            context.add_event(Event(author="user", content=[Message(role="user", content=question)]))
        context.memory_writes = []
        self._load_memories(context)

        continuations = 0
        while context.current_step < self.max_steps:
            if control.cancel.is_set():
                return RunResult("interrupted", detail="Stopped by the user")
            request = await self._build_request(context)
            # Compaction checkpoint: before every call, so also between tool steps of one run.
            if self._compaction_due(context, request) and await self._compact_now(context):
                request = await self._build_request(context)
            streamed: List[str] = []

            def on_delta(text: str):
                streamed.append(text)
                context.emit("delta", text)

            use_stream = self.stream and context.on_update is not None
            response = await self._interruptible(self.llm.generate(request, on_delta=on_delta if use_stream else None), control)
            if response is None:
                # The part of the reply the user watched arrive is kept, so the chat shows what was said.
                if "".join(streamed).strip():
                    context.add_event(Event(author=self.name, content=[Message(role="assistant", content="".join(streamed))]))
                return RunResult("interrupted", detail="Stopped by the user")
            if response.error_message:
                # A context-overflow error (the estimate was off) goes into compaction instead of
                # failing the run. Each pass moves the boundary forward or gives up, so this ends.
                if self.compact and compaction.is_context_overflow(response.error_message):
                    self._learn_window_from(response.error_message)
                    if await self._compact_now(context, force=True):
                        continue
                raise RuntimeError(f"LLM call failed: {response.error_message}")
            self._salvage(response, request)
            # The size the provider measured, and how much history it covered (see _compaction_due).
            context.state["last_context_tokens"] = response.usage_metadata.get("prompt_tokens") or None
            context.state["last_context_events"] = len(context.events)
            event = Event(author=self.name, content=response.content)
            context.add_event(event)
            context.increment_step()
            truncated = response.finish_reason == "length"
            if not truncated:
                continuations = 0

            tool_calls = [c for c in response.content if isinstance(c, ToolCall)]
            if not tool_calls:
                if control.steering:  # the user added something while this reply was written
                    self._inject_steering(context, control)
                    continue
                if truncated:
                    event.replay = "stub"
                    if continuations < MAX_TRUNCATION_CONTINUATIONS:
                        continuations += 1
                        context.add_event(Event(author="harness", content=[Message(role="user", content=TRUNCATION_NUDGE)]))
                        context.emit("continuation", {"reason": "length", "attempt": continuations})
                        continue
                    return RunResult("truncated", detail=(
                        f"The model's reply was cut off at the output-token limit with no action "
                        f"{continuations + 1} times in a row, so the turn was stopped rather than reported as complete."
                    ))
                text = "\n".join(c.content for c in response.content if isinstance(c, Message))
                if looks_like_unparsed_tool_call(text, [t.tool_definition for t in request.tools]):
                    raise RuntimeError(UNPARSED_TOOL_CALL.format(model=self.llm.model))
                context.final_result = text
                if self.memory is not None:
                    context.emit("memory_saved", list(context.memory_writes))
                return RunResult("completed", answer=text)

            await self._handle_tool_calls(tool_calls, context, control)
            if control.cancel.is_set():
                return RunResult("interrupted", detail="Stopped by the user")
            if control.repeats >= REPEAT_LIMIT:
                return RunResult("stuck", detail=(
                    "The agent kept repeating the same action without making progress, so the answer was stopped. "
                    "Try telling it exactly what to do differently."
                ))
            if context.pending_tool_calls:
                # Paused; the other calls from this step already have their results.
                return RunResult("needs_approval", detail=", ".join(c.name for c in context.pending_tool_calls))
            if control.steering:
                self._inject_steering(context, control)

        return RunResult("max_steps", detail=f"Stopped after {self.max_steps} steps without an answer")

    def _salvage(self, response: LlmResponse, request: LlmRequest):
        """Tool calls a small model wrote as text become real calls; a stray tool tag at the end of an
        otherwise finished answer is dropped. Only when tools were offered and none came back."""
        if not request.tools or any(isinstance(c, ToolCall) for c in response.content):
            return
        text = "\n".join(c.content for c in response.content if isinstance(c, Message))
        calls = salvage_tool_calls(text, [t.tool_definition for t in request.tools])
        if calls:
            response.content = [
                ToolCall(tool_call_id=f"call_salvaged_{uuid.uuid4().hex[:8]}", name=name, arguments=args)
                for name, args in calls
            ]
            return
        stripped, changed = strip_dangling_tool_tag(text)
        if changed:
            response.content = [Message(role="assistant", content=stripped)]

    async def _interruptible(self, coro, control: _RunControl):
        """Await `coro`, but give up (None) as soon as the user stops the turn. The task is cancelled;
        a tool already running in a worker thread finishes there, and its result is discarded."""
        task = asyncio.ensure_future(coro)
        stop = asyncio.ensure_future(control.cancel.wait())
        try:
            done, _ = await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return task.result()
            task.cancel()
            # Mark its outcome as seen, or asyncio logs the cancelled batch as an error nobody read.
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            return None
        finally:
            stop.cancel()

    def _inject_steering(self, context: ExecutionContext, control: _RunControl):
        for text in control.steering:
            context.add_event(Event(author="user", content=[Message(role="user", content=text)]))
        control.steering.clear()

    # --- Tool calls ---

    async def _handle_tool_calls(self, tool_calls: List[ToolCall], context: ExecutionContext, control: _RunControl):
        """
        Authorize every call first (permissions.PermissionEngine), then run the cleared ones: several
        parallel-safe reads at the same time, everything else one at a time in call order. Calls that
        need the user go to context.pending_tool_calls; every other call gets a result, also when stopped.
        """
        mode = Mode.parse(context.state.get("permission_mode", self.permission_mode))
        cleared, asks = [], []
        for call in tool_calls:
            key = (call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
            if key in control.calls_made:
                control.repeats += 1
                context.add_event(Event(author="tool", content=[
                    self._result(call, "error", REPEATED_CALL, "not run: repeated an earlier call of this answer")
                ]))
                continue
            control.calls_made.add(key)
            tool = self._tools_by_name.get(call.name)
            if tool is None or call.raw_arguments is not None:
                cleared.append((call, None))  # _run_tool answers with the error
                continue
            decision = self.permissions.evaluate(tool, mode, context.state, call.arguments)
            if decision.needs_user:
                asks.append(call)
            elif not decision.allowed:
                context.add_event(Event(author="tool", content=[self._result(
                    call, "error", f"Not allowed: {decision.reason}. Tell the user what you would have done.",
                    decision.reason,
                )]))
            else:
                cleared.append((call, decision.reason))
        if asks and mode is Mode.AUTO_APPROVE and control.attended and control.reviewer_denials < REVIEWER_TRIP:
            asks = await self._review(asks, context, control, cleared)
        context.pending_tool_calls.extend(asks)

        parallel = [(c, a) for c, a in cleared if self._parallel_safe(c)] if len(cleared) > 1 else []
        serial = [(c, a) for c, a in cleared if (c, a) not in parallel]
        if parallel:
            results = await self._interruptible(
                asyncio.gather(*[self._run_tool(c, context, a) for c, a in parallel]), control
            )
            for i, (call, _) in enumerate(parallel):
                result = results[i] if results else self._result(call, "error", INTERRUPTED, "interrupted")
                context.add_event(Event(author="tool", content=[result]))
        for call, approval in serial:
            result = None
            if not control.cancel.is_set():
                result = await self._interruptible(self._run_tool(call, context, approval), control)
            context.add_event(Event(author="tool", content=[
                result or self._result(call, "error", INTERRUPTED, "interrupted")
            ]))

    async def _review(
        self, asks: List[ToolCall], context: ExecutionContext, control: _RunControl, cleared: list
    ) -> List[ToolCall]:
        """
        Auto-approve: the reviewer judges each call that would ask the user, all at once (one action per
        review). allow -> added to `cleared`; deny -> answered with a terse refusal (the reason goes to the
        user, not the agent); unsure, or the reviewer failing -> returned, so the user is asked, with the
        reviewer's reason shown on the approval card.
        """
        turns = user_turns(context.events)
        if not turns:
            return asks
        request, history = turns[-1], turns[:-1]
        verdicts = await self._interruptible(asyncio.gather(*[
            self.reviewer.review(request, history, call.name, call.arguments) for call in asks
        ]), control)
        if verdicts is None:  # stopped while reviewing: the calls are answered as interrupted
            for call in asks:
                context.add_event(Event(author="tool", content=[self._result(call, "error", INTERRUPTED, "interrupted")]))
            return []
        still_ask = []
        for call, verdict in zip(asks, verdicts):
            print(f"  [reviewer] {call.name}: {verdict.verdict} - {verdict.reason}")
            if control.reviewer_denials >= REVIEWER_TRIP:  # tripped by an earlier call of this step
                still_ask.append(call)
            elif verdict.verdict == "allow":
                control.reviewer_denials = 0  # streak semantics: anything but a deny resets it
                cleared.append((call, f"allowed by the reviewer: {verdict.reason}"))
            elif verdict.verdict == "deny":
                control.reviewer_denials += 1
                context.add_event(Event(author="tool", content=[self._result(
                    call, "error", AGENT_DENY_MESSAGE, f"denied by the reviewer: {verdict.reason}"
                )]))
                if control.reviewer_denials == REVIEWER_TRIP:  # never trips silently
                    print(f"  [reviewer] {REVIEWER_PAUSED}")
                    context.emit("notice", REVIEWER_PAUSED)
            else:
                control.reviewer_denials = 0
                context.state.setdefault("review_notes", {})[call.tool_call_id] = verdict.reason
                still_ask.append(call)
        return still_ask

    def _parallel_safe(self, call: ToolCall) -> bool:
        tool = self._tools_by_name.get(call.name)
        return bool(tool and tool.parallel_safe and call.raw_arguments is None)

    async def _resolve_pending(
        self, context: ExecutionContext, confirmations: Dict[str, bool | Literal["always"]], control: _RunControl
    ):
        """Run the approved calls and answer the declined ones, so every call gets a result.
        "always" also allows that tool (a command tool: that exact command) for the rest of the session."""
        missing = [c.tool_call_id for c in context.pending_tool_calls if c.tool_call_id not in confirmations]
        if missing:
            raise ValueError(f"No decision for tool calls: {', '.join(missing)}")
        pending, context.pending_tool_calls = context.pending_tool_calls, []
        context.state.pop("review_notes", None)
        for call in pending:
            decision = confirmations[call.tool_call_id]
            tool = self._tools_by_name.get(call.name)
            if decision == "always" and tool is not None:
                key, value = always_allow_key(tool, call.arguments)
                context.state[key] = sorted(set(context.state.get(key, [])) | {value})
            if control.cancel.is_set():
                result = self._result(call, "error", INTERRUPTED, "interrupted")
            elif decision:
                approval = "allowed for this chat by the user" if decision == "always" else "approved by the user"
                result = await self._interruptible(self._run_tool(call, context, approval), control) or \
                    self._result(call, "error", INTERRUPTED, "interrupted")
            else:
                result = self._result(call, "error", "The user declined this tool call.", "declined by the user")
            context.add_event(Event(author="tool", content=[result]))

    def _repair_dangling_tool_calls(self, context: ExecutionContext):
        """Close every tool call that has no result with an honest stub result, right after its call
        (providers reject a history with orphaned calls). Calls waiting for approval are among them
        when the user sends a new message instead of answering."""
        pending = {c.tool_call_id for c in context.pending_tool_calls}
        context.pending_tool_calls = []
        context.state.pop("review_notes", None)
        answered = {c.tool_call_id for e in context.events for c in e.content if isinstance(c, ToolResult)}
        i = 0
        while i < len(context.events):
            orphans = [c for c in context.events[i].content if isinstance(c, ToolCall) and c.tool_call_id not in answered]
            if not orphans:
                i += 1
                continue
            stub = Event(author="tool", content=[
                self._result(c, "error", NOT_RUN_PENDING if c.tool_call_id in pending else NOT_RUN_LOST, "not run")
                for c in orphans
            ])
            at = i + 1
            while at < len(context.events) and context.events[at].author == "tool":
                at += 1  # after the results the same step did get
            context.events.insert(at, stub)
            # Indexes into the events after the insertion point move by one.
            state = context.state.get("compaction")
            if state and state.get("boundary_index", 0) >= at:
                state["boundary_index"] += 1
            if context.state.get("last_context_events", 0) >= at:
                context.state["last_context_events"] += 1
            answered.update(c.tool_call_id for c in orphans)
            i = at + 1

    # --- Long-term memory ---

    def _load_memories(self, context: ExecutionContext):
        """What the agent knows is fixed when a session starts (saved in its state): a fact it used ten
        turns ago can't silently vanish, and the instructions stay a stable prefix the model server can
        cache. Memories saved or deleted elsewhere reach NEW sessions."""
        if self.memory is None:
            return
        snapshot = context.state.get("memory_snapshot")
        if snapshot is None:
            snapshot = self.memory.session_snapshot(context.user_id)
            context.state["memory_snapshot"] = snapshot
        context.emit("memory_recalled", snapshot["memories"])

    # --- Context window ---

    def _compaction_due(self, context: ExecutionContext, request: LlmRequest) -> bool:
        """
        The trigger check: is the request at 80% of the window (capped at 250k tokens)?
        Signal: the prompt size the provider reported for the previous call plus an estimate of the
        events added since, or the chars/4 estimate of the whole request if that is larger (a provider
        may not report usage, or report only the part it didn't have cached).
        """
        if not self.compact:
            return False
        signal = compaction.estimate_tokens(self.llm._build_messages(request)) + compaction.estimate_tokens(
            [t.tool_definition for t in request.tools]
        )
        reported = context.state.get("last_context_tokens")
        if reported:
            since = context.events[context.state.get("last_context_events", len(context.events)):]
            added = compaction.estimate_tokens([item.model_dump() for event in since for item in event.content])
            signal = max(signal, reported + added)
        return compaction.should_compact(signal, self.context_window)

    async def _compact_now(self, context: ExecutionContext, force: bool = False) -> str | None:
        """
        Summarize the older events into context.state["compaction"]; returns a notice when the request
        changed, else None. Failure policy (unattended, there is no one to ask "retry or trim?"):
        retry once, then drop the oldest 10% of the events without a summary.
        """
        window = self.context_window
        trigger = compaction.trigger_tokens(window)
        summary_max_tokens, span_chars = compaction.summarizer_budget(window)
        user_budget = compaction.user_message_budget(trigger)
        prior = compaction.CompactionState.from_dict(context.state.get("compaction"))
        events = [event.model_dump(mode="json") for event in context.events]

        async def summarize(system: str, text: str, max_tokens: int) -> str:
            return await complete_text(self.llm, system, text, max_tokens=max_tokens)

        state, failed = None, False
        for _ in range(2):  # first try + one retry
            try:
                state = await compaction.build_state(
                    events,
                    complete=summarize,
                    keep_tokens=int(compaction.KEEP_RECENT_FRACTION * trigger),
                    prior=prior,
                    summary_max_tokens=summary_max_tokens,
                    span_budget_chars=span_chars,
                    user_budget_tokens=user_budget,
                )
                failed = False
                break
            except Exception as e:
                failed = True
                print(f"  [context] summary failed: {type(e).__name__}: {e}")
        if state is not None:
            notice = "Context compacted: earlier turns were summarized"
        elif failed or force:
            state = compaction.trim_state(events, prior=prior, user_budget_tokens=user_budget)
            if state is None:
                return None
            notice = "Context trimmed: oldest turns dropped (summary unavailable)"
        else:
            return None

        # The verbatim transcript up to the boundary goes next to the spilled tool results, and the
        # compacted block says where it is: a detail the summary dropped costs one read, not a guess.
        try:
            path = self._files_dir(context) / f"compacted-transcript-upto-{state.boundary_index:04d}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(compaction.render_transcript(events, state.boundary_index), encoding="utf-8")
            state.transcript_path = str(path)
        except OSError:
            pass
        context.state["compaction"] = state.as_dict()
        context.state.pop("last_context_tokens", None)  # stale once the request shrank
        print(f"  [context] {notice} (events 0-{state.boundary_index - 1})")
        context.emit("compacted", {"text": notice, "compaction": state.as_dict()})
        return notice

    def _learn_window_from(self, error: str):
        """The provider's overflow error named its limit, smaller than what we assumed: use it from now on."""
        limit = compaction.overflow_limit(error)
        if limit and limit < self.context_window:
            print(f"  [context] the provider's limit is {limit} tokens, not {self.context_window}")
            self.context_window = limit

    def _files_dir(self, context: ExecutionContext) -> Path:
        """Where this session's spilled tool results and compacted transcripts go."""
        return self.files_dir / re.sub(r"[^\w.-]", "_", context.session_id or context.execution_id)

    @staticmethod
    def _read_file_tool(files_dir: Path, max_chars: int = 8000) -> FunctionTool:
        root = Path(files_dir).resolve()

        def read_file(path: str, start_line: int = 1, max_lines: int = 200) -> str:
            """Read lines of a file you saved earlier in this session: the full text of a long tool
            result, or the transcript of compacted turns. Use the exact path given in the conversation."""
            target = Path(path).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"No such saved file. Only files under {root} can be read.")
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, start_line)
            chunk, size = [], 0
            for line in lines[start - 1: start - 1 + max(1, max_lines)]:
                if chunk and size + len(line) > max_chars:  # stay under the tool-result cap
                    break
                chunk.append(line)
                size += len(line) + 1
            end = start + len(chunk) - 1
            more = f"continue with start_line={end + 1}" if end < len(lines) else "end of file"
            return "\n".join(chunk) + f"\n[lines {start}-{end} of {len(lines)}; {more}]"

        return FunctionTool(read_file, parallel_safe=True)

    async def _build_request(self, context: ExecutionContext) -> LlmRequest:
        """
        What the LLM sees: the instructions plus what the agent remembers, the compacted block (if any)
        standing in for the older events, the events after it, then the request processors.
        """
        state = compaction.CompactionState.from_dict(context.state.get("compaction"))
        block, events = compaction.apply_to_outbound(context.events, state)
        contents = [Message(role="user", content=block)] if block else []
        for event in events:
            if event.replay == "stub":
                contents.append(Message(role="assistant", content=TRUNCATION_STUB))
            else:
                contents += event.content
        instructions = list(self.instructions)
        if self.memory is not None:
            snapshot = context.state.get("memory_snapshot") or {}
            if snapshot.get("instructions"):
                instructions.append(snapshot["instructions"])
            # Only the saving switch is checked per call: it governs an action, so it applies the
            # moment the user flips it. What the agent knows stays fixed for the session.
            notice = self.memory.turn_notice(context.user_id)
            if notice:
                instructions.append(notice)
        request = LlmRequest(instructions=instructions, contents=contents, tools=list(self.tools))
        for processor in self.request_processors:
            await processor.process_llm_request(request, context)
        return request

    @staticmethod
    def _result(call: ToolCall, status: str, output: Any, approval: str | None) -> ToolResult:
        return ToolResult(tool_call_id=call.tool_call_id, name=call.name, status=status, content=[output], approval=approval)

    async def _run_tool(self, call: ToolCall, context: ExecutionContext, approval: str | None = None) -> ToolResult:
        """Run one tool call. Always returns a result, so every call in the history gets an answer.
        `approval` records how the call was cleared."""
        def result(status, output):
            return self._result(call, status, output, approval)

        if call.raw_arguments is not None:
            return result("error", f"Arguments were not valid JSON: {call.raw_arguments}")
        tool = self._tools_by_name.get(call.name)
        if tool is None:
            return result("error", f"Unknown tool '{call.name}'. Available: {', '.join(self._tools_by_name)}")
        try:
            output = await tool(context, **call.arguments)
        except Exception as e:
            print(f"  [tool] {call.name}({call.arguments}) failed: {type(e).__name__}")
            return result("error", f"{type(e).__name__}: {e}")
        # What the model sees (and reads again on every later call) is bounded here, once, for every tool.
        output = bound_tool_result(
            output,
            max_bytes=self.tool_result_max_bytes,
            spill_dir=self._files_dir(context),
            step=len(context.events),
            tool_name=call.name,
        )
        preview = str(output).replace("\n", " ")
        print(f"  [tool] {call.name}({call.arguments}) -> {preview[:150]}{'...' if len(preview) > 150 else ''}")
        return result("success", output)


# --- Demo ---------------------------------------------------------------------

def add_numbers(a: float, b: float) -> float:
    """Add two numbers and return their sum."""
    return a + b


def multiply_numbers(a: float, b: float) -> float:
    """Multiply two numbers and return their product."""
    return a * b


async def main(question: str):
    agent = Agent(
        llm=default_llm(),
        tools=[add_numbers, multiply_numbers],
        instructions="Use the tools for arithmetic. Call one tool at a time and use its result in the next step.",
    )
    result = await agent.run(question, ExecutionContext())
    print(result.answer if result.status == "completed" else f"{result.status}: {result.detail}")


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What is the result of (6.7 + 3.3) * 2.0?"))
