"""
Permission engine (ported from OpenWorker's coworker/permissions.py and risk.py): decides allow / deny /
ask-the-user for each proposed tool call. It only decides; the agent routes "ask" to the user, and
records on every ToolResult how the call was cleared (the audit trail).

Risk is a declared property of each tool (BaseTool(risk=...)), not a list of names in the engine.
Left out from OpenWorker: the file-system floors (protected paths, out-of-root writes, git hooks),
the shell-command allowlists and the LLM auto-approve reviewer. They guard file and shell tools,
which this agent doesn't have.
"""
from dataclasses import dataclass
from enum import Enum


class RiskClass(str, Enum):
    READ = "read"  # no side effects: always allowed
    EGRESS = "egress"  # reaches the network: the request itself can carry data off the machine
    WRITE_LOCAL = "write_local"  # changes files on this machine
    EXEC = "exec"  # runs commands
    EXTERNAL = "external"  # side effects off the machine; also every third-party (MCP) tool


def is_consequential(risk: RiskClass) -> bool:
    """Anything but a pure read needs the permission engine's attention."""
    return risk is not RiskClass.READ


class Mode(str, Enum):
    DISCUSS = "discuss"  # read-only conversation: consequential tools are refused, not asked about
    INTERACTIVE = "interactive"  # reads run, everything else asks first (default)
    # Interactive, but a reviewer model (reviewer.py) judges each would-be approval first: clear allows
    # run without asking, everything else still reaches the user. It can only turn "ask" into "allow",
    # never "blocked" into "allow"; this engine treats the mode exactly like INTERACTIVE.
    AUTO_APPROVE = "auto-approve"
    BYPASS_APPROVALS = "bypass-approvals"  # everything runs; each call still records why

    @classmethod
    def parse(cls, value) -> "Mode":
        try:
            return cls(value)
        except ValueError:
            return cls.INTERACTIVE


@dataclass
class Decision:
    allowed: bool
    reason: str  # recorded on the ToolResult as its approval provenance
    needs_user: bool = False


def always_allow_key(tool, arguments: dict) -> tuple[str, str]:
    """What "always allow" grants, as (state key, value). A command tool can do anything, so its grant
    covers only that exact command line, never the tool; for other tools it covers the tool."""
    if getattr(tool, "risk", None) is RiskClass.EXEC:
        return "allowed_commands", str((arguments or {}).get("command", ""))
    return "allowed_tools", tool.name


class PermissionEngine:
    def evaluate(self, tool, mode: Mode, allowed: dict[str, list], arguments: dict | None = None) -> Decision:
        """`allowed`: the session's "always allow" grants ({"allowed_tools": [...], "allowed_commands": [...]})."""
        risk = getattr(tool, "risk", RiskClass.READ)
        if not is_consequential(risk):
            return Decision(True, "auto: read-only tool")
        if mode is Mode.DISCUSS:
            return Decision(False, f"blocked: {mode.value} mode is read-only ({tool.name} is {risk.value})")
        if mode is Mode.BYPASS_APPROVALS:
            return Decision(True, f"cleared by mode: {mode.value}")
        key, value = always_allow_key(tool, arguments)
        if value in (allowed.get(key) or ()):
            return Decision(True, "allowed for this chat by the user")
        return Decision(False, f"{tool.name} is {risk.value}: needs the user's approval", needs_user=True)
