"""
run_shell: the agent runs a command on this machine (after OpenWorker's coworker/tools/shell.py).

Safety is permission gating, not the tool: its risk is EXEC, so in the default mode every call waits
for the user's approval, and "always allow" covers only that exact command (permissions.py). Each call
is its own non-interactive process (stdin closed) with a timeout; stopping the turn kills it.
Left out from OpenWorker: the persistent shell (cd/export carrying over between calls), background
tasks and sandboxing.
"""
import asyncio
import os
import platform
import signal
from pathlib import Path

from agent import FunctionTool
from permissions import RiskClass

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600


def _kill(proc: asyncio.subprocess.Process):
    """The whole process group: a shell's children (curl, ...) die with it."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def shell_tool(workdir: Path | None = None) -> FunctionTool:
    workdir = Path(workdir or Path.home())
    system = f"{platform.system()} (/bin/sh)"  # create_subprocess_shell uses /bin/sh, not the user's $SHELL

    async def run_shell(command: str, description: str = "", timeout_seconds: int = DEFAULT_TIMEOUT) -> dict:
        """Run a shell command on the user's machine and get its exit code and output.
        Use it whenever the user asks you to run, check, download or look something up with a command:
        run it yourself, don't ask the user to. The user approves each command before it runs.
        Commands are non-interactive (no input, no password prompts). The command runs in sh: put URLs and
        arguments that contain ( ) ? & * ; or spaces in single quotes. If a command fails, read its error and
        change the command; never run the same failing command again.

        Args:
            command: The command line to run.
            description: In a few words, what it is for (shown to the user when they approve it).
            timeout_seconds: Stop it after this many seconds (max 600).
        """
        timeout = min(max(1, int(timeout_seconds or DEFAULT_TIMEOUT)), MAX_TIMEOUT)
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=workdir,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # its own process group, so a kill reaches its children
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            _kill(proc)
            await proc.wait()
            return {"exit_code": None, "timed_out": True, "error": f"Stopped after {timeout} seconds."}
        except asyncio.CancelledError:  # the user stopped the turn
            _kill(proc)
            raise
        return {
            "exit_code": proc.returncode,
            "stdout": stdout.decode("utf-8", errors="replace"),
            "stderr": stderr.decode("utf-8", errors="replace"),
        }

    run_shell.__doc__ = run_shell.__doc__.replace(
        "Commands are non-interactive", f"It runs on {system} in {workdir}. Commands are non-interactive"
    )
    return FunctionTool(run_shell, risk=RiskClass.EXEC)
