from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import logging
import os
import re
import shutil
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 10 MB line buffer so large ACP JSON-RPC lines never trigger LimitOverrunError
SUBPROCESS_STREAM_LIMIT = 10 * 1024 * 1024
# Keep inline base64 audio well below SUBPROCESS_STREAM_LIMIT (~8 MB base64 for 6 MB raw)
MAX_INLINE_AUDIO_BYTES = 6 * 1024 * 1024
CANCEL_GRACE_SECONDS = 5.0

_SAFE_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
BRAIN_ARTIFACTS_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"


def get_brain_artifacts_dir() -> Path:
    raw = os.getenv("AGY_BRAIN_DIR", "").strip().strip('"').strip("'")
    if raw:
        return Path(raw).expanduser()
    return BRAIN_ARTIFACTS_DIR


@dataclass(frozen=True)
class AudioAttachment:
    """Audio or voice payload attached to an ACP `session/prompt` turn."""

    data_b64: str
    mime_type: str
    file_path: Path | None = None


@dataclass
class ToolEvent:
    tool_id: str
    tool_name: str
    summary: str
    status: str = "running"  # running | success | error


@dataclass
class StreamProgress:
    session_id: str | None = None
    model: str | None = None
    text: str = ""
    tools: list[ToolEvent] = field(default_factory=list)
    started_at: float = field(default_factory=time.monotonic)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)


@dataclass
class GeminiResult:
    text: str
    session_id: str | None
    model: str | None
    exit_code: int
    duration_seconds: float
    tools: list[ToolEvent] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    stderr: str = ""
    cancelled: bool = False
    timed_out: bool = False
    error_message: str | None = None


@dataclass
class QuotaBucket:
    window: str  # "5h" | "weekly" | raw name
    name: str
    remaining_percent: float  # 0..100
    reset_time: str | None = None  # ISO-8601 UTC string when meaningful


@dataclass
class QuotaGroup:
    name: str
    buckets: list[QuotaBucket] = field(default_factory=list)


@dataclass(frozen=True)
class PermissionOption:
    option_id: str
    name: str
    kind: str = ""  # allow_once | allow_always | reject_once | reject_always


@dataclass(frozen=True)
class PermissionRequest:
    session_key: str
    session_id: str
    tool_call_id: str
    title: str
    kind: str
    summary: str
    options: list[PermissionOption] = field(default_factory=list)


@dataclass(frozen=True)
class PermissionDecision:
    option_id: str | None = None
    cancelled: bool = False


@dataclass(frozen=True)
class AcpWorkerInfo:
    worker_key: str
    pid: int | None
    sandbox: bool
    cwd: str
    active_turns: int
    loaded_sessions: int
    idle_seconds: float


ProgressCallback = Callable[[StreamProgress], Awaitable[None]]
PermissionCallback = Callable[[PermissionRequest], Awaitable[PermissionDecision]]


class AcpRpcError(RuntimeError):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"ACP RPC error ({code}): {message}")
        self.code = code
        self.rpc_message = message
        self.data = data


def parse_agy_usage_output(raw: str) -> list[QuotaGroup]:
    """Parses `agy usage --json` (or TSV text fallback) into structured quota groups."""
    text = raw.strip()
    if not text:
        return []

    groups: list[QuotaGroup] = []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict):
        cmd = payload.get("command")
        data = cmd.get("data") if isinstance(cmd, dict) else None
        raw_groups = data.get("groups") if isinstance(data, dict) else None
        if isinstance(raw_groups, list):
            for grp in raw_groups:
                if not isinstance(grp, dict):
                    continue
                g_name = str(grp.get("name") or "Models").strip()
                buckets: list[QuotaBucket] = []
                for b in grp.get("buckets") or []:
                    if not isinstance(b, dict):
                        continue
                    frac = b.get("remaining_fraction")
                    if not isinstance(frac, (int, float)):
                        continue
                    pct = max(0.0, min(100.0, float(frac) * 100.0))
                    window = str(b.get("window") or b.get("name") or "").strip()
                    b_name = str(b.get("name") or window).strip()
                    reset_raw = str(b.get("reset_time") or "").strip()
                    reset_time = None if (not reset_raw or reset_raw.startswith("1970-01-01")) else reset_raw
                    buckets.append(
                        QuotaBucket(
                            window=window,
                            name=b_name,
                            remaining_percent=pct,
                            reset_time=reset_time,
                        )
                    )
                if buckets:
                    buckets.sort(key=lambda item: (0 if item.window == "5h" else 1 if item.window == "weekly" else 2))
                    groups.append(QuotaGroup(name=g_name, buckets=buckets))
            if groups:
                return groups

        resp_text = payload.get("response")
        if isinstance(resp_text, str) and resp_text.strip():
            text = resp_text.strip()

    by_group: dict[str, list[QuotaBucket]] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 3:
            continue
        g_name, limit_name, pct_str = parts[0], parts[1], parts[2]
        match = re.search(r"(\d+(?:\.\d+)?)\s*%", pct_str)
        if not match:
            continue
        pct = max(0.0, min(100.0, float(match.group(1))))
        lower = limit_name.lower()
        window = (
            "5h"
            if ("five hour" in lower or "5h" in lower or "5-hour" in lower)
            else ("weekly" if "weekly" in lower else limit_name)
        )
        reset_raw = parts[3] if len(parts) > 3 else ""
        reset_time = None if (not reset_raw or reset_raw.startswith("1970-01-01")) else reset_raw
        by_group.setdefault(g_name, []).append(
            QuotaBucket(window=window, name=limit_name, remaining_percent=pct, reset_time=reset_time)
        )

    for g_name, buckets in by_group.items():
        buckets.sort(key=lambda item: (0 if item.window == "5h" else 1 if item.window == "weekly" else 2))
        groups.append(QuotaGroup(name=g_name, buckets=buckets))
    return groups


def summarize_tool_parameters(parameters: Any) -> str:
    """Produces a short human-readable summary of a tool invocation."""
    if isinstance(parameters, str) and parameters.strip():
        compact = " ".join(parameters.strip().split())
        return compact[:87] + "..." if len(compact) > 90 else compact
    if not isinstance(parameters, dict) or not parameters:
        return ""
    preferred_keys = (
        "command",
        "CommandLine",
        "cmd",
        "file_path",
        "Path",
        "path",
        "target_file",
        "directory",
        "dir_path",
        "pattern",
        "query",
        "url",
        "name",
        "toolSummary",
    )
    for key in preferred_keys:
        val = parameters.get(key)
        if isinstance(val, str) and val.strip():
            compact = " ".join(val.strip().split())
            if len(compact) > 90:
                compact = compact[:87] + "..."
            return compact
    for key, val in parameters.items():
        if isinstance(val, (str, int, float, bool)):
            compact = f"{key}={val}"
            if len(compact) > 90:
                compact = compact[:87] + "..."
            return compact
    return ""


def _candidate_bin_dirs() -> list[Path]:
    """Returns common Antigravity CLI bin directories."""
    candidates: list[Path] = []

    def _add(raw: str | Path | None) -> None:
        if not raw:
            return
        try:
            p = Path(os.path.expandvars(str(raw))).expanduser()
        except Exception:
            return
        if p not in candidates:
            candidates.append(p)

    home = Path.home()
    if os.name == "nt":
        localappdata = os.environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        _add(Path(localappdata) / "agy" / "bin")
        _add(Path(localappdata) / "Programs" / "antigravity" / "bin")
        _add(Path(localappdata) / "Programs" / "Antigravity" / "bin")
        _add(home / ".antigravity" / "bin")
        _add(home / ".local" / "bin")
    else:
        _add(home / ".antigravity" / "bin")
        _add(home / ".local" / "bin")
        _add("/usr/local/bin")
        _add("/opt/homebrew/bin")

    return candidates


def _find_cli_in_dir(directory: Path, stem: str = "agy") -> Path | None:
    if not directory.is_dir():
        return None
    names = (
        (f"{stem}.exe", f"{stem}.cmd", f"{stem}.bat", stem)
        if os.name == "nt"
        else (stem,)
    )
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_agy_executable(cli_path: str = "agy") -> list[str]:
    """Resolves the Antigravity CLI (`agy`) executable path."""
    cleaned = cli_path.strip().strip('"').strip("'") or "agy"
    expanded = os.path.expandvars(cleaned)
    explicit = Path(expanded).expanduser()

    resolved_path: Path | None = None
    if explicit.is_file():
        resolved_path = explicit.resolve()
    elif explicit.is_dir():
        resolved_path = _find_cli_in_dir(explicit, stem="agy")
    else:
        in_path = shutil.which(expanded)
        if in_path:
            resolved_path = Path(in_path).resolve()
        else:
            stem = Path(expanded).stem or "agy"
            for directory in _candidate_bin_dirs():
                found = _find_cli_in_dir(directory, stem=stem)
                if found is not None:
                    resolved_path = found
                    break

    if resolved_path is None:
        hint = (
            "Install Antigravity CLI in PowerShell with:\n"
            "  irm https://antigravity.google/cli/install.ps1 | iex\n"
            "Then restart your terminal or set AGY_CLI_PATH in .env "
            "(usually %LOCALAPPDATA%\\agy\\bin\\agy.exe)."
        )
        raise FileNotFoundError(f"Antigravity CLI executable not found: {cli_path!r}. {hint}")

    return [str(resolved_path)]


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


async def terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    if os.name == "nt":
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=10)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=5)
            return
        except Exception as exc:
            logger.debug("taskkill failed for PID %s: %s", proc.pid, exc)
    try:
        proc.terminate()
        await asyncio.wait_for(proc.wait(), timeout=5)
    except Exception:
        try:
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=5)
        except Exception:
            pass


_terminate_process_tree = terminate_process_tree


def _extract_acp_chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        ctype = str(content.get("type") or "").lower()
        if ctype in {"", "text"}:
            text = content.get("text")
            if isinstance(text, str):
                return text
        inner = content.get("content")
        if inner is not None:
            return _extract_acp_chunk_text(inner)
        return ""
    return _extract_text_content(content)


def parse_permission_request(
    session_key: str,
    params: dict[str, Any],
) -> PermissionRequest:
    """Parses an ACP `session/request_permission` payload into a PermissionRequest."""
    session_id = str(params.get("sessionId") or params.get("session_id") or "")
    tool_call = params.get("toolCall") if isinstance(params.get("toolCall"), dict) else {}
    tool_call_id = str(tool_call.get("toolCallId") or tool_call.get("id") or "")
    title = str(
        tool_call.get("title")
        or tool_call.get("name")
        or tool_call.get("toolName")
        or "Tool action"
    ).strip()
    kind = str(tool_call.get("kind") or "").strip()
    raw_input = (
        tool_call.get("rawInput")
        or tool_call.get("input")
        or tool_call.get("parameters")
        or tool_call.get("args")
    )
    summary = summarize_tool_parameters(raw_input)
    if not summary:
        locations = tool_call.get("locations")
        if isinstance(locations, list) and locations:
            paths = [
                str(loc.get("path"))
                for loc in locations
                if isinstance(loc, dict) and loc.get("path")
            ]
            if paths:
                summary = ", ".join(paths[:3])

    options: list[PermissionOption] = []
    raw_options = params.get("options")
    if isinstance(raw_options, list):
        for item in raw_options:
            if not isinstance(item, dict):
                continue
            opt_id = str(item.get("optionId") or item.get("id") or "").strip()
            if not opt_id:
                continue
            opt_name = str(item.get("name") or item.get("label") or opt_id).strip()
            opt_kind = str(item.get("kind") or "").strip().lower()
            options.append(PermissionOption(option_id=opt_id, name=opt_name, kind=opt_kind))

    if not options:
        options = [
            PermissionOption(option_id="allow_once", name="Allow once", kind="allow_once"),
            PermissionOption(option_id="reject_once", name="Reject", kind="reject_once"),
        ]

    return PermissionRequest(
        session_key=session_key,
        session_id=session_id,
        tool_call_id=tool_call_id,
        title=title,
        kind=kind,
        summary=summary,
        options=options,
    )


def format_permission_response_result(decision: PermissionDecision) -> dict[str, Any]:
    """Builds the ACP JSON-RPC result object for `session/request_permission`."""
    if decision.cancelled or not decision.option_id:
        return {"outcome": {"outcome": "cancelled"}}
    return {
        "outcome": {
            "outcome": "selected",
            "optionId": decision.option_id,
        }
    }


def pick_auto_allow_option(options: list[PermissionOption]) -> str | None:
    """Selects the safest allow option ID for auto-approved ACP sessions."""
    for preferred_kind in ("allow_once", "allow_always"):
        for opt in options:
            if opt.kind == preferred_kind:
                return opt.option_id
    for opt in options:
        low_id = opt.option_id.lower()
        low_kind = opt.kind.lower()
        if "allow" in low_kind or "allow" in low_id or "approve" in low_id:
            return opt.option_id
    return None


def pick_reject_option(options: list[PermissionOption]) -> str | None:
    for preferred_kind in ("reject_once", "reject_always"):
        for opt in options:
            if opt.kind == preferred_kind:
                return opt.option_id
    for opt in options:
        low_id = opt.option_id.lower()
        low_kind = opt.kind.lower()
        if "reject" in low_kind or "deny" in low_kind or "reject" in low_id or "deny" in low_id:
            return opt.option_id
    return None


_READ_ONLY_TOOL_KINDS = frozenset({"read", "search", "think"})
_AUTO_EDIT_TOOL_KINDS = frozenset({"read", "search", "think", "edit", "write", "move"})
_MUTATING_TOOL_KINDS = frozenset({"edit", "write", "delete", "move", "execute"})


def _classify_permission_kind(req: PermissionRequest) -> str:
    """Normalizes ACP tool kind, falling back to tool title heuristics when kind is generic."""
    kind = (req.kind or "").strip().lower()
    if kind and kind != "other":
        return kind
    title = (req.title or "").strip().lower()
    if any(tok in title for tok in ("delete", "remove", "rm ", "rmdir")):
        return "delete"
    if any(tok in title for tok in ("run ", "run_", "exec", "shell", "command", "terminal", "bash", "powershell")):
        return "execute"
    if any(tok in title for tok in ("edit", "write", "replace", "patch", "modify", "create file", "update file")):
        return "edit"
    if any(tok in title for tok in ("read", "view", "list", "search", "grep", "find", "glob")):
        return "read"
    return kind or "other"


def _is_brain_markdown_path(raw_summary: str) -> bool:
    """Returns True only when raw_summary points to a .md file inside Antigravity's brain dir."""
    cleaned = (raw_summary or "").strip().strip('"').strip("'")
    if not cleaned:
        return False
    candidate_str = cleaned.split(",")[0].strip().strip('"').strip("'")
    if not candidate_str:
        return False
    try:
        candidate = Path(candidate_str).expanduser()
        if candidate.suffix.lower() != ".md":
            return False
        brain_root = get_brain_artifacts_dir().resolve()
        resolved_candidate = candidate.resolve()
        resolved_candidate.relative_to(brain_root)
        return True
    except (OSError, ValueError):
        return False


def evaluate_permission_policy(
    approval_mode: str,
    req: PermissionRequest,
) -> PermissionDecision | None:
    """Evaluates Telegravity's `approval_mode` for an ACP `session/request_permission`.

    Returns a `PermissionDecision` when the configured mode resolves the request automatically,
    or `None` when interactive Telegram confirmation is required.
    """
    mode = (approval_mode or "default").strip().lower()
    if mode == "yolo":
        allow_id = pick_auto_allow_option(req.options)
        return PermissionDecision(option_id=allow_id) if allow_id else None

    tool_kind = _classify_permission_kind(req)

    if mode == "auto_edit":
        if tool_kind in _AUTO_EDIT_TOOL_KINDS:
            allow_id = pick_auto_allow_option(req.options)
            return PermissionDecision(option_id=allow_id) if allow_id else None
        return None

    if mode == "plan":
        if tool_kind in _READ_ONLY_TOOL_KINDS:
            allow_id = pick_auto_allow_option(req.options)
            return PermissionDecision(option_id=allow_id) if allow_id else None
        if tool_kind in {"edit", "write"} and _is_brain_markdown_path(req.summary):
            allow_id = pick_auto_allow_option(req.options)
            return PermissionDecision(option_id=allow_id) if allow_id else None
        if tool_kind in _MUTATING_TOOL_KINDS:
            reject_id = pick_reject_option(req.options)
            return PermissionDecision(option_id=reject_id) if reject_id else PermissionDecision(cancelled=True)
        return None

    # "default" -> always prompt interactively
    return None


class AcpTurnAccumulator:
    """Accumulates ACP `session/update` notifications for one prompt turn into StreamProgress."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        model: str | None = None,
    ) -> None:
        self.progress = StreamProgress(session_id=session_id, model=model)
        self.usage: dict[str, Any] = {}
        self.error_message: str | None = None
        self._chunks: list[str] = []

    def _upsert_tool(self, tool_id: str, tool_name: str, summary: str, status: str) -> None:
        for tool in reversed(self.progress.tools):
            if tool.tool_id == tool_id:
                if tool_name and tool.tool_name in {"tool", ""}:
                    tool.tool_name = tool_name
                if summary and not tool.summary:
                    tool.summary = summary
                tool.status = status
                return
        self.progress.tools.append(
            ToolEvent(tool_id=tool_id, tool_name=tool_name or "tool", summary=summary, status=status)
        )

    def feed_update(self, params: dict[str, Any]) -> bool:
        """Consumes one `session/update` params dict. Returns True if visible progress changed."""
        update = params.get("update") if isinstance(params.get("update"), dict) else params
        kind = str(update.get("sessionUpdate") or update.get("type") or "").strip().lower()

        if kind in {"agent_message_chunk", "agent_message"}:
            chunk = _extract_acp_chunk_text(update.get("content"))
            if not chunk and isinstance(update.get("text"), str):
                chunk = update["text"]
            if not chunk:
                return False
            self._chunks.append(chunk)
            self.progress.text = "".join(self._chunks)
            return True

        if kind in {"tool_call", "tool_call_update"}:
            t_id = str(
                update.get("toolCallId")
                or update.get("id")
                or f"tool_{len(self.progress.tools) + 1}"
            )
            t_name = str(
                update.get("title")
                or update.get("name")
                or update.get("kind")
                or "tool"
            ).strip()
            raw_in = (
                update.get("rawInput")
                or update.get("input")
                or update.get("parameters")
                or update.get("args")
            )
            summary = summarize_tool_parameters(raw_in)
            raw_status = str(update.get("status") or "in_progress").strip().lower()
            if raw_status in {"failed", "error", "cancelled", "canceled", "rejected"}:
                status = "error"
            elif raw_status in {"completed", "done", "success", "succeeded"}:
                status = "success"
            else:
                status = "running"
            self._upsert_tool(t_id, t_name, summary, status)
            return True

        if kind == "usage_update":
            usage = update.get("usage") if isinstance(update.get("usage"), dict) else update
            if isinstance(usage, dict):
                self.usage = dict(usage)
            return False

        return False

    def final_text(self) -> str:
        return "".join(self._chunks).strip()


@dataclass
class _ActiveTurn:
    session_key: str
    session_id: str
    accumulator: AcpTurnAccumulator
    on_progress: ProgressCallback | None
    on_permission_request: PermissionCallback | None
    permission_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    prompt_future: asyncio.Future[Any] | None = None
    cancelled: bool = False


class _AcpWorker:
    """Manages one persistent `agy acp --stdio` child process and JSON-RPC 2.0 multiplexing."""

    def __init__(
        self,
        *,
        worker_key: str,
        argv: list[str],
        cwd: Path,
        env: dict[str, str],
        sandbox: bool,
        allow_computer_access: bool = True,
    ) -> None:
        self.worker_key = worker_key
        self._argv = argv
        self.cwd = cwd
        self._env = env
        self.sandbox = sandbox
        self.allow_computer_access = allow_computer_access

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._active_turns: dict[str, _ActiveTurn] = {}  # session_id -> _ActiveTurn
        self._session_meta: dict[str, dict[str, Any]] = {}  # session_id -> last new/resume response
        self._session_cwds: dict[str, str] = {}  # session_id -> resolved cwd passed to ACP
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self.initialized = False
        self.capabilities: dict[str, Any] = {}
        self.last_used_at = time.monotonic()

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None and self.initialized

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def active_turn_count(self) -> int:
        return len(self._active_turns)

    @property
    def loaded_session_count(self) -> int:
        return len(self._session_meta)

    def info(self) -> AcpWorkerInfo:
        return AcpWorkerInfo(
            worker_key=self.worker_key,
            pid=self.pid,
            sandbox=self.sandbox,
            cwd=str(self.cwd),
            active_turns=len(self._active_turns),
            loaded_sessions=len(self._session_meta),
            idle_seconds=max(0.0, time.monotonic() - self.last_used_at),
        )

    def recent_stderr(self) -> str:
        return "\n".join(self._stderr_tail).strip()

    def supports_audio_prompt(self) -> bool:
        prompt_caps = self.capabilities.get("promptCapabilities")
        return isinstance(prompt_caps, dict) and bool(prompt_caps.get("audio"))

    async def ensure_started(self) -> None:
        if self.is_alive:
            return
        async with self._start_lock:
            if self.is_alive:
                return
            await self._stop_process_only()
            self.cwd.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Starting ACP worker %s (sandbox=%s, cwd=%s): %s",
                self.worker_key,
                self.sandbox,
                self.cwd,
                " ".join(self._argv),
            )
            self._proc = await asyncio.create_subprocess_exec(
                *self._argv,
                cwd=str(self.cwd),
                env=self._env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=SUBPROCESS_STREAM_LIMIT,
            )
            self._stderr_tail.clear()
            self._session_meta.clear()
            self._session_cwds.clear()
            self._reader_task = asyncio.create_task(self._read_loop())
            self._stderr_task = asyncio.create_task(self._stderr_loop())

            try:
                init_res = await self.request(
                    "initialize",
                    {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": False, "writeTextFile": False},
                            "terminal": False,
                        },
                        "clientInfo": {"name": "telegravity", "version": "3.0.0"},
                    },
                    timeout=30.0,
                )
            except Exception:
                await self.shutdown()
                raise

            if isinstance(init_res, dict):
                self.capabilities = init_res.get("agentCapabilities") or {}
            self.initialized = True
            self.last_used_at = time.monotonic()
            logger.info("ACP worker %s initialized (pid=%s)", self.worker_key, self.pid)

    async def _send_json(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise RuntimeError(f"ACP worker {self.worker_key} is not running.")
        line = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            proc.stdin.write(line)
            await proc.stdin.drain()

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = 60.0,
        register_future: Callable[[asyncio.Future[Any]], None] | None = None,
    ) -> Any:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        if register_future is not None:
            register_future(fut)
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        try:
            await self._send_json(payload)
            if timeout is not None:
                return await asyncio.wait_for(fut, timeout=timeout)
            return await fut
        finally:
            self._pending.pop(req_id, None)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send_json(payload)

    async def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("ACP worker %s non-JSON stdout: %s", self.worker_key, line[:200])
                    continue
                if not isinstance(msg, dict):
                    continue
                await self._dispatch_message(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("ACP worker %s read loop error: %s", self.worker_key, exc)
        finally:
            self.initialized = False
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
            stderr_hint = self.recent_stderr()
            err = RuntimeError(
                f"ACP worker {self.worker_key} closed unexpectedly"
                + (f": {stderr_hint[-400:]}" if stderr_hint else ".")
            )
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(err)
            self._pending.clear()

    async def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                raw = await proc.stderr.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if line:
                    self._stderr_tail.append(line)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _dispatch_message(self, msg: dict[str, Any]) -> None:
        has_id = "id" in msg and msg["id"] is not None
        method = msg.get("method")

        # 1. Server-to-client JSON-RPC request (e.g. session/request_permission)
        if has_id and isinstance(method, str):
            req_id = msg["id"]
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            task = asyncio.create_task(self._handle_server_request(req_id, method, params))
            sid = str(params.get("sessionId") or params.get("session_id") or "")
            turn = self._active_turns.get(sid)
            if turn is not None:
                turn.permission_tasks.add(task)
                task.add_done_callback(turn.permission_tasks.discard)
            return

        # 2. Response to one of our pending client requests
        if has_id:
            req_id = msg["id"]
            fut = self._pending.get(req_id)
            if fut is None or fut.done():
                return
            if "error" in msg and isinstance(msg["error"], dict):
                err = msg["error"]
                fut.set_exception(
                    AcpRpcError(
                        int(err.get("code", -32000)),
                        str(err.get("message", "Unknown ACP error")),
                        err.get("data"),
                    )
                )
            else:
                fut.set_result(msg.get("result"))
            return

        # 3. Server-to-client notification (e.g. session/update)
        if isinstance(method, str):
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            if method == "session/update":
                sid = str(params.get("sessionId") or params.get("session_id") or "")
                self._sync_session_meta_from_update(sid, params)
                turn = self._active_turns.get(sid)
                if turn is not None:
                    changed = turn.accumulator.feed_update(params)
                    if changed and turn.on_progress is not None:
                        try:
                            await turn.on_progress(turn.accumulator.progress)
                        except Exception as cb_exc:
                            logger.debug("ACP progress callback error: %s", cb_exc)

    def _sync_session_meta_from_update(self, session_id: str, params: dict[str, Any]) -> None:
        if not session_id:
            return
        meta = self._session_meta.get(session_id)
        if not isinstance(meta, dict):
            return
        update = params.get("update") if isinstance(params.get("update"), dict) else params
        kind = str(update.get("sessionUpdate") or update.get("type") or "").strip().lower()
        if kind == "current_mode_update":
            new_mode = update.get("currentModeId") or update.get("modeId")
            if isinstance(new_mode, str) and new_mode.strip():
                modes_obj = meta.get("modes")
                if isinstance(modes_obj, dict):
                    modes_obj["currentModeId"] = new_mode.strip()
        elif kind == "config_option_update":
            new_options = update.get("configOptions")
            if isinstance(new_options, list):
                meta["configOptions"] = new_options

    async def _handle_server_request(
        self,
        req_id: Any,
        method: str,
        params: dict[str, Any],
    ) -> None:
        if method == "session/request_permission":
            sid = str(params.get("sessionId") or params.get("session_id") or "")
            turn = self._active_turns.get(sid)
            req_obj = parse_permission_request(
                turn.session_key if turn is not None else sid,
                params,
            )
            decision = PermissionDecision(cancelled=True)
            if turn is not None and not turn.cancelled:
                if turn.on_permission_request is not None:
                    try:
                        decision = await turn.on_permission_request(req_obj)
                    except asyncio.CancelledError:
                        decision = PermissionDecision(cancelled=True)
                    except Exception as exc:
                        logger.warning("Permission callback failed: %s", exc)
                        reject_id = pick_reject_option(req_obj.options)
                        decision = (
                            PermissionDecision(option_id=reject_id)
                            if reject_id
                            else PermissionDecision(cancelled=True)
                        )
                else:
                    reject_id = pick_reject_option(req_obj.options)
                    decision = (
                        PermissionDecision(option_id=reject_id)
                        if reject_id
                        else PermissionDecision(cancelled=True)
                    )

            with contextlib.suppress(Exception):
                await self._send_json(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": format_permission_response_result(decision),
                    }
                )
            return

        with contextlib.suppress(Exception):
            await self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not supported by Telegram ACP client: {method}",
                    },
                }
            )

    async def _ensure_session(
        self,
        cwd: Path,
        session_id: str | None,
    ) -> tuple[str, dict[str, Any]]:
        cwd_str = str(cwd.resolve())
        if (
            session_id
            and session_id in self._session_meta
            and self._session_cwds.get(session_id) == cwd_str
        ):
            return session_id, self._session_meta[session_id]

        if session_id:
            for method_name in ("session/resume", "session/load"):
                try:
                    res = await self.request(
                        method_name,
                        {"sessionId": session_id, "cwd": cwd_str, "mcpServers": []},
                        timeout=45.0,
                    )
                    meta = res if isinstance(res, dict) else {}
                    resolved_sid = str(meta.get("sessionId") or session_id)
                    self._session_meta[resolved_sid] = meta
                    self._session_cwds[resolved_sid] = cwd_str
                    return resolved_sid, meta
                except AcpRpcError as exc:
                    logger.debug(
                        "ACP %s failed for session %s (%s); trying fallback",
                        method_name,
                        session_id,
                        exc,
                    )

        res = await self.request(
            "session/new",
            {"cwd": cwd_str, "mcpServers": []},
            timeout=45.0,
        )
        if not isinstance(res, dict) or not res.get("sessionId"):
            raise RuntimeError(f"ACP session/new did not return a sessionId: {res!r}")
        new_sid = str(res["sessionId"])
        self._session_meta[new_sid] = res
        self._session_cwds[new_sid] = cwd_str
        return new_sid, res

    async def _apply_session_preferences(
        self,
        session_id: str,
        meta: dict[str, Any],
        *,
        model: str | None,
        effort: str | None,
        approval_mode: str,
    ) -> str | None:
        config_options = meta.get("configOptions")
        handled_model = False
        handled_mode = False
        active_model: str | None = model

        if isinstance(config_options, list):
            for opt in config_options:
                if not isinstance(opt, dict):
                    continue
                cfg_id = str(opt.get("id") or "").strip()
                category = str(opt.get("category") or "").strip().lower()
                current_val = str(opt.get("currentValue") or "").strip()
                if not cfg_id:
                    continue

                if model and (category == "model" or cfg_id.lower() == "model"):
                    if current_val != model:
                        try:
                            await self.request(
                                "session/set_config_option",
                                {"sessionId": session_id, "configId": cfg_id, "value": model},
                                timeout=15.0,
                            )
                            opt["currentValue"] = model
                        except AcpRpcError as exc:
                            logger.warning(
                                "ACP failed to set model=%r on session %s: %s",
                                model,
                                session_id,
                                exc,
                            )
                            active_model = current_val or None
                    handled_model = True
                elif effort and (
                    category in {"thought_level", "reasoning_effort", "effort"}
                    or cfg_id.lower() in {"effort", "thought_level", "reasoning_effort"}
                ):
                    if current_val.lower() != effort.lower():
                        try:
                            await self.request(
                                "session/set_config_option",
                                {"sessionId": session_id, "configId": cfg_id, "value": effort},
                                timeout=15.0,
                            )
                            opt["currentValue"] = effort
                        except AcpRpcError as exc:
                            logger.warning(
                                "ACP failed to set effort=%r on session %s: %s",
                                effort,
                                session_id,
                                exc,
                            )
                elif approval_mode and (category == "mode" or cfg_id.lower() == "mode"):
                    target_mode = _map_approval_to_acp_mode(approval_mode, opt.get("options"))
                    if target_mode and current_val != target_mode:
                        try:
                            await self.request(
                                "session/set_config_option",
                                {"sessionId": session_id, "configId": cfg_id, "value": target_mode},
                                timeout=15.0,
                            )
                            opt["currentValue"] = target_mode
                        except AcpRpcError as exc:
                            logger.warning(
                                "ACP failed to set mode=%r on session %s: %s",
                                target_mode,
                                session_id,
                                exc,
                            )
                    handled_mode = True

        if not handled_mode and approval_mode:
            modes_obj = meta.get("modes") if isinstance(meta.get("modes"), dict) else {}
            available_modes = modes_obj.get("availableModes")
            current_mode = str(modes_obj.get("currentModeId") or "")
            target_mode = _map_approval_to_acp_mode(approval_mode, available_modes)
            if target_mode and target_mode != current_mode:
                try:
                    await self.request(
                        "session/set_mode",
                        {"sessionId": session_id, "modeId": target_mode},
                        timeout=15.0,
                    )
                    modes_obj["currentModeId"] = target_mode
                except AcpRpcError as exc:
                    logger.warning(
                        "ACP failed to set_mode=%r on session %s: %s",
                        target_mode,
                        session_id,
                        exc,
                    )

        if not handled_model and model:
            models_obj = meta.get("models") if isinstance(meta.get("models"), dict) else {}
            current_model = str(models_obj.get("currentModelId") or "")
            if models_obj and current_model != model:
                try:
                    await self.request(
                        "session/set_model",
                        {"sessionId": session_id, "modelId": model},
                        timeout=15.0,
                    )
                    models_obj["currentModelId"] = model
                except AcpRpcError as exc:
                    logger.warning(
                        "ACP failed to set_model=%r on session %s: %s",
                        model,
                        session_id,
                        exc,
                    )
                    active_model = current_model or None

        return active_model

    async def run_prompt(
        self,
        *,
        session_key: str,
        prompt: str,
        cwd: Path,
        session_id: str | None,
        model: str | None,
        effort: str | None,
        approval_mode: str,
        timeout: int,
        on_progress: ProgressCallback | None,
        on_permission_request: PermissionCallback | None,
        audio_attachments: Sequence[AudioAttachment] = (),
    ) -> GeminiResult:
        started = time.monotonic()
        await self.ensure_started()

        use_inline_audio = bool(audio_attachments) and self.supports_audio_prompt()
        if audio_attachments and not use_inline_audio:
            has_disk_fallback = any(att.file_path is not None for att in audio_attachments)
            if not has_disk_fallback:
                duration = max(0.0, time.monotonic() - started)
                return GeminiResult(
                    text="",
                    session_id=session_id,
                    model=model,
                    exit_code=1,
                    duration_seconds=duration,
                    error_message=(
                        "Inline audio prompts are not supported by this ACP backend in chat-only mode."
                    ),
                )

        resolved_sid, meta = await self._ensure_session(cwd, session_id)
        effective_model = await self._apply_session_preferences(
            resolved_sid,
            meta,
            model=model,
            effort=effort,
            approval_mode=approval_mode,
        )

        prompt_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        sent_inline_audio = False
        if use_inline_audio:
            for att in audio_attachments:
                if att.data_b64:
                    prompt_blocks.append(
                        {
                            "type": "audio",
                            "data": att.data_b64,
                            "mimeType": att.mime_type,
                        }
                    )
                    sent_inline_audio = True

        acc = AcpTurnAccumulator(session_id=resolved_sid, model=effective_model)
        turn = _ActiveTurn(
            session_key=session_key,
            session_id=resolved_sid,
            accumulator=acc,
            on_progress=on_progress,
            on_permission_request=on_permission_request,
        )
        self._active_turns[resolved_sid] = turn
        self.last_used_at = time.monotonic()

        timed_out = False
        error_msg: str | None = None
        stop_reason = ""
        exit_code = 0

        def _bind_prompt_future(fut: asyncio.Future[Any]) -> None:
            turn.prompt_future = fut

        try:
            try:
                res = await self.request(
                    "session/prompt",
                    {
                        "sessionId": resolved_sid,
                        "prompt": prompt_blocks,
                    },
                    timeout=float(timeout),
                    register_future=_bind_prompt_future,
                )
            except AcpRpcError as exc:
                has_disk_fallback = any(att.file_path is not None for att in audio_attachments)
                if sent_inline_audio and has_disk_fallback and not turn.cancelled:
                    logger.warning(
                        "ACP rejected inline audio prompt (%s); retrying with disk file path fallback.",
                        exc.rpc_message,
                    )
                    res = await self.request(
                        "session/prompt",
                        {
                            "sessionId": resolved_sid,
                            "prompt": [{"type": "text", "text": prompt}],
                        },
                        timeout=float(timeout),
                        register_future=_bind_prompt_future,
                    )
                else:
                    raise
            if isinstance(res, dict):
                stop_reason = str(res.get("stopReason") or "")
                if isinstance(res.get("usage"), dict) and not acc.usage:
                    acc.usage = res["usage"]
        except asyncio.CancelledError:
            turn.cancelled = True
            stop_reason = "cancelled"
        except asyncio.TimeoutError:
            timed_out = True
            turn.cancelled = True
            with contextlib.suppress(Exception):
                await self.notify("session/cancel", {"sessionId": resolved_sid})
        except AcpRpcError as exc:
            exit_code = 1
            error_msg = exc.rpc_message
        except Exception as exc:
            exit_code = 1
            error_msg = str(exc)
        finally:
            self._active_turns.pop(resolved_sid, None)
            for ptask in list(turn.permission_tasks):
                if not ptask.done():
                    ptask.cancel()
            self.last_used_at = time.monotonic()

        cancelled = turn.cancelled and not timed_out
        if stop_reason.lower() in {"cancelled", "canceled"} and not timed_out:
            cancelled = True

        duration = max(0.0, time.monotonic() - started)
        return GeminiResult(
            text=acc.final_text(),
            session_id=resolved_sid,
            model=acc.progress.model or model,
            exit_code=exit_code,
            duration_seconds=duration,
            tools=list(acc.progress.tools),
            usage=acc.usage,
            stderr=self.recent_stderr() if exit_code != 0 else "",
            cancelled=cancelled,
            timed_out=timed_out,
            error_message=error_msg or acc.error_message,
        )

    async def cancel_session(
        self,
        session_id: str,
        *,
        grace_seconds: float = CANCEL_GRACE_SECONDS,
    ) -> bool:
        turn = self._active_turns.get(session_id)
        if turn is None:
            return False
        turn.cancelled = True
        for ptask in list(turn.permission_tasks):
            if not ptask.done():
                ptask.cancel()
        with contextlib.suppress(Exception):
            await self.notify("session/cancel", {"sessionId": session_id})

        prompt_fut = turn.prompt_future
        if prompt_fut is not None and not prompt_fut.done():
            if grace_seconds > 0:
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(asyncio.shield(prompt_fut), timeout=grace_seconds)
            if not prompt_fut.done():
                logger.warning(
                    "ACP session %s did not acknowledge session/cancel within %.1fs; force-cancelling turn.",
                    session_id,
                    grace_seconds,
                )
                prompt_fut.cancel()
                if self.active_turn_count <= 1:
                    # Worker may be wedged on an unacknowledged turn -> reset it cleanly
                    await self.shutdown()
        return True

    async def _stop_process_only(self) -> None:
        self.initialized = False
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._reader_task = None
        self._stderr_task = None
        if self._proc is not None:
            if self._proc.stdin is not None:
                with contextlib.suppress(Exception):
                    self._proc.stdin.close()
            await _terminate_process_tree(self._proc)
            self._proc = None

    async def shutdown(self) -> None:
        for sid in list(self._active_turns.keys()):
            turn = self._active_turns.get(sid)
            if turn is not None:
                turn.cancelled = True
                for ptask in list(turn.permission_tasks):
                    if not ptask.done():
                        ptask.cancel()
                if turn.prompt_future is not None and not turn.prompt_future.done():
                    turn.prompt_future.cancel()
            with contextlib.suppress(Exception):
                await self.notify("session/cancel", {"sessionId": sid})
        await self._stop_process_only()
        self._session_meta.clear()
        self._session_cwds.clear()


def _map_approval_to_acp_mode(approval_mode: str, available: Any) -> str | None:
    """Maps Telegravity approval_mode to an ACP mode ID if the server advertises a match."""
    if not isinstance(available, list) or not available:
        return None
    candidates: list[str] = []
    for item in available:
        if isinstance(item, dict):
            mid = item.get("id") or item.get("value")
            if isinstance(mid, str) and mid.strip():
                candidates.append(mid.strip())
        elif isinstance(item, str) and item.strip():
            candidates.append(item.strip())
    if not candidates:
        return None

    low_map = {c.lower(): c for c in candidates}
    if approval_mode == "yolo":
        for alias in ("yolo", "bypass", "bypass-permissions", "bypasspermissions", "auto", "auto-approve", "full-auto"):
            if alias in low_map:
                return low_map[alias]
    elif approval_mode == "plan":
        for alias in ("plan", "architect", "read-only", "readonly"):
            if alias in low_map:
                return low_map[alias]
    elif approval_mode == "auto_edit":
        for alias in ("accept-edits", "auto_edit", "auto-edit", "acceptedits"):
            if alias in low_map:
                return low_map[alias]
    elif approval_mode == "default":
        for alias in ("ask", "default", "request-review", "code"):
            if alias in low_map:
                return low_map[alias]
    return None


class AcpRunner:
    """Unified Antigravity ACP (`agy acp --stdio`) runner with interactive permission callbacks."""

    def __init__(
        self,
        cli_path: str = "agy",
        default_timeout: int = 1200,
        gemini_api_key: str | None = None,
    ) -> None:
        self._cli_path = cli_path
        self._default_timeout = default_timeout
        self._gemini_api_key = gemini_api_key
        self._workers: dict[str, _AcpWorker] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._active_keys: dict[str, tuple[_AcpWorker, str]] = {}  # session_key -> (worker, acp_sid)
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}

    @property
    def backend(self) -> str:
        return "agy"

    @property
    def display_name(self) -> str:
        return "Antigravity ACP (agy acp)"

    def _get_lock(self, session_key: str) -> asyncio.Lock:
        lock = self._locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_key] = lock
        return lock

    def is_running(self, session_key: str | int) -> bool:
        key = str(session_key)
        entry = self._active_keys.get(key)
        if entry is None:
            return False
        worker, _ = entry
        if worker._proc is not None and worker._proc.returncode is not None and key not in self._active_tasks:
            self._active_keys.pop(key, None)
            return False
        return True

    def is_chat_running(self, chat_id: int) -> bool:
        """Returns True if any topic or turn in the given chat currently has an active task."""
        prefix = f"{int(chat_id)}:"
        for key in list(self._active_keys.keys()):
            if key.startswith(prefix) and self.is_running(key):
                return True
        for wkey in (f"chat:{int(chat_id)}", f"admin:{int(chat_id)}"):
            worker = self._workers.get(wkey)
            if worker is not None and worker.active_turn_count > 0:
                return True
        return False

    def cleanup_lock(self, session_key: str | int) -> None:
        key = str(session_key)
        lock = self._locks.get(key)
        if lock is not None and not lock.locked():
            self._locks.pop(key, None)

    def running_count(self) -> int:
        return len(self._active_keys)

    def worker_count(self) -> int:
        return sum(1 for w in self._workers.values() if w.is_alive)

    def list_workers(self) -> list[AcpWorkerInfo]:
        return [w.info() for w in self._workers.values() if w.is_alive]

    @staticmethod
    def resolve_worker_key(
        *,
        chat_id: int | str | None = None,
        session_key: str | int | None = None,
        workspace_root: Path | None = None,
        unrestricted: bool = False,
        allow_computer_access: bool = True,
    ) -> str:
        cid: str | None = None
        if chat_id is not None and str(chat_id).strip():
            cid = str(chat_id).strip()
        elif session_key is not None and str(session_key).strip():
            cid = str(session_key).strip().split(":", 1)[0]

        if cid is not None:
            return f"admin:{cid}" if unrestricted else f"chat:{cid}"

        if unrestricted:
            return "admin_unrestricted"
        if not allow_computer_access:
            return "chat_only"
        resolved = workspace_root.resolve() if workspace_root is not None else Path.cwd().resolve()
        return f"sandbox:{resolved}"

    def get_worker_info(self, worker_key: str) -> AcpWorkerInfo | None:
        worker = self._workers.get(worker_key)
        if worker is None or not worker.is_alive:
            return None
        return worker.info()

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["NO_COLOR"] = "1"
        env["FORCE_COLOR"] = "0"
        env.setdefault("PYTHONIOENCODING", "utf-8")
        if self._gemini_api_key and not env.get("GEMINI_API_KEY"):
            env["GEMINI_API_KEY"] = self._gemini_api_key

        existing_path = env.get("PATH", "")
        existing_parts = [p.lower() for p in existing_path.split(os.pathsep) if p]
        extra_dirs: list[str] = []
        for directory in _candidate_bin_dirs():
            if directory.is_dir():
                dir_str = str(directory)
                if dir_str.lower() not in existing_parts:
                    extra_dirs.append(dir_str)
                    existing_parts.append(dir_str.lower())
        if extra_dirs:
            env["PATH"] = (
                os.pathsep.join([*extra_dirs, existing_path])
                if existing_path
                else os.pathsep.join(extra_dirs)
            )
        return env

    def _get_or_create_worker(
        self,
        *,
        workspace_root: Path,
        unrestricted: bool,
        allow_computer_access: bool,
        chat_id: int | str | None = None,
        session_key: str | int | None = None,
    ) -> _AcpWorker:
        worker_cwd = workspace_root.resolve()
        sandbox = not unrestricted
        worker_key = self.resolve_worker_key(
            chat_id=chat_id,
            session_key=session_key,
            workspace_root=worker_cwd,
            unrestricted=unrestricted,
            allow_computer_access=allow_computer_access,
        )

        worker = self._workers.get(worker_key)
        if worker is not None:
            return worker

        prefix = resolve_agy_executable(self._cli_path)
        argv = [*prefix, "acp", "--stdio"]
        if sandbox:
            argv.append("--sandbox")
        if not allow_computer_access and not unrestricted:
            argv.append("--include-default-customizations=false")

        worker = _AcpWorker(
            worker_key=worker_key,
            argv=argv,
            cwd=worker_cwd,
            env=self._build_env(),
            sandbox=sandbox,
            allow_computer_access=allow_computer_access,
        )
        self._workers[worker_key] = worker
        return worker

    async def _ensure_worker_for_profile(
        self,
        *,
        workspace_root: Path,
        unrestricted: bool,
        allow_computer_access: bool,
        chat_id: int | str | None = None,
        session_key: str | int | None = None,
    ) -> _AcpWorker:
        """Returns a worker matching the current chat profile, restarting it if cwd/sandbox/access changed."""
        worker_cwd = workspace_root.resolve()
        sandbox = not unrestricted
        worker_key = self.resolve_worker_key(
            chat_id=chat_id,
            session_key=session_key,
            workspace_root=worker_cwd,
            unrestricted=unrestricted,
            allow_computer_access=allow_computer_access,
        )
        existing = self._workers.get(worker_key)
        if existing is not None and (
            existing.cwd != worker_cwd
            or existing.sandbox != sandbox
            or existing.allow_computer_access != allow_computer_access
        ):
            if existing.active_turn_count == 0:
                logger.info(
                    "ACP worker %s profile changed (cwd=%s->%s, access=%s->%s); restarting worker.",
                    worker_key,
                    existing.cwd,
                    worker_cwd,
                    existing.allow_computer_access,
                    allow_computer_access,
                )
                await existing.shutdown()
                self._workers.pop(worker_key, None)
        return self._get_or_create_worker(
            workspace_root=worker_cwd,
            unrestricted=unrestricted,
            allow_computer_access=allow_computer_access,
            chat_id=chat_id,
            session_key=session_key,
        )

    async def run(
        self,
        session_key: str | int,
        prompt: str,
        cwd: Path,
        *,
        session_id: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        approval_mode: str = "default",
        allow_computer_access: bool = True,
        workspace_root: Path | None = None,
        unrestricted: bool = False,
        timeout: int | None = None,
        on_progress: ProgressCallback | None = None,
        on_permission_request: PermissionCallback | None = None,
        audio_attachments: Sequence[AudioAttachment] = (),
    ) -> GeminiResult:
        key = str(session_key)
        lock = self._get_lock(key)
        if lock.locked():
            raise RuntimeError(f"A {self.display_name} task is already running in this chat.")

        async with lock:
            effective_timeout = timeout or self._default_timeout
            root = workspace_root or cwd
            worker = await self._ensure_worker_for_profile(
                workspace_root=root,
                unrestricted=unrestricted,
                allow_computer_access=allow_computer_access,
                session_key=key,
            )

            self._active_keys[key] = (worker, session_id or "")
            with contextlib.suppress(RuntimeError):
                cur_task = asyncio.current_task()
                if cur_task is not None:
                    self._active_tasks[key] = cur_task

            async def _tracked_progress(prog: StreamProgress) -> None:
                if prog.session_id:
                    self._active_keys[key] = (worker, prog.session_id)
                if on_progress is not None:
                    await on_progress(prog)

            effective_mode = "plan" if (not allow_computer_access and not unrestricted) else approval_mode

            async def _tracked_permission(req: PermissionRequest) -> PermissionDecision:
                if req.session_id:
                    self._active_keys[key] = (worker, req.session_id)
                if not allow_computer_access and not unrestricted:
                    # Chat-only groups strictly reject every tool invocation
                    reject_id = pick_reject_option(req.options)
                    return (
                        PermissionDecision(option_id=reject_id)
                        if reject_id
                        else PermissionDecision(cancelled=True)
                    )
                policy_decision = evaluate_permission_policy(effective_mode, req)
                if policy_decision is not None:
                    logger.debug(
                        "ACP permission auto-resolved by mode=%s for tool=%r kind=%r -> %s",
                        effective_mode,
                        req.title,
                        req.kind,
                        policy_decision,
                    )
                    return policy_decision
                if on_permission_request is not None:
                    return await on_permission_request(req)
                reject_id = pick_reject_option(req.options)
                return (
                    PermissionDecision(option_id=reject_id)
                    if reject_id
                    else PermissionDecision(cancelled=True)
                )

            try:
                return await worker.run_prompt(
                    session_key=key,
                    prompt=prompt,
                    cwd=cwd,
                    session_id=session_id,
                    model=model,
                    effort=effort,
                    approval_mode=effective_mode,
                    timeout=effective_timeout,
                    on_progress=_tracked_progress,
                    on_permission_request=_tracked_permission,
                    audio_attachments=audio_attachments,
                )
            finally:
                self._active_keys.pop(key, None)
                self._active_tasks.pop(key, None)

    async def cancel(
        self,
        session_key: str | int,
        *,
        grace_seconds: float = CANCEL_GRACE_SECONDS,
    ) -> bool:
        key = str(session_key)
        entry = self._active_keys.get(key)
        if entry is None:
            return False
        worker, sid = entry
        cancelled = False
        if sid:
            cancelled = await worker.cancel_session(sid, grace_seconds=grace_seconds)
        if not cancelled:
            for active_sid, turn in list(worker._active_turns.items()):
                if turn.session_key == key:
                    cancelled = await worker.cancel_session(active_sid, grace_seconds=grace_seconds)
                    if cancelled:
                        break
        if not cancelled:
            # Startup/session-load hang before _active_turns was populated -> cancel task directly
            task = self._active_tasks.get(key)
            if task is not None and not task.done():
                task.cancel()
                cancelled = True
        return cancelled

    async def cancel_all(self) -> None:
        for key in list(self._active_keys.keys()):
            await self.cancel(key, grace_seconds=1.0)

    async def stop_worker(self, worker_key: str) -> bool:
        """Cancels active turns and terminates one specific ACP worker process."""
        worker = self._workers.get(worker_key)
        if worker is None:
            return False
        for skey, (active_worker, _) in list(self._active_keys.items()):
            if active_worker is worker:
                task = self._active_tasks.pop(skey, None)
                if task is not None and not task.done():
                    task.cancel()
                self._active_keys.pop(skey, None)
        was_alive = worker.is_alive or worker._proc is not None
        await worker.shutdown()
        self._workers.pop(worker_key, None)
        return was_alive

    async def restart_worker(
        self,
        *,
        chat_id: int | str,
        workspace_root: Path,
        unrestricted: bool,
        allow_computer_access: bool,
    ) -> AcpWorkerInfo:
        """Stops any existing ACP worker for this chat and starts a fresh process."""
        worker_key = self.resolve_worker_key(chat_id=chat_id, unrestricted=unrestricted)
        await self.stop_worker(worker_key)
        worker = self._get_or_create_worker(
            chat_id=chat_id,
            workspace_root=workspace_root,
            unrestricted=unrestricted,
            allow_computer_access=allow_computer_access,
        )
        await worker.ensure_started()
        return worker.info()

    async def stop_idle_workers(self) -> int:
        """Terminates all ACP worker processes that have no active turns (frees RAM)."""
        stopped = 0
        for key, worker in list(self._workers.items()):
            if worker.active_turn_count == 0:
                was_alive = worker.is_alive or worker._proc is not None
                await worker.shutdown()
                self._workers.pop(key, None)
                if was_alive:
                    stopped += 1
        return stopped

    async def shutdown_all(self) -> int:
        """Cancels all active turns and shuts down every ACP worker process."""
        count = 0
        for key, worker in list(self._workers.items()):
            if worker.is_alive or worker._proc is not None:
                count += 1
            await worker.shutdown()
            self._workers.pop(key, None)
        self._active_keys.clear()
        self._active_tasks.clear()
        return count

    async def check_cli(self) -> tuple[bool, str]:
        """Checks whether Antigravity CLI (`agy`) is installed and reports its version."""
        try:
            prefix = resolve_agy_executable(self._cli_path)
        except FileNotFoundError as exc:
            return False, str(exc)

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *prefix,
                "--version",
                env=self._build_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
            out = (stdout or b"").decode("utf-8", errors="replace").strip()
            err = (stderr or b"").decode("utf-8", errors="replace").strip()
            if proc.returncode == 0:
                return True, out or "OK"
            return False, err or out or f"Exit code {proc.returncode}"
        except asyncio.TimeoutError:
            if proc is not None:
                await _terminate_process_tree(proc)
            return False, "Timed out checking Antigravity CLI version."
        except Exception as exc:
            if proc is not None and proc.returncode is None:
                await _terminate_process_tree(proc)
            return False, str(exc)

    async def get_account_usage(self) -> tuple[bool, list[QuotaGroup], str]:
        """Fetches account quota usage via `agy usage --json`."""
        try:
            prefix = resolve_agy_executable(self._cli_path)
        except FileNotFoundError as exc:
            return False, [], str(exc)

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *prefix,
                "usage",
                "--json",
                env=self._build_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
            out = (stdout or b"").decode("utf-8", errors="replace").strip()
            err = (stderr or b"").decode("utf-8", errors="replace").strip()
            if proc.returncode != 0:
                return False, [], err or out or f"Exit code {proc.returncode}"
            groups = parse_agy_usage_output(out)
            if not groups:
                return False, [], out or "No quota data available."
            return True, groups, ""
        except asyncio.TimeoutError:
            if proc is not None:
                await _terminate_process_tree(proc)
            return False, [], "Timed out fetching account usage."
        except Exception as exc:
            if proc is not None and proc.returncode is None:
                await _terminate_process_tree(proc)
            return False, [], str(exc)

    async def delete_session(self, session_id: str) -> tuple[bool, str]:
        """Deletes a saved Antigravity CLI conversation from disk."""
        sid = session_id.strip()
        if not _SAFE_SESSION_ID_PATTERN.match(sid):
            return False, "Invalid session_id format."

        try:
            prefix = resolve_agy_executable(self._cli_path)
        except FileNotFoundError as exc:
            return False, str(exc)

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *prefix,
                "conversations",
                "clean",
                "--yes",
                sid,
                env=self._build_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)
            out = (stdout or b"").decode("utf-8", errors="replace").strip()
            err = (stderr or b"").decode("utf-8", errors="replace").strip()
            if proc.returncode == 0:
                return True, out or "Session deleted."
            return False, err or out or f"Exit code {proc.returncode}"
        except asyncio.TimeoutError:
            if proc is not None:
                await _terminate_process_tree(proc)
            return False, "Timed out deleting session."
        except Exception as exc:
            if proc is not None and proc.returncode is None:
                await _terminate_process_tree(proc)
            return False, str(exc)
