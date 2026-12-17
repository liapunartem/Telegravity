from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_RESTART_DELAY_SECONDS = 10
MIN_RESTART_DELAY_SECONDS = 1
MAX_RESTART_DELAY_SECONDS = 300
RESTART_NOTICE_FILENAME = ".restart_notice.json"
RESTART_NOTICE_MAX_AGE_SECONDS = 600.0


@dataclass(frozen=True)
class RestartPlan:
    delay_seconds: int
    old_pid: int
    project_dir: Path
    launcher: str
    command: tuple[str, ...]


def parse_restart_delay(
    raw_args: str | None,
    *,
    default: int = DEFAULT_RESTART_DELAY_SECONDS,
) -> int | None:
    """Parses optional `/restart [seconds]` argument; returns None if invalid."""
    text = (raw_args or "").strip()
    if not text:
        return default
    parts = text.split()
    if len(parts) != 1:
        return None
    token = parts[0].strip().lower()
    if token.endswith("s"):
        token = token[:-1]
    if not token.isdigit():
        return None
    seconds = int(token)
    if seconds < MIN_RESTART_DELAY_SECONDS or seconds > MAX_RESTART_DELAY_SECONDS:
        return None
    return seconds


def _ps_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def build_windows_restart_script(
    *,
    project_dir: Path,
    python_exe: Path,
    main_py: Path,
    old_pid: int,
    delay_seconds: int,
) -> str:
    """Builds a PowerShell script that counts down, ensures the old bot is closed, and starts a new one."""
    delay = max(MIN_RESTART_DELAY_SECONDS, int(delay_seconds))
    pid = max(0, int(old_pid))
    return "\n".join(
        [
            "$ErrorActionPreference = 'Continue'",
            "try { $Host.UI.RawUI.WindowTitle = 'Telegravity Bot' } catch {}",
            f"$projectDir = {_ps_single_quote(str(project_dir))}",
            f"$pythonExe = {_ps_single_quote(str(python_exe))}",
            f"$mainPy = {_ps_single_quote(str(main_py))}",
            f"$oldPid = {pid}",
            f"$delay = {delay}",
            'Write-Host "=== Telegravity Restart ===" -ForegroundColor Cyan',
            'Write-Host "Project: $projectDir"',
            'for ($i = $delay; $i -gt 0; $i--) {',
            '    Write-Host "`rStarting new bot in $i s...   " -NoNewline -ForegroundColor Yellow',
            '    Start-Sleep -Seconds 1',
            '}',
            'Write-Host ""',
            'if ($oldPid -gt 0 -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {',
            '    Write-Host "Stopping previous bot process (PID $oldPid)..." -ForegroundColor Yellow',
            '    taskkill /PID $oldPid /T /F 2>$null | Out-Null',
            '    Start-Sleep -Seconds 2',
            '}',
            'Set-Location -LiteralPath $projectDir',
            'Write-Host "Launching Telegravity..." -ForegroundColor Green',
            '& $pythonExe $mainPy',
            '$exitCode = $LASTEXITCODE',
            'if ($exitCode -ne 0) {',
            '    Write-Host "Telegravity exited with code $exitCode." -ForegroundColor Red',
            '    Read-Host "Press Enter to close"',
            '}',
        ]
    )


def encode_powershell_command(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


def build_windows_terminal_command(
    *,
    project_dir: Path,
    script: str,
    wt_executable: str | None = None,
    powershell_executable: str = "powershell.exe",
) -> tuple[list[str], bool]:
    """Returns (argv, uses_windows_terminal) for launching the detached Windows restarter."""
    encoded = encode_powershell_command(script)
    if wt_executable:
        return (
            [
                wt_executable,
                "-w",
                "0",
                "new-tab",
                "-d",
                str(project_dir),
                "--title",
                "Telegravity Bot",
                powershell_executable,
                "-EncodedCommand",
                encoded,
            ],
            True,
        )
    return ([powershell_executable, "-EncodedCommand", encoded], False)


def build_posix_restart_command(
    *,
    project_dir: Path,
    python_exe: Path,
    main_py: Path,
    old_pid: int,
    delay_seconds: int,
) -> list[str]:
    delay = max(MIN_RESTART_DELAY_SECONDS, int(delay_seconds))
    pid = max(0, int(old_pid))
    q_dir = shlex.quote(str(project_dir))
    q_py = shlex.quote(str(python_exe))
    q_main = shlex.quote(str(main_py))
    shell_cmd = (
        f"sleep {delay}; "
        f"if [ {pid} -gt 0 ] && kill -0 {pid} 2>/dev/null; then "
        f"kill -TERM {pid} 2>/dev/null || true; sleep 2; "
        f"kill -KILL {pid} 2>/dev/null || true; sleep 1; "
        f"fi; "
        f"cd {q_dir} && exec {q_py} {q_main}"
    )
    return ["/bin/sh", "-c", shell_cmd]


def write_restart_notice(
    notice_path: Path,
    *,
    chat_id: int,
    old_pid: int,
    delay_seconds: int,
) -> None:
    payload = {
        "chat_id": int(chat_id),
        "old_pid": int(old_pid),
        "delay_seconds": int(delay_seconds),
        "requested_at": time.time(),
    }
    tmp_path = notice_path.with_suffix(notice_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(notice_path)


def consume_restart_notice(
    notice_path: Path,
    *,
    max_age_seconds: float = RESTART_NOTICE_MAX_AGE_SECONDS,
) -> dict[str, Any] | None:
    """Reads and deletes a pending restart notice; returns None if missing, invalid, or stale."""
    if not notice_path.exists():
        return None
    try:
        raw = notice_path.read_text(encoding="utf-8")
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            notice_path.unlink()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    chat_id = data.get("chat_id")
    requested_at = data.get("requested_at")
    if not isinstance(chat_id, int) or isinstance(chat_id, bool):
        return None
    if not isinstance(requested_at, (int, float)):
        return None
    age = time.time() - float(requested_at)
    if age < -60 or age > max_age_seconds:
        return None
    return data


def schedule_bot_restart(
    *,
    project_dir: Path,
    delay_seconds: int = DEFAULT_RESTART_DELAY_SECONDS,
    old_pid: int | None = None,
    python_exe: Path | None = None,
    main_py: Path | None = None,
    notice_path: Path | None = None,
    notify_chat_id: int | None = None,
) -> RestartPlan:
    """Spawns a detached terminal/process that restarts Telegravity after `delay_seconds`."""
    resolved_dir = project_dir.resolve()
    resolved_py = (python_exe or Path(sys.executable)).resolve()
    resolved_main = (main_py or (resolved_dir / "main.py")).resolve()
    pid = os.getpid() if old_pid is None else int(old_pid)
    delay = max(MIN_RESTART_DELAY_SECONDS, min(MAX_RESTART_DELAY_SECONDS, int(delay_seconds)))

    if notice_path is not None and notify_chat_id is not None:
        try:
            write_restart_notice(
                notice_path,
                chat_id=notify_chat_id,
                old_pid=pid,
                delay_seconds=delay,
            )
        except OSError as exc:
            logger.warning("Failed to write restart notice %s: %s", notice_path, exc)

    if sys.platform == "win32":
        script = build_windows_restart_script(
            project_dir=resolved_dir,
            python_exe=resolved_py,
            main_py=resolved_main,
            old_pid=pid,
            delay_seconds=delay,
        )
        wt_path = shutil.which("wt.exe") or shutil.which("wt")
        ps_path = shutil.which("powershell.exe") or "powershell.exe"
        cmd, uses_wt = build_windows_terminal_command(
            project_dir=resolved_dir,
            script=script,
            wt_executable=wt_path,
            powershell_executable=ps_path,
        )
        if uses_wt:
            subprocess.Popen(
                cmd,
                cwd=str(resolved_dir),
                close_fds=True,
            )
            launcher = "windows_terminal"
        else:
            creationflags = (
                getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            )
            subprocess.Popen(
                cmd,
                cwd=str(resolved_dir),
                creationflags=creationflags,
                close_fds=True,
            )
            launcher = "powershell_console"
    else:
        cmd = build_posix_restart_command(
            project_dir=resolved_dir,
            python_exe=resolved_py,
            main_py=resolved_main,
            old_pid=pid,
            delay_seconds=delay,
        )
        subprocess.Popen(
            cmd,
            cwd=str(resolved_dir),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        launcher = "posix_detached"

    logger.info(
        "Scheduled bot restart via %s (delay=%ds, old_pid=%d, project_dir=%s)",
        launcher,
        delay,
        pid,
        resolved_dir,
    )
    return RestartPlan(
        delay_seconds=delay,
        old_pid=pid,
        project_dir=resolved_dir,
        launcher=launcher,
        command=tuple(cmd),
    )
