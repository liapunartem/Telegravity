from __future__ import annotations

import asyncio
import base64
import contextlib
import html
import io
import locale
import logging
import os
import re
import secrets
import shutil
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from aiogram import Bot, F, Router
from aiogram.enums import ChatAction, ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Message,
)

from acp_runner import (
    AcpRunner,
    AudioAttachment,
    GeminiResult,
    MAX_INLINE_AUDIO_BYTES,
    PermissionDecision,
    PermissionRequest,
    QuotaGroup,
    StreamProgress,
    evaluate_permission_policy,
    get_brain_artifacts_dir,
    terminate_process_tree,
)
from admin_ui import (
    render_acp_permission_prompt,
    render_add_chat_step_chat_id,
    render_add_chat_step_mode,
    render_admin_dm_detail,
    render_admin_home,
    render_chat_detail,
    render_chats_list,
    render_model_picker,
    render_plan_approval_keyboard,
    render_restart_confirm,
)
from bot_restart import (
    DEFAULT_RESTART_DELAY_SECONDS,
    MAX_RESTART_DELAY_SECONDS,
    MIN_RESTART_DELAY_SECONDS,
    RESTART_NOTICE_FILENAME,
    RestartPlan,
    parse_restart_delay,
    schedule_bot_restart,
)
from config import (
    BOT_DIR,
    VALID_APPROVAL_MODES,
    VALID_EFFORT_LEVELS,
    Config,
    GroupConfig,
    RuntimeSettingsStore,
)
from file_browser import (
    PathTokenStore,
    display_path_header,
    is_protected_path,
    rel_display as _rel_display,
    render_create_prompt,
    render_delete_confirm,
    render_delete_dir_confirm,
    render_directory_view,
    render_file_menu,
    render_new_file_choice,
    resolve_within_project as _resolve_within_project,
    validate_new_entry_path,
)
from formatting import (
    TELEGRAM_MAX_MESSAGE_LEN,
    markdown_to_telegram_html,
    render_live_status,
    split_markdown_chunks,
)
from storage import ChatState, StateStorage, make_session_key

logger = logging.getLogger(__name__)

MAX_TELEGRAM_UPLOAD_BYTES = 48 * 1024 * 1024  # 48 MB safe cap under Bot API 50 MB limit
MAX_INLINE_RESPONSE_CHARS = 18_000
LIVE_EDIT_INTERVAL_SECONDS = 4.0
CHAT_LIVE_EDIT_MIN_INTERVAL_SECONDS = 3.5
FLOOD_RETRY_BUFFER_SECONDS = 0.5
MAX_FLOOD_RETRIES = 3
PENDING_FS_TTL_SECONDS = 300.0
PENDING_PLAN_TTL_SECONDS = 3600.0
MAX_PENDING_PLANS = 200
MAX_SHELL_OUTPUT_BYTES = 256 * 1024
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_T = TypeVar("_T")
_chat_flood_until: dict[int, float] = {}
_chat_last_live_edit_at: dict[int, float] = {}


def _get_message_chat_id(message: Message) -> int | None:
    chat = getattr(message, "chat", None)
    chat_id = getattr(chat, "id", None)
    return int(chat_id) if isinstance(chat_id, int) else None


def _record_chat_flood_wait(chat_id: int | None, retry_after: float) -> float:
    delay = max(0.5, float(retry_after)) + FLOOD_RETRY_BUFFER_SECONDS
    if chat_id is not None:
        deadline = time.monotonic() + delay
        prev = _chat_flood_until.get(chat_id, 0.0)
        if deadline > prev:
            _chat_flood_until[chat_id] = deadline
    return delay


def _chat_flood_remaining(chat_id: int | None) -> float:
    if chat_id is None:
        return 0.0
    deadline = _chat_flood_until.get(chat_id)
    if deadline is None:
        return 0.0
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        _chat_flood_until.pop(chat_id, None)
        return 0.0
    return remaining


def _reset_flood_control_state() -> None:
    """Clears in-memory flood-control cooldowns (primarily for tests)."""
    _chat_flood_until.clear()
    _chat_last_live_edit_at.clear()


async def _call_with_flood_retry(
    fn: Callable[[], Awaitable[_T]],
    *,
    chat_id: int | None,
    action_label: str,
    retry_on_flood: bool = True,
    max_retries: int = MAX_FLOOD_RETRIES,
) -> _T:
    attempt = 0
    while True:
        if retry_on_flood and attempt == 0:
            remaining = _chat_flood_remaining(chat_id)
            if remaining > 0:
                logger.info(
                    "Waiting %.1fs for active flood-control cooldown before %s (chat_id=%s)",
                    remaining,
                    action_label,
                    chat_id,
                )
                await asyncio.sleep(remaining)
        try:
            return await fn()
        except TelegramRetryAfter as exc:
            delay = _record_chat_flood_wait(chat_id, exc.retry_after)
            if not retry_on_flood or attempt >= max_retries:
                raise
            attempt += 1
            logger.warning(
                "Telegram flood control on %s in chat_id=%s (retry_after=%ss); "
                "sleeping %.1fs before retry %d/%d",
                action_label,
                chat_id,
                exc.retry_after,
                delay,
                attempt,
                max_retries,
            )
            await asyncio.sleep(delay)


@dataclass
class _PendingFsAction:
    kind: str  # "mkdir" | "mkfile" | "upload"
    target_dir: Path
    menu_message: Message
    return_page: int
    user_id: int | None
    created_at: float


@dataclass
class _PendingAcpPermission:
    token: str
    session_key: str
    chat_id: int
    request: PermissionRequest
    future: asyncio.Future[PermissionDecision]
    message: Message | None = None
    ui_handled: bool = False


@dataclass
class _PendingPlanApproval:
    token: str
    session_key: str
    chat_id: int
    thread_id: int | None
    plan_filename: str
    original_message: Message
    doc_message: Message | None = None
    was_plan_mode: bool = False
    created_at: float = 0.0


NATIVE_AGY_SLASH_COMMANDS = frozenset(
    {
        "/plan",
        "/goal",
        "/grill-me",
        "/boost",
        "/compact",
        "/learn",
        "/browser",
        "/teamwork",
        "/schedule",
    }
)

BRAIN_ARTIFACTS_DIR = get_brain_artifacts_dir()


def _find_session_artifact_markdowns(
    session_id: str | None,
    since_wall_time: float,
) -> list[Path]:
    """Returns user-facing .md artifacts created/updated in brain/<session_id>/ during this turn."""
    if not session_id:
        return []
    session_dir = (BRAIN_ARTIFACTS_DIR / session_id.strip()).resolve()
    try:
        session_dir.relative_to(BRAIN_ARTIFACTS_DIR.resolve())
    except ValueError:
        return []
    if not session_dir.is_dir():
        return []

    found: list[tuple[float, Path]] = []
    threshold = since_wall_time - 2.0
    try:
        for child in session_dir.iterdir():
            if not child.is_file() or child.suffix.lower() != ".md":
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            if st.st_size <= 0 or st.st_size > MAX_TELEGRAM_UPLOAD_BYTES:
                continue
            if st.st_mtime >= threshold:
                found.append((st.st_mtime, child))
    except OSError:
        return []
    found.sort(key=lambda pair: pair[0])
    return [path for _, path in found]


def _is_plan_artifact(path: Path, *, prompt: str, approval_mode: str) -> bool:
    name_low = path.name.lower()
    if name_low == "walkthrough.md":
        return False
    if "plan" in path.stem.lower():
        return True
    stripped_prompt = prompt.lstrip().lower()
    return stripped_prompt.startswith("/plan") or approval_mode == "plan"


@dataclass
class _PendingAdminAction:
    kind: str  # "dm_cwd" | "dm_model" | "proj_field" | "add_chat_id" | "add_name" | "add_dir"
    menu_message: Message
    user_id: int | None
    created_at: float
    target_chat_id: int | None = None
    field_name: str | None = None
    draft_chat_id: int | None = None
    draft_name: str | None = None
    draft_access: bool | None = None
    draft_dir: Path | None = None
    pending_mkdir_path: Path | None = None
    is_admin_view: bool = True


PENDING_ADMIN_TTL_SECONDS = 600.0

CHAT_ONLY_SYSTEM_PREFACE = (
    "[System restriction: this chat runs strictly in chat-only mode without access to "
    "the computer, files, directories, terminal, or external tools. "
    "Respond with text only and do not attempt to invoke system tools.]\n\n"
)


def _workspace_boundary_preface(working_dir: Path) -> str:
    return (
        f"[System working directory restriction: you are working within the folder \"{working_dir}\". "
        "You may create, modify, and delete files EXCLUSIVELY inside this directory. "
        "Modifying any files outside it, as well as bot configuration files "
        "(groups.json, .env, state.json), is strictly forbidden.]\n\n"
    )


def _effective_group_settings(
    config: Config,
    group_cfg: GroupConfig,
) -> tuple[str | None, str | None, str, int]:
    """Resolves effective (model, effort, approval_mode, timeout) strictly from backend config."""
    model = group_cfg.model or config.default_model
    effort = group_cfg.effort or config.default_effort
    approval_mode = group_cfg.approval_mode or config.default_approval_mode
    timeout = group_cfg.timeout_seconds or config.command_timeout
    return model, effort, approval_mode, timeout


APPROVAL_MODE_LABELS = {
    "yolo": "⚡ yolo (auto-approve everything)",
    "auto_edit": "✏️ auto_edit (auto-approve file edits)",
    "plan": "📋 plan (read-only & planning)",
    "default": "🔒 default (interactive approval)",
}


def extract_thread_id(message: Message) -> int | None:
    """Returns the Telegram Forum Topic ID, or None for the General topic / non-topic replies."""
    if getattr(message, "is_topic_message", False) and message.message_thread_id:
        return int(message.message_thread_id)
    return None


def _topic_display_label(state: ChatState, thread_id: int | None) -> str:
    if state.topic_name:
        return state.topic_name
    if thread_id is None:
        return "General"
    return f"Topic #{thread_id}"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w.\-]+", "_", name.strip())
    return cleaned[:120] or "upload.bin"


def _get_topic_state(
    storage: StateStorage,
    group_cfg: GroupConfig,
    session_key: str,
) -> ChatState:
    return storage.get(session_key)


def _get_effective_cwd(
    config: Config,
    group_cfg: GroupConfig,
    storage: StateStorage,
    session_key: str,
) -> Path:
    if not group_cfg.allow_computer_access or group_cfg.working_dir is None:
        config.chat_sandbox_dir.mkdir(parents=True, exist_ok=True)
        return config.chat_sandbox_dir
    root = group_cfg.working_dir
    state = _get_topic_state(storage, group_cfg, session_key)
    resolved = _resolve_within_project(root, root, state.cwd_rel)
    if resolved is None or not resolved.is_dir():
        storage.update(session_key, cwd_rel=".")
        return root
    return resolved


def _cancel_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="🛑 Cancel", callback_data="action:cancel")]]
    )


def _status_keyboard(*, is_admin_dm: bool = False) -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(text="🔄 Refresh", callback_data="status:refresh")]]
    if is_admin_dm:
        rows.append(
            [
                InlineKeyboardButton(text="🛠 Admin Panel", callback_data="adm:home"),
                InlineKeyboardButton(text="💬 Chats", callback_data="adm:chats"),
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _ok_dismiss_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="OK", callback_data="fs:dismiss")]]
    )


def _format_reset_hint(reset_iso: str | None) -> str:
    if not reset_iso:
        return ""
    try:
        dt = datetime.fromisoformat(reset_iso.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    delta_sec = int((dt - now).total_seconds())
    if delta_sec <= 0:
        return ""
    if delta_sec < 86400:
        hours, rem = divmod(delta_sec, 3600)
        mins = rem // 60
        if hours > 0:
            return f" (resets in {hours}h {mins}m)"
        return f" (resets in {max(1, mins)}m)"
    local_dt = dt.astimezone()
    return f" (resets {local_dt.strftime('%Y-%m-%d %H:%M')})"


def _format_quota_lines(groups: list[QuotaGroup]) -> list[str]:
    lines: list[str] = []
    for grp in groups:
        lines.append(f"• {html.escape(grp.name)}:")
        for idx, bucket in enumerate(grp.buckets):
            branch = "└" if idx == len(grp.buckets) - 1 else "├"
            win_label = (
                "5h"
                if bucket.window == "5h"
                else "Weekly"
                if bucket.window == "weekly"
                else html.escape(bucket.name)
            )
            pct_str = f"{bucket.remaining_percent:.0f}%"
            reset_hint = _format_reset_hint(bucket.reset_time)
            lines.append(f"  {branch} {win_label}: <code>{pct_str}</code> remaining{reset_hint}")
    return lines


_TOPIC_DELETED_ERROR_MARKERS = (
    "message thread not found",
    "topic_deleted",
    "topic deleted",
    "topic_id_invalid",
    "topic id invalid",
    "topic not found",
    "forum topic not found",
)

_TOPIC_NOT_MODIFIED_MARKERS = (
    "topic_not_modified",
    "topic is not modified",
    "topic not modified",
)


def is_topic_deleted_error(exc: Exception) -> bool:
    """Returns True when a Telegram API error indicates the forum topic was deleted."""
    if not isinstance(exc, TelegramBadRequest):
        return False
    err_lower = str(exc).lower()
    return any(marker in err_lower for marker in _TOPIC_DELETED_ERROR_MARKERS)


def _is_topic_not_modified_error(exc: Exception) -> bool:
    if not isinstance(exc, TelegramBadRequest):
        return False
    err_lower = str(exc).lower()
    return any(marker in err_lower for marker in _TOPIC_NOT_MODIFIED_MARKERS)


async def probe_topic_exists(
    bot: Bot,
    chat_id: int,
    thread_id: int,
    *,
    allow_chat_action_fallback: bool = False,
) -> bool | None:
    """Probes whether a Telegram forum topic still exists without modifying it.

    Returns:
        True  - topic confirmed alive
        False - topic confirmed deleted
        None  - inconclusive (missing rights, transient/network error, etc.)
    """
    try:
        await bot.edit_forum_topic(chat_id=chat_id, message_thread_id=thread_id)
    except TelegramRetryAfter as exc:
        _record_chat_flood_wait(chat_id, exc.retry_after)
        logger.debug(
            "Topic probe hit flood control for chat_id=%s thread_id=%s (retry_after=%ss)",
            chat_id,
            thread_id,
            exc.retry_after,
        )
        return None
    except TelegramBadRequest as exc:
        if is_topic_deleted_error(exc):
            return False
        if _is_topic_not_modified_error(exc):
            return True
        if not allow_chat_action_fallback:
            logger.debug(
                "Silent topic probe inconclusive for chat_id=%s thread_id=%s: %s",
                chat_id,
                thread_id,
                exc,
            )
            return None
    except Exception as exc:
        logger.debug(
            "Topic probe failed for chat_id=%s thread_id=%s: %s",
            chat_id,
            thread_id,
            exc,
        )
        return None
    else:
        if not allow_chat_action_fallback:
            return None

    try:
        await bot.send_chat_action(
            chat_id=chat_id,
            message_thread_id=thread_id,
            action=ChatAction.TYPING,
        )
        return True
    except TelegramRetryAfter as exc:
        _record_chat_flood_wait(chat_id, exc.retry_after)
        logger.debug(
            "Fallback topic probe hit flood control for chat_id=%s thread_id=%s (retry_after=%ss)",
            chat_id,
            thread_id,
            exc.retry_after,
        )
        return None
    except TelegramBadRequest as exc:
        if is_topic_deleted_error(exc):
            return False
        return None
    except Exception as exc:
        logger.debug(
            "Fallback topic probe failed for chat_id=%s thread_id=%s: %s",
            chat_id,
            thread_id,
            exc,
        )
        return None


async def cleanup_deleted_topic(
    storage: StateStorage,
    runner: AcpRunner,
    session_key: str,
    *,
    extra_session_id: str | None = None,
) -> bool:
    """Cancels any running job, deletes the topic's pinned CLI session from disk, and removes state."""
    if runner.is_running(session_key):
        await runner.cancel(session_key)

    state = storage.get_if_exists(session_key)
    session_ids_to_delete: list[str] = []
    if state is not None and state.session_id:
        session_ids_to_delete.append(state.session_id)
    if extra_session_id and extra_session_id not in session_ids_to_delete:
        session_ids_to_delete.append(extra_session_id)

    for sid in session_ids_to_delete:
        ok, info = await runner.delete_session(sid)
        if ok:
            logger.info("Deleted disk session %s for removed topic %s", sid, session_key)
        else:
            logger.warning(
                "Failed to delete disk session %s for removed topic %s: %s",
                sid,
                session_key,
                info,
            )

    removed = storage.delete_topic(session_key)
    runner.cleanup_lock(session_key)
    if removed is not None:
        logger.info(
            "Removed deleted topic %s (%s) from state",
            session_key,
            removed.topic_name or f"#{removed.thread_id}",
        )
        return True
    return bool(session_ids_to_delete)


async def sync_deleted_topics(
    bot: Bot | None,
    storage: StateStorage,
    runner: AcpRunner,
    *,
    chat_id: int | None = None,
    allowed_chat_ids: set[int] | None = None,
    allow_chat_action_fallback: bool = False,
) -> list[str]:
    """Detects deleted Telegram forum topics and removes their pinned CLI sessions from disk."""
    if bot is None:
        return []
    if chat_id is not None and chat_id > 0:
        return []

    topics = (
        storage.list_group_topics(chat_id)
        if chat_id is not None
        else storage.list_all_topics()
    )
    cleaned: list[str] = []
    for key, state in topics:
        if state.chat_id is None or state.chat_id > 0 or state.thread_id is None:
            continue
        if allowed_chat_ids is not None and state.chat_id not in allowed_chat_ids:
            continue
        if runner.is_running(key):
            continue
        if _chat_flood_remaining(state.chat_id) > 0:
            continue
        exists = await probe_topic_exists(
            bot,
            state.chat_id,
            state.thread_id,
            allow_chat_action_fallback=allow_chat_action_fallback,
        )
        if exists is False:
            await cleanup_deleted_topic(storage, runner, key)
            cleaned.append(key)
    return cleaned


async def _send_html_safe(
    message: Message,
    html_text: str,
    plain_fallback: str | None = None,
    reply_markup: InlineKeyboardMarkup | None = None,
    *,
    retry_on_flood: bool = True,
) -> Message:
    no_preview = LinkPreviewOptions(is_disabled=True)
    chat_id = _get_message_chat_id(message)
    try:
        return await _call_with_flood_retry(
            lambda: message.answer(
                html_text,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
                link_preview_options=no_preview,
            ),
            chat_id=chat_id,
            action_label="send_message",
            retry_on_flood=retry_on_flood,
        )
    except TelegramBadRequest as exc:
        if is_topic_deleted_error(exc):
            raise
        logger.debug("HTML send failed (%s); falling back to plain text", exc)
        fallback = (plain_fallback or html_text)[:TELEGRAM_MAX_MESSAGE_LEN]
        return await _call_with_flood_retry(
            lambda: message.answer(
                fallback,
                parse_mode=None,
                reply_markup=reply_markup,
                link_preview_options=no_preview,
            ),
            chat_id=chat_id,
            action_label="send_message_plain",
            retry_on_flood=retry_on_flood,
        )


async def _edit_html_safe(
    message: Message,
    html_text: str,
    plain_fallback: str | None = None,
    reply_markup: InlineKeyboardMarkup | None = None,
    *,
    retry_on_flood: bool = True,
) -> None:
    no_preview = LinkPreviewOptions(is_disabled=True)
    chat_id = _get_message_chat_id(message)
    try:
        await _call_with_flood_retry(
            lambda: message.edit_text(
                html_text,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
                link_preview_options=no_preview,
            ),
            chat_id=chat_id,
            action_label="edit_message_text",
            retry_on_flood=retry_on_flood,
        )
    except TelegramBadRequest as exc:
        err_lower = str(exc).lower()
        if "message is not modified" in err_lower:
            return
        if is_topic_deleted_error(exc):
            raise
        logger.debug("HTML edit failed (%s); falling back to plain text", exc)
        fallback = (plain_fallback or html_text)[:TELEGRAM_MAX_MESSAGE_LEN]
        with contextlib.suppress(TelegramBadRequest):
            await _call_with_flood_retry(
                lambda: message.edit_text(
                    fallback,
                    parse_mode=None,
                    reply_markup=reply_markup,
                    link_preview_options=no_preview,
                ),
                chat_id=chat_id,
                action_label="edit_message_text_plain",
                retry_on_flood=retry_on_flood,
            )


async def _send_document_safe(
    message: Message,
    document: BufferedInputFile | FSInputFile,
    *,
    caption: str | None = None,
    reply_markup: InlineKeyboardMarkup | None = None,
    retry_on_flood: bool = True,
    parse_mode: ParseMode | None = None,
) -> Message:
    chat_id = _get_message_chat_id(message)
    kwargs: dict[str, object] = {"parse_mode": parse_mode}
    if caption is not None:
        kwargs["caption"] = caption
    if reply_markup is not None:
        kwargs["reply_markup"] = reply_markup
    return await _call_with_flood_retry(
        lambda: message.answer_document(document, **kwargs),
        chat_id=chat_id,
        action_label="send_document",
        retry_on_flood=retry_on_flood,
    )


def _format_footer(result: GeminiResult) -> str:
    parts: list[str] = [f"⏱ {result.duration_seconds:.1f}s"]
    if result.tools:
        ok_count = sum(1 for t in result.tools if t.status == "success")
        err_count = sum(1 for t in result.tools if t.status == "error")
        tool_info = f"🔧 tools: {len(result.tools)}"
        if err_count:
            tool_info += f" ({ok_count} ✅, {err_count} ❌)"
        parts.append(tool_info)
    if result.session_id:
        short_sid = result.session_id[:8]
        parts.append(f"🧵 <code>{html.escape(short_sid)}</code>")
    return " · ".join(parts)


def _decode_shell_output(raw: bytes) -> str:
    if not raw:
        return ""
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        pass
    if os.name == "nt":
        for enc in ("cp866", "cp1251", locale.getpreferredencoding(False) or "cp1252"):
            try:
                return raw.decode(enc).strip()
            except (UnicodeDecodeError, LookupError):
                continue
    return raw.decode("utf-8", errors="replace").strip()


async def _run_shell_capture(cmd: str, cwd: Path, timeout: int = 120) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        stdin=asyncio.subprocess.DEVNULL,
    )
    chunks: list[bytes] = []
    total_bytes = 0
    truncated = False

    async def _read_bounded() -> None:
        nonlocal total_bytes, truncated
        assert proc.stdout is not None
        while True:
            block = await proc.stdout.read(8192)
            if not block:
                break
            if total_bytes < MAX_SHELL_OUTPUT_BYTES:
                remaining = MAX_SHELL_OUTPUT_BYTES - total_bytes
                chunks.append(block[:remaining])
                total_bytes += len(block[:remaining])
                if len(block) > remaining:
                    truncated = True
            else:
                truncated = True
        await proc.wait()

    try:
        await asyncio.wait_for(_read_bounded(), timeout=timeout)
    except asyncio.TimeoutError:
        await terminate_process_tree(proc)
        return -1, f"⏰ Command timed out ({timeout}s)."
    output = _decode_shell_output(b"".join(chunks))
    if truncated:
        output = f"{output}\n\n[… output truncated at {MAX_SHELL_OUTPUT_BYTES // 1024} KB limit]"
    return proc.returncode or 0, output


def create_router(
    config: Config,
    storage: StateStorage,
    runner: AcpRunner,
    *,
    runtime_settings: RuntimeSettingsStore | None = None,
    recent_unauth_groups: dict[int, str] | None = None,
    on_restart_requested: Callable[[], Awaitable[None]] | None = None,
    restart_scheduler: Callable[..., RestartPlan] = schedule_bot_restart,
) -> Router:
    router = Router(name="telegravity_acp_bot")
    token_stores: dict[int, PathTokenStore] = {}
    pending_fs_actions: dict[str, _PendingFsAction] = {}
    pending_acp_permissions: dict[str, _PendingAcpPermission] = {}
    pending_plan_approvals: dict[str, _PendingPlanApproval] = {}
    active_prompt_sessions: set[str] = set()
    pending_admin_actions: dict[int, _PendingAdminAction] = {}  # chat_id -> action
    restart_scheduled = False
    background_tasks: set[asyncio.Task[object]] = set()
    rt_store = runtime_settings or RuntimeSettingsStore(config.runtime_settings_file)
    unauth_groups = recent_unauth_groups if recent_unauth_groups is not None else {}
    cached_bot_username: str | None = None
    groups_file_label = config.groups_config_path.name
    protected_bot_files = (
        config.groups_config_path,
        config.state_file,
        config.runtime_settings_file,
        BOT_DIR / ".env",
    )
    busy_settings_alert = (
        "🔒 An agent task is currently running in this chat. "
        "Settings changes are locked until it completes (or /cancel)."
    )

    def _prune_pending_maps() -> None:
        now = time.monotonic()
        for key, item in list(pending_fs_actions.items()):
            if (now - item.created_at) > PENDING_FS_TTL_SECONDS:
                pending_fs_actions.pop(key, None)
        for cid_key, adm_item in list(pending_admin_actions.items()):
            if (now - adm_item.created_at) > PENDING_ADMIN_TTL_SECONDS:
                pending_admin_actions.pop(cid_key, None)
        for ptok, plan_item in list(pending_plan_approvals.items()):
            if plan_item.created_at and (now - plan_item.created_at) > PENDING_PLAN_TTL_SECONDS:
                pending_plan_approvals.pop(ptok, None)
        while len(pending_plan_approvals) > MAX_PENDING_PLANS:
            oldest = next(iter(pending_plan_approvals))
            pending_plan_approvals.pop(oldest, None)

    def _is_chat_busy(target_chat_id: int) -> bool:
        prefix = f"{int(target_chat_id)}:"
        if any(key.startswith(prefix) for key in active_prompt_sessions):
            return True
        return runner.is_chat_running(target_chat_id)

    async def _restart_chat_worker_after_settings_change(
        target_chat_id: int,
        *,
        unrestricted: bool,
    ) -> None:
        """Restarts an active ACP worker (or stops any idle worker) so new chat settings take effect cleanly."""
        wkey = runner.resolve_worker_key(chat_id=target_chat_id, unrestricted=unrestricted)
        was_alive = runner.get_worker_info(wkey) is not None
        if not was_alive:
            await runner.stop_worker(wkey)
            return
        if unrestricted:
            ws_root = _get_admin_cwd()
            allow_access = True
        else:
            grp = config.get_group(target_chat_id)
            if grp is None:
                await runner.stop_worker(wkey)
                return
            ws_root = (
                grp.working_dir
                if (grp.allow_computer_access and grp.working_dir is not None)
                else config.chat_sandbox_dir
            )
            allow_access = grp.allow_computer_access
        try:
            ws_root.mkdir(parents=True, exist_ok=True)
            await runner.restart_worker(
                chat_id=target_chat_id,
                workspace_root=ws_root,
                unrestricted=unrestricted,
                allow_computer_access=allow_access,
            )
        except Exception as exc:
            logger.warning("Failed to restart ACP worker %s after settings change: %s", wkey, exc)
            await runner.stop_worker(wkey)

    def _get_admin_cwd() -> Path:
        raw = rt_store.settings.admin_cwd
        if raw:
            candidate = Path(raw).expanduser()
            if candidate.exists() and candidate.is_dir():
                return candidate.resolve()
        return Path.home().resolve()

    def _get_admin_fs_root(cwd: Path | None = None) -> Path:
        target = cwd or _get_admin_cwd()
        anchor = target.anchor
        return Path(anchor).resolve() if anchor else target.resolve()

    def _is_admin_dm_msg(message: Message) -> bool:
        chat = getattr(message, "chat", None)
        user = getattr(message, "from_user", None)
        return (
            getattr(chat, "type", None) == ChatType.PRIVATE
            and config.is_admin(getattr(user, "id", None))
        )

    def _is_admin_dm_cb(callback: CallbackQuery) -> bool:
        msg = callback.message
        if not isinstance(msg, Message):
            return False
        user = getattr(callback, "from_user", None)
        return (
            getattr(msg.chat, "type", None) == ChatType.PRIVATE
            and config.is_admin(getattr(user, "id", None))
        )

    def _make_admin_group_cfg(chat_id: int) -> GroupConfig:
        admin_cwd = _get_admin_cwd()
        rt = rt_store.settings
        return GroupConfig(
            chat_id=chat_id,
            name="Admin DM (Full Access)",
            allow_computer_access=True,
            working_dir=_get_admin_fs_root(admin_cwd),
            enable_shell_command=True,
            model=rt.admin_model,
            effort=rt.admin_effort,
            approval_mode=rt.admin_approval_mode,
            response_mode=rt.admin_response_mode,
        )

    async def _delete_message_safe(msg: Message | None) -> None:
        if msg is None:
            return
        with contextlib.suppress(TelegramBadRequest, Exception):
            await msg.delete()

    def _is_session_running(session_key: str) -> bool:
        return session_key in active_prompt_sessions or runner.is_running(session_key)

    def _cancel_pending_permissions(session_key: str) -> None:
        for token, pending in list(pending_acp_permissions.items()):
            if pending.session_key == session_key:
                pending_acp_permissions.pop(token, None)
                if not pending.future.done():
                    pending.future.set_result(PermissionDecision(cancelled=True))

    async def _cancel_session(session_key: str) -> bool:
        _cancel_pending_permissions(session_key)
        return await runner.cancel(session_key)

    def _chat_only_denied_html() -> str:
        return (
            "🔒 <b>This chat is configured in chat-only mode.</b>\n"
            f"Computer access, file manager, and system commands are disabled by the administrator in "
            f"<code>{html.escape(groups_file_label)}</code>."
        )

    def _token_store_for(chat_id: int) -> PathTokenStore:
        store = token_stores.get(chat_id)
        if store is None:
            store = PathTokenStore()
            token_stores[chat_id] = store
        return store

    def _ctx(
        message: Message,
        *,
        actor_user_id: int | None = None,
    ) -> tuple[int, int | None, str, GroupConfig] | None:
        chat_id = message.chat.id
        uid = actor_user_id if actor_user_id is not None else (
            message.from_user.id if getattr(message, "from_user", None) else None
        )
        if getattr(message.chat, "type", None) == ChatType.PRIVATE and config.is_admin(uid):
            session_key = make_session_key(chat_id, None)
            return chat_id, None, session_key, _make_admin_group_cfg(chat_id)
        group_cfg = config.get_group(chat_id)
        if group_cfg is None:
            return None
        is_private_chat = group_cfg.is_private or getattr(message.chat, "type", None) == ChatType.PRIVATE
        thread_id = None if is_private_chat else extract_thread_id(message)
        session_key = make_session_key(chat_id, thread_id)
        return chat_id, thread_id, session_key, group_cfg

    def _ctx_cb(callback: CallbackQuery) -> tuple[int, int | None, str, GroupConfig] | None:
        if not isinstance(callback.message, Message):
            return None
        actor_uid = callback.from_user.id if getattr(callback, "from_user", None) else None
        return _ctx(callback.message, actor_user_id=actor_uid)

    def _effective_cwd_for(
        group_cfg: GroupConfig,
        session_key: str,
        *,
        is_admin_dm: bool,
    ) -> Path:
        if is_admin_dm:
            return _get_admin_cwd()
        return _get_effective_cwd(config, group_cfg, storage, session_key)

    async def _require_computer_access_msg(message: Message, group_cfg: GroupConfig) -> Path | None:
        if not group_cfg.allow_computer_access or group_cfg.working_dir is None:
            await _send_html_safe(message, _chat_only_denied_html())
            return None
        return group_cfg.working_dir

    async def _require_computer_access_cb(callback: CallbackQuery, group_cfg: GroupConfig) -> Path | None:
        if not group_cfg.allow_computer_access or group_cfg.working_dir is None:
            await callback.answer(
                "🔒 Disabled: this chat is in chat-only mode.",
                show_alert=True,
            )
            return None
        return group_cfg.working_dir

    async def _send_project_file(message: Message, project_root: Path, target: Path) -> str | None:
        """Sends a project file to chat. Returns an error string on validation/send failure, else None."""
        if not target.exists() or not target.is_file():
            return "File not found."
        try:
            size = target.stat().st_size
        except OSError as exc:
            return f"Failed to read file: {exc}"
        if size == 0:
            return "File is empty (0 bytes); Telegram does not allow sending empty files."
        if size > MAX_TELEGRAM_UPLOAD_BYTES:
            return (
                f"File is too large for Telegram "
                f"({size / (1024 * 1024):.1f} MB, limit ~48 MB)."
            )
        rel = _rel_display(project_root, target)
        await _send_document_safe(
            message,
            FSInputFile(target),
            caption=f"📄 {display_path_header(rel)}",
        )
        return None

    async def _execute_gemini_prompt(
        message: Message,
        prompt: str,
        *,
        approval_mode_override: str | None = None,
        audio_attachments: Sequence[AudioAttachment] = (),
    ) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        chat_id, thread_id, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_msg(message)

        if _is_session_running(session_key):
            await message.answer(
                "⏳ A request is already running in this chat.\n"
                "Please wait for it to finish or send /cancel."
            )
            return

        current_prompt = prompt
        current_mode_override = approval_mode_override
        active_prompt_sessions.add(session_key)
        try:
            await _run_prompt_loop(
                message=message,
                chat_id=chat_id,
                thread_id=thread_id,
                session_key=session_key,
                group_cfg=group_cfg,
                is_admin_dm=is_admin_dm,
                initial_prompt=current_prompt,
                initial_mode_override=current_mode_override,
                audio_attachments=audio_attachments,
            )
        finally:
            active_prompt_sessions.discard(session_key)

    async def _run_prompt_loop(
        *,
        message: Message,
        chat_id: int,
        thread_id: int | None,
        session_key: str,
        group_cfg: GroupConfig,
        is_admin_dm: bool,
        initial_prompt: str,
        initial_mode_override: str | None,
        audio_attachments: Sequence[AudioAttachment] = (),
    ) -> None:
        current_prompt = initial_prompt
        current_mode_override = initial_mode_override
        _prune_pending_maps()

        state = _get_topic_state(storage, group_cfg, session_key)
        cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        eff_model, eff_effort, configured_approval_mode, eff_timeout = _effective_group_settings(
            config, group_cfg
        )
        eff_approval_mode = current_mode_override or configured_approval_mode
        active_label = runner.display_name

        effective_prompt = current_prompt
        prefaces: list[str] = []
        if is_admin_dm:
            pass
        elif not group_cfg.allow_computer_access:
            if state.session_id is None:
                prefaces.append(CHAT_ONLY_SYSTEM_PREFACE)
        else:
            assert group_cfg.working_dir is not None
            if state.session_id is None:
                prefaces.append(_workspace_boundary_preface(group_cfg.working_dir))

        if not is_admin_dm and state.session_id is None and group_cfg.system_prompt:
            prefaces.append(f"[Group system instructions: {group_cfg.system_prompt}]\n\n")

        if prefaces:
            first_tok = current_prompt.lstrip().split(maxsplit=1)[0].lower() if current_prompt.strip() else ""
            if first_tok in NATIVE_AGY_SLASH_COMMANDS:
                effective_prompt = f"{current_prompt}\n\n{''.join(prefaces).strip()}"
            else:
                effective_prompt = "".join(prefaces) + current_prompt

        try:
            status_msg = await _send_html_safe(
                message,
                f"⏳ <b>Starting {html.escape(active_label)}...</b>",
                reply_markup=_cancel_keyboard(),
            )
        except TelegramBadRequest as exc:
            if thread_id is not None and is_topic_deleted_error(exc):
                await cleanup_deleted_topic(storage, runner, session_key)
                return
            raise

        last_edit_at = time.monotonic()
        last_rendered = ""
        edit_lock = asyncio.Lock()
        topic_deleted = False

        async def _on_progress(progress: StreamProgress) -> None:
            nonlocal last_edit_at, last_rendered, topic_deleted
            if topic_deleted or _chat_flood_remaining(chat_id) > 0:
                return
            now = time.monotonic()
            if (now - last_edit_at) < LIVE_EDIT_INTERVAL_SECONDS:
                return
            if (now - _chat_last_live_edit_at.get(chat_id, 0.0)) < CHAT_LIVE_EDIT_MIN_INTERVAL_SECONDS:
                return
            async with edit_lock:
                if topic_deleted or _chat_flood_remaining(chat_id) > 0:
                    return
                now = time.monotonic()
                if (now - last_edit_at) < LIVE_EDIT_INTERVAL_SECONDS:
                    return
                if (now - _chat_last_live_edit_at.get(chat_id, 0.0)) < CHAT_LIVE_EDIT_MIN_INTERVAL_SECONDS:
                    return
                rendered = render_live_status(progress, cli_label=active_label)
                if rendered == last_rendered:
                    return
                last_edit_at = now
                _chat_last_live_edit_at[chat_id] = now
                last_rendered = rendered
                try:
                    await _edit_html_safe(
                        status_msg,
                        rendered,
                        reply_markup=_cancel_keyboard(),
                        retry_on_flood=False,
                    )
                except TelegramRetryAfter as exc:
                    delay = _record_chat_flood_wait(chat_id, exc.retry_after)
                    logger.warning(
                        "Paused live progress edits for %.1fs in chat_id=%s due to Telegram flood control (retry_after=%ss)",
                        delay,
                        chat_id,
                        exc.retry_after,
                    )
                except TelegramBadRequest as exc:
                    if thread_id is not None and is_topic_deleted_error(exc):
                        topic_deleted = True
                        await _cancel_session(session_key)

        async def _on_permission_request(req: PermissionRequest) -> PermissionDecision:
            policy_decision = evaluate_permission_policy(eff_approval_mode, req)
            if policy_decision is not None:
                return policy_decision
            token = secrets.token_hex(6)
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[PermissionDecision] = loop.create_future()
            perm_text, perm_kb = render_acp_permission_prompt(token, req)
            perm_msg = await _send_html_safe(message, perm_text, reply_markup=perm_kb)
            pending = _PendingAcpPermission(
                token=token,
                session_key=session_key,
                chat_id=chat_id,
                request=req,
                future=fut,
                message=perm_msg,
            )
            pending_acp_permissions[token] = pending
            try:
                decision = await fut
                if decision.cancelled and not pending.ui_handled:
                    await _delete_message_safe(perm_msg)
                return decision
            except asyncio.CancelledError:
                if not pending.ui_handled:
                    await _delete_message_safe(perm_msg)
                return PermissionDecision(cancelled=True)
            finally:
                pending_acp_permissions.pop(token, None)

        stop_typing = asyncio.Event()

        async def _typing_loop() -> None:
            nonlocal topic_deleted
            bot: Bot | None = message.bot
            if bot is None:
                return
            while not stop_typing.is_set():
                flood_remaining = _chat_flood_remaining(chat_id)
                if flood_remaining > 0:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop_typing.wait(), timeout=flood_remaining)
                    continue
                try:
                    if thread_id is not None:
                        await bot.send_chat_action(
                            chat_id=chat_id,
                            message_thread_id=thread_id,
                            action=ChatAction.TYPING,
                        )
                    else:
                        await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
                except TelegramRetryAfter as exc:
                    delay = _record_chat_flood_wait(chat_id, exc.retry_after)
                    logger.debug(
                        "Paused typing indicator for %.1fs in chat_id=%s (retry_after=%ss)",
                        delay,
                        chat_id,
                        exc.retry_after,
                    )
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stop_typing.wait(), timeout=delay)
                    continue
                except TelegramBadRequest as exc:
                    if thread_id is not None and is_topic_deleted_error(exc):
                        topic_deleted = True
                        logger.info(
                            "Topic %s (chat_id=%s, thread_id=%s) was deleted during execution; cancelling.",
                            session_key,
                            chat_id,
                            thread_id,
                        )
                        await _cancel_session(session_key)
                        return
                except Exception:
                    pass
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop_typing.wait(), timeout=4.5)

        typing_task: asyncio.Task[None] | None = None
        if message.bot is not None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                typing_task = None
            else:
                typing_task = asyncio.create_task(_typing_loop())
        turn_started_wall = time.time()

        try:
            try:
                ws_root = (
                    cwd
                    if is_admin_dm
                    else (config.chat_sandbox_dir if not group_cfg.allow_computer_access else (group_cfg.working_dir or cwd))
                )
                run_kwargs: dict[str, object] = {
                    "session_key": session_key,
                    "prompt": effective_prompt,
                    "cwd": cwd,
                    "session_id": state.session_id,
                    "model": eff_model,
                    "effort": eff_effort,
                    "approval_mode": eff_approval_mode,
                    "allow_computer_access": group_cfg.allow_computer_access,
                    "workspace_root": ws_root,
                    "unrestricted": is_admin_dm,
                    "timeout": eff_timeout,
                    "on_progress": _on_progress,
                    "on_permission_request": _on_permission_request,
                }
                if audio_attachments:
                    run_kwargs["audio_attachments"] = tuple(audio_attachments)
                result = await runner.run(**run_kwargs)  # type: ignore[arg-type]
            finally:
                stop_typing.set()
                _cancel_pending_permissions(session_key)
                if typing_task is not None:
                    with contextlib.suppress(Exception):
                        await typing_task
        except asyncio.CancelledError:
            await _edit_html_safe(status_msg, "🛑 <b>Request cancelled.</b>")
            raise
        except FileNotFoundError as exc:
            if topic_deleted:
                await cleanup_deleted_topic(storage, runner, session_key)
                return
            await _edit_html_safe(
                status_msg,
                f"❌ <b>{html.escape(active_label)} not found</b>\n\n<code>{html.escape(str(exc))}</code>",
            )
            return
        except RuntimeError as exc:
            if topic_deleted:
                await cleanup_deleted_topic(storage, runner, session_key)
                return
            await _edit_html_safe(status_msg, f"⚠️ {html.escape(str(exc))}")
            return
        except Exception as exc:
            if topic_deleted:
                await cleanup_deleted_topic(storage, runner, session_key)
                return
            logger.exception("Unexpected error running %s", active_label)
            await _edit_html_safe(
                status_msg,
                f"❌ <b>Failed to run {html.escape(active_label)}:</b>\n<code>{html.escape(str(exc))}</code>",
            )
            return

        if topic_deleted:
            await cleanup_deleted_topic(
                storage,
                runner,
                session_key,
                extra_session_id=result.session_id,
            )
            return

        if result.session_id and result.session_id != state.session_id:
            storage.update(session_key, session_id=result.session_id)

        footer = _format_footer(result)

        try:
            if result.cancelled:
                body = result.text.strip()
                msg_html = "🛑 <b>Request cancelled.</b>"
                if body:
                    msg_html += f"\n\n{markdown_to_telegram_html(body[-2500:])}"
                msg_html += f"\n\n<i>{footer}</i>"
                await _edit_html_safe(status_msg, msg_html)
                return

            if result.timed_out:
                msg_html = (
                    f"⏰ <b>Request timed out ({eff_timeout}s).</b>\n"
                    f"The {html.escape(runner.display_name)} process was stopped."
                )
                if result.text.strip():
                    msg_html += f"\n\n{markdown_to_telegram_html(result.text.strip()[-2500:])}"
                msg_html += f"\n\n<i>{footer}</i>"
                await _edit_html_safe(status_msg, msg_html)
                return

            response_text = result.text.strip()
            if not response_text:
                err_detail = result.error_message or result.stderr or f"Exit code: {result.exit_code}"
                await _edit_html_safe(
                    status_msg,
                    f"❌ <b>{html.escape(runner.display_name)} returned no response</b>\n\n"
                    f"<pre>{html.escape(err_detail[:3200])}</pre>\n\n"
                    f"<i>{footer}</i>",
                )
                return

            if result.exit_code != 0 or result.error_message:
                warning = result.error_message or result.stderr or f"Exit code {result.exit_code}"
                response_text = f"{response_text}\n\n⚠️ CLI notice: {warning[:600]}"

            if group_cfg.response_mode == "file":
                doc = BufferedInputFile(
                    response_text.encode("utf-8"),
                    filename="response.md",
                )
                plain_footer = html.unescape(_HTML_TAG_RE.sub("", footer))
                caption = f"📄 Response\n{plain_footer}"[:1000] if plain_footer else "📄 Response"
                await _send_document_safe(message, doc, caption=caption)
                await _delete_message_safe(status_msg)
            elif len(response_text) > MAX_INLINE_RESPONSE_CHARS:
                preview = response_text[:3000] + "\n\n… *(see full response in the attached file below)*"
                await _edit_html_safe(
                    status_msg,
                    f"{markdown_to_telegram_html(preview)}\n\n<i>{footer}</i>",
                    plain_fallback=preview,
                )
                doc = BufferedInputFile(
                    response_text.encode("utf-8"),
                    filename="response.md",
                )
                await _send_document_safe(message, doc, caption="📄 Full response")
            else:
                raw_chunks = split_markdown_chunks(response_text)
                # Ensure HTML-expanded chunks never exceed Telegram's 4096-char limit
                safe_pairs: list[tuple[str, str]] = []
                for chunk in raw_chunks:
                    rendered = markdown_to_telegram_html(chunk)
                    if len(rendered) <= TELEGRAM_MAX_MESSAGE_LEN:
                        safe_pairs.append((chunk, rendered))
                    else:
                        for sub in split_markdown_chunks(chunk, max_len=1800):
                            sub_html = markdown_to_telegram_html(sub)
                            if len(sub_html) > TELEGRAM_MAX_MESSAGE_LEN:
                                sub_html = html.escape(sub[:3600])
                            safe_pairs.append((sub, sub_html))

                first_plain, first_html = safe_pairs[0]
                if len(safe_pairs) == 1:
                    combined = f"{first_html}\n\n<i>{footer}</i>"
                    if len(combined) <= TELEGRAM_MAX_MESSAGE_LEN:
                        await _edit_html_safe(status_msg, combined, plain_fallback=first_plain)
                    else:
                        await _edit_html_safe(status_msg, first_html, plain_fallback=first_plain)
                        await _send_html_safe(message, f"<i>{footer}</i>")
                else:
                    await _edit_html_safe(status_msg, first_html, plain_fallback=first_plain)
                    for idx, (chunk, chunk_html) in enumerate(safe_pairs[1:], start=2):
                        is_last = idx == len(safe_pairs)
                        if is_last and len(chunk_html) + len(footer) + 16 <= TELEGRAM_MAX_MESSAGE_LEN:
                            await _send_html_safe(
                                message,
                                f"{chunk_html}\n\n<i>{footer}</i>",
                                plain_fallback=chunk,
                            )
                        else:
                            await _send_html_safe(message, chunk_html, plain_fallback=chunk)
                            if is_last:
                                await _send_html_safe(message, f"<i>{footer}</i>")

            # Automatically deliver newly created/updated plan or artifact .md files (only for computer-access chats)
            if is_admin_dm or group_cfg.allow_computer_access:
                artifact_paths = _find_session_artifact_markdowns(
                    result.session_id or state.session_id,
                    turn_started_wall,
                )
                for artifact_path in artifact_paths:
                    if _is_plan_artifact(
                        artifact_path,
                        prompt=current_prompt,
                        approval_mode=eff_approval_mode,
                    ):
                        plan_token = secrets.token_hex(6)
                        doc_msg = await _send_document_safe(
                            message,
                            FSInputFile(artifact_path),
                            caption=f"📋 Implementation Plan: {artifact_path.name}",
                            reply_markup=render_plan_approval_keyboard(plan_token),
                        )
                        pending_plan_approvals[plan_token] = _PendingPlanApproval(
                            token=plan_token,
                            session_key=session_key,
                            chat_id=chat_id,
                            thread_id=thread_id,
                            plan_filename=artifact_path.name,
                            original_message=message,
                            doc_message=doc_msg,
                            was_plan_mode=(configured_approval_mode == "plan"),
                            created_at=time.monotonic(),
                        )
                    else:
                        await _send_document_safe(
                            message,
                            FSInputFile(artifact_path),
                            caption=f"📄 {artifact_path.name}",
                        )
        except TelegramBadRequest as exc:
            if thread_id is not None and is_topic_deleted_error(exc):
                await cleanup_deleted_topic(
                    storage,
                    runner,
                    session_key,
                    extra_session_id=result.session_id,
                )
                return
            raise

    # ── Forum Topic Lifecycle Service Updates ────────────────────────────────

    @router.message(F.forum_topic_created)
    async def on_topic_created(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None or message.forum_topic_created is None:
            return
        _, thread_id, session_key, group_cfg = ctx
        name = (message.forum_topic_created.name or "").strip() or (
            f"Topic #{thread_id}" if thread_id else "General"
        )
        _get_topic_state(storage, group_cfg, session_key)
        storage.update(session_key, topic_name=name)
        mode_hint = (
            "💻 Computer access enabled"
            if group_cfg.allow_computer_access
            else "💬 Chat-only mode"
        )
        await _send_html_safe(
            message,
            f"🆕 <b>New topic «{html.escape(name)}» is ready.</b>\n"
            f"A dedicated agent session will be pinned to this topic ({mode_hint}). Send messages directly here.",
        )

    @router.message(F.forum_topic_edited)
    async def on_topic_edited(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None or message.forum_topic_edited is None:
            return
        _, _, session_key, group_cfg = ctx
        new_name = (message.forum_topic_edited.name or "").strip()
        if new_name:
            _get_topic_state(storage, group_cfg, session_key)
            storage.update(session_key, topic_name=new_name)

    @router.message(F.forum_topic_closed)
    async def on_topic_closed(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        _, _, session_key, _ = ctx
        if _is_session_running(session_key):
            await _cancel_session(session_key)

    @router.message(F.forum_topic_reopened)
    async def on_topic_reopened(message: Message) -> None:
        return

    # ── Commands ─────────────────────────────────────────────────────────────

    async def _build_status_text(
        chat_id: int,
        session_key: str,
        group_cfg: GroupConfig,
        *,
        bot: Bot | None = None,
        user_id: int | None = None,
        is_admin_dm: bool = False,
    ) -> str:
        cleaned: list[str] = []
        if not is_admin_dm and not group_cfg.is_private:
            cleaned = await sync_deleted_topics(
                bot,
                storage,
                runner,
                chat_id=chat_id,
                allow_chat_action_fallback=False,
            )
        state = _get_topic_state(storage, group_cfg, session_key)
        (cli_ok, cli_info), (usage_ok, quota_groups, usage_err) = await asyncio.gather(
            runner.check_cli(),
            runner.get_account_usage(),
        )
        cli_line = (
            f"✅ <code>{html.escape(cli_info)}</code>"
            if cli_ok
            else f"❌ <code>{html.escape(cli_info)}</code>"
        )
        running_line = "🔄 Running a request" if _is_session_running(session_key) else "💤 Idle"
        eff_model, eff_effort, eff_approval_mode, eff_timeout = _effective_group_settings(
            config, group_cfg
        )
        model_line = html.escape(eff_model or "default (CLI)")
        effort_line = html.escape(eff_effort or "default")

        header_lines = [
            f"• Status: {running_line}",
            f"• Chat ID: <code>{chat_id}</code>",
        ]
        if user_id is not None:
            header_lines.append(f"• Your User ID: <code>{user_id}</code>")

        if is_admin_dm:
            admin_cwd = _get_admin_cwd()
            mode_line = APPROVAL_MODE_LABELS.get(eff_approval_mode, eff_approval_mode)
            acp_workers_count = runner.worker_count()
            access_lines = [
                "• Access: 🔓 <b>Administrator (full PC access)</b>",
                f"• Working directory: <code>{html.escape(str(admin_cwd))}</code>",
                f"• Approval mode: {html.escape(mode_line)}",
                f"• Active ACP workers: <code>{acp_workers_count}</code>",
                "• /sh commands: ✅ enabled",
            ]
        elif group_cfg.allow_computer_access and group_cfg.working_dir is not None:
            mode_line = APPROVAL_MODE_LABELS.get(eff_approval_mode, eff_approval_mode)
            settings_line = "🔒 locked" if group_cfg.lock_settings else "🔓 unlocked"
            access_lines = [
                "• Access: 🔓 <b>Full agent (isolated workspace)</b>",
                f"• Working directory: <code>{html.escape(str(group_cfg.working_dir))}</code>",
                f"• Approval mode: {html.escape(mode_line)}",
                f"• /settings: {settings_line}",
            ]
        else:
            access_lines = [
                "• Access: 💬 <b>Chat-only</b> (no computer access)",
            ]

        resp_mode_line = "📄 .md File" if group_cfg.response_mode == "file" else "💬 Message"
        cli_lines = [
            f"• Backend: <code>{html.escape(runner.display_name)}</code>",
            f"• CLI: {cli_line}",
            f"• Model: <code>{model_line}</code>",
            f"• Effort: <code>{effort_line}</code>",
            f"• Response format: {resp_mode_line}",
            f"• Timeout: <code>{eff_timeout}s</code>",
        ]

        if is_admin_dm:
            sid_part = (
                f"<code>{html.escape(state.session_id)}</code>"
                if state.session_id
                else "<i>waiting for first message</i>"
            )
            session_lines = [
                "🧵 <b>Admin DM Session</b>",
                f"• Session: {sid_part}",
                f"• Total chats: <code>{len(config.all_groups()) + 1}</code> (manage via /chats)",
            ]
        elif group_cfg.is_private:
            sid_part = (
                f"<code>{html.escape(state.session_id)}</code>"
                if state.session_id
                else "<i>waiting for first message</i>"
            )
            session_lines = [
                "🧵 <b>Pinned Chat Session</b>",
                f"• Session: {sid_part}",
            ]
            if group_cfg.allow_computer_access and group_cfg.working_dir is not None:
                chat_cwd = _get_effective_cwd(config, group_cfg, storage, session_key)
                chat_cwd_label = display_path_header(_rel_display(group_cfg.working_dir, chat_cwd))
                session_lines.append(f"• Folder: 📂 <code>{html.escape(chat_cwd_label)}</code>")
        else:
            show_topic_cwd = bool(group_cfg.allow_computer_access and group_cfg.working_dir is not None)
            topics = storage.list_group_topics(chat_id)
            session_lines = ["🧵 <b>Group Topics & Pinned Sessions</b>"]
            if topics:
                for key, st in topics:
                    marker = "✅ " if key == session_key else "• "
                    label = _topic_display_label(st, st.thread_id)
                    running_tag = " 🔄" if _is_session_running(key) else ""
                    if st.session_id:
                        sid_part = f"<code>{html.escape(st.session_id)}</code>"
                    else:
                        sid_part = "<i>waiting for first message</i>"
                    if show_topic_cwd and group_cfg.working_dir is not None:
                        topic_cwd = _get_effective_cwd(config, group_cfg, storage, key)
                        topic_cwd_label = display_path_header(_rel_display(group_cfg.working_dir, topic_cwd))
                        session_lines.append(
                            f"{marker}<b>{html.escape(label)}</b>{running_tag}\n"
                            f"   ├ {sid_part}\n"
                            f"   └ 📂 <code>{html.escape(topic_cwd_label)}</code>"
                        )
                    else:
                        session_lines.append(
                            f"{marker}<b>{html.escape(label)}</b>{running_tag}\n"
                            f"   └ {sid_part}"
                        )
            else:
                session_lines.append("• <i>No saved sessions yet</i>")
            if cleaned:
                session_lines.append(
                    f"• 🗑 Cleaned up deleted topics and their disk sessions: <b>{len(cleaned)}</b>"
                )

        sections = [
            "\n".join(header_lines),
            "\n".join(access_lines),
            "\n".join(cli_lines),
            "\n".join(session_lines),
        ]

        if runner.backend == "agy":
            if usage_ok and quota_groups:
                sections.append(
                    "📈 <b>Account Quota (Antigravity)</b>\n"
                    + "\n".join(_format_quota_lines(quota_groups))
                )
            elif usage_err:
                sections.append(
                    "📈 <b>Account Quota (Antigravity)</b>\n"
                    f"• ⚠️ <code>{html.escape(usage_err[:200])}</code>"
                )

        # Assemble safely without ever slicing in the middle of an HTML tag
        rendered = "\n\n".join(sections)
        if len(rendered) > TELEGRAM_MAX_MESSAGE_LEN and len(session_lines) > 2:
            trimmed = list(session_lines)
            omitted = 0
            while len(trimmed) > 2:
                trimmed.pop()
                omitted += 1
                sections[3] = "\n".join([*trimmed, f"• <i>… {omitted} more topic(s) hidden</i>"])
                rendered = "\n\n".join(sections)
                if len(rendered) <= TELEGRAM_MAX_MESSAGE_LEN:
                    break
        if len(rendered) > TELEGRAM_MAX_MESSAGE_LEN:
            # Drop optional quota section if still over limit rather than corrupting HTML tags
            while len(sections) > 1 and len("\n\n".join(sections)) > TELEGRAM_MAX_MESSAGE_LEN:
                sections.pop()
            rendered = "\n\n".join(sections)
        return rendered

    @router.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        chat_id, _, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_msg(message)
        user_id = message.from_user.id if message.from_user else None
        text = await _build_status_text(
            chat_id,
            session_key,
            group_cfg,
            bot=message.bot,
            user_id=user_id,
            is_admin_dm=is_admin_dm,
        )
        await _send_html_safe(
            message,
            text,
            reply_markup=_status_keyboard(is_admin_dm=is_admin_dm),
        )

    @router.message(Command("cancel"))
    async def cmd_cancel(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        chat_id, _, session_key, _ = ctx
        had_pending_fs = pending_fs_actions.pop(session_key, None) is not None
        had_pending_adm = pending_admin_actions.pop(chat_id, None) is not None
        cancelled = await _cancel_session(session_key)
        if cancelled:
            await message.answer("🛑 Stopping the active request...")
        elif had_pending_adm:
            await message.answer("↩️ Pending admin panel input cancelled.")
        elif had_pending_fs:
            await message.answer("↩️ Pending file manager input cancelled.")
        else:
            await message.answer("ℹ️ No active request to cancel.")

    @router.message(Command("files"))
    async def cmd_files(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        chat_id, _, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_msg(message)
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_msg(message, group_cfg)
        if root is None:
            return
        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        store = _token_store_for(chat_id)
        active_cwd_rel = _rel_display(root, current_cwd)
        text, kb = render_directory_view(
            root,
            current_cwd,
            store,
            page=0,
            active_cwd_rel=active_cwd_rel,
        )
        await _send_html_safe(message, text, reply_markup=kb)

    @router.message(Command("sh"))
    async def cmd_sh(message: Message, command: CommandObject) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        _, _, session_key, group_cfg = ctx
        if not _is_admin_dm_msg(message):
            await _send_html_safe(
                message,
                "🔒 The <code>/sh</code> command is available only in Admin DM.",
            )
            return
        raw_cmd = (command.args or "").strip()
        if not raw_cmd:
            await _send_html_safe(message, "Usage: <code>/sh command</code>")
            return
        cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=True)
        status_msg = await _send_html_safe(
            message,
            f"💻 Running: <code>{html.escape(raw_cmd)}</code>...",
        )
        code, output = await _run_shell_capture(raw_cmd, cwd, timeout=120)
        icon = "✅" if code == 0 else "❌"
        rendered_out = output or "(no output)"
        if len(rendered_out) > 3500:
            await _edit_html_safe(
                status_msg,
                f"{icon} <b>Exit code:</b> <code>{code}</code>\n"
                f"<pre>{html.escape(rendered_out[:3200])}</pre>\n… <i>(full output in file)</i>",
            )
            await _send_document_safe(
                message,
                BufferedInputFile(rendered_out.encode("utf-8"), filename="shell_output.txt"),
            )
        else:
            await _edit_html_safe(
                status_msg,
                f"{icon} <b>Exit code:</b> <code>{code}</code>\n<pre>{html.escape(rendered_out)}</pre>",
            )

    # ── Admin DM Commands (/admin, /chats, /start) ───────────────────────────

    def _build_admin_home_view() -> tuple[str, InlineKeyboardMarkup]:
        return render_admin_home(
            chats_count=len(config.all_groups()) + 1,
            acp_workers_count=runner.worker_count(),
            acp_running_count=runner.running_count(),
        )

    def _build_admin_dm_detail_view(admin_chat_id: int) -> tuple[str, InlineKeyboardMarkup]:
        dm_key = make_session_key(admin_chat_id, None)
        dm_state = storage.get_if_exists(dm_key)
        wkey = runner.resolve_worker_key(chat_id=admin_chat_id, unrestricted=True)
        return render_admin_dm_detail(
            admin_chat_id=admin_chat_id,
            runtime=rt_store.settings,
            dm_cwd=_get_admin_cwd(),
            session_id=dm_state.session_id if dm_state is not None else None,
            worker=runner.get_worker_info(wkey),
            default_model=config.default_model,
            default_effort=config.default_effort,
            default_approval_mode=config.default_approval_mode,
            is_busy=_is_chat_busy(admin_chat_id),
        )

    def _build_chat_detail_view(
        grp: GroupConfig,
        *,
        is_admin_view: bool = True,
    ) -> tuple[str, InlineKeyboardMarkup]:
        wkey = runner.resolve_worker_key(chat_id=grp.chat_id, unrestricted=False)
        return render_chat_detail(
            grp,
            default_model=config.default_model,
            default_effort=config.default_effort,
            default_approval_mode=config.default_approval_mode,
            default_timeout=config.command_timeout,
            worker=runner.get_worker_info(wkey),
            session_ids=sorted(storage.group_session_ids(grp.chat_id)),
            is_busy=_is_chat_busy(grp.chat_id),
            is_admin_view=is_admin_view,
        )

    async def _reset_chat_sessions_on_disk(target_chat_id: int) -> tuple[int, int]:
        """Cancels active turns, deletes all CLI sessions of this chat from disk, and clears state."""
        entries = list(storage.list_group_topics(target_chat_id))
        default_key = make_session_key(target_chat_id, None)
        if not any(k == default_key for k, _ in entries):
            default_st = storage.get_if_exists(default_key)
            if default_st is not None:
                entries.append((default_key, default_st))

        reset_count = 0
        deleted_disk = 0
        seen_sids: set[str] = set()
        for skey, st in entries:
            if _is_session_running(skey):
                await _cancel_session(skey)
            if st.session_id and st.session_id not in seen_sids:
                seen_sids.add(st.session_id)
                ok, info = await runner.delete_session(st.session_id)
                if ok:
                    deleted_disk += 1
                    logger.info("Deleted disk session %s on admin reset for chat_id=%s", st.session_id, target_chat_id)
                else:
                    logger.warning(
                        "Failed to delete disk session %s on admin reset for chat_id=%s: %s",
                        st.session_id,
                        target_chat_id,
                        info,
                    )
            if st.session_id is not None:
                storage.update(skey, session_id=None)
                reset_count += 1
        return reset_count, deleted_disk

    @router.message(Command("admin"))
    async def cmd_admin(message: Message) -> None:
        if not _is_admin_dm_msg(message):
            return
        pending_admin_actions.pop(message.chat.id, None)
        text, kb = _build_admin_home_view()
        await _send_html_safe(message, text, reply_markup=kb)

    @router.message(Command("start"))
    async def cmd_start(message: Message) -> None:
        if _is_admin_dm_msg(message):
            pending_admin_actions.pop(message.chat.id, None)
            text, kb = _build_admin_home_view()
            await _send_html_safe(message, text, reply_markup=kb)
            return
        ctx = _ctx(message)
        if ctx is None:
            return
        _, _, _, group_cfg = ctx
        await _send_html_safe(
            message,
            f"👋 <b>Chat «{html.escape(group_cfg.name)}» is connected.</b>\n"
            "Send your prompts directly as messages or check settings via /status.",
        )

    @router.message(Command("chats"))
    async def cmd_chats(message: Message) -> None:
        if not _is_admin_dm_msg(message):
            return
        pending_admin_actions.pop(message.chat.id, None)
        text, kb = render_chats_list(config.all_groups(), admin_chat_id=message.chat.id)
        await _send_html_safe(message, text, reply_markup=kb)

    @router.message(Command("settings"))
    async def cmd_settings(message: Message) -> None:
        if _is_admin_dm_msg(message):
            pending_admin_actions.pop(message.chat.id, None)
            text, kb = _build_admin_dm_detail_view(message.chat.id)
            await _send_html_safe(message, text, reply_markup=kb)
            return
        ctx = _ctx(message)
        if ctx is None:
            return
        chat_id, _, _, group_cfg = ctx
        if await _require_computer_access_msg(message, group_cfg) is None:
            return
        if group_cfg.lock_settings:
            await _send_html_safe(
                message,
                "🔒 <b>Settings for this chat are locked by the administrator.</b>\n"
                "Use /status to view current settings.",
            )
            return
        pending_admin_actions.pop(chat_id, None)
        text, kb = _build_chat_detail_view(group_cfg, is_admin_view=False)
        await _send_html_safe(message, text, reply_markup=kb)

    async def _trigger_bot_restart(target_chat_id: int, delay_seconds: int) -> tuple[bool, str]:
        nonlocal restart_scheduled
        if restart_scheduled:
            return False, "⏳ Bot restart is already scheduled."
        notice_path = config.state_file.parent / RESTART_NOTICE_FILENAME
        try:
            plan = restart_scheduler(
                project_dir=BOT_DIR,
                delay_seconds=delay_seconds,
                old_pid=os.getpid(),
                notice_path=notice_path,
                notify_chat_id=target_chat_id,
            )
        except Exception as exc:
            logger.exception("Failed to schedule bot restart")
            return (
                False,
                f"❌ <b>Failed to schedule bot restart:</b>\n"
                f"<code>{html.escape(str(exc)[:400])}</code>",
            )
        restart_scheduled = True
        if on_restart_requested is not None:
            shutdown_wait = min(1.5, max(0.3, plan.delay_seconds / 3.0))

            async def _graceful_shutdown_soon() -> None:
                await asyncio.sleep(shutdown_wait)
                try:
                    await on_restart_requested()
                except Exception as exc:
                    logger.warning("Graceful shutdown callback failed during restart: %s", exc)

            task = asyncio.create_task(_graceful_shutdown_soon())
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

        launcher_labels = {
            "windows_terminal": "Windows Terminal (new tab)",
            "powershell_console": "PowerShell (new window)",
            "posix_detached": "background process (POSIX)",
        }
        launcher_label = launcher_labels.get(plan.launcher, plan.launcher)
        return (
            True,
            "🔁 <b>Bot Restart Scheduled</b>\n\n"
            f"• Startup delay: <code>{plan.delay_seconds}s</code>\n"
            f"• Current process: <code>PID {plan.old_pid}</code> (will stop)\n"
            f"• Project directory: <code>{html.escape(str(plan.project_dir))}</code>\n"
            f"• Launcher: <i>{html.escape(launcher_label)}</i>\n\n"
            "<i>Once the new instance starts, the bot will send a confirmation in this chat.</i>",
        )

    @router.message(Command("restart"))
    async def cmd_restart(message: Message, command: CommandObject) -> None:
        if not _is_admin_dm_msg(message):
            return
        pending_admin_actions.pop(message.chat.id, None)
        delay = parse_restart_delay(command.args, default=DEFAULT_RESTART_DELAY_SECONDS)
        if delay is None:
            await _send_html_safe(
                message,
                "❌ <b>Invalid delay value.</b>\n"
                f"Usage: <code>/restart [seconds]</code> "
                f"(from <code>{MIN_RESTART_DELAY_SECONDS}</code> to <code>{MAX_RESTART_DELAY_SECONDS}</code>, "
                f"default <code>{DEFAULT_RESTART_DELAY_SECONDS}</code>).",
            )
            return
        _, text = await _trigger_bot_restart(message.chat.id, delay)
        await _send_html_safe(message, text)

    # ── Inline Keyboard Callbacks ────────────────────────────────────────────

    @router.callback_query(F.data == "status:refresh")
    async def cb_status_refresh(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message):
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_cb(callback)
        user_id = callback.from_user.id if callback.from_user else None
        text = await _build_status_text(
            chat_id,
            session_key,
            group_cfg,
            bot=callback.message.bot,
            user_id=user_id,
            is_admin_dm=is_admin_dm,
        )
        await callback.answer("🔄 Status refreshed")
        await _edit_html_safe(
            callback.message,
            text,
            reply_markup=_status_keyboard(is_admin_dm=is_admin_dm),
        )

    @router.callback_query(F.data == "action:cancel")
    async def cb_cancel(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message):
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        _, _, session_key, _ = ctx
        cancelled = await _cancel_session(session_key)
        if cancelled:
            await callback.answer("🛑 Stopping the active request...")
        else:
            await callback.answer("Request already finished.")

    # ── ACP Interactive Permission Callbacks ─────────────────────────────────

    @router.callback_query(F.data.startswith("acp:perm:"))
    async def cb_acp_permission(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Access denied.", show_alert=True)
            return
        chat_id = ctx[0]
        parts = callback.data.split(":")
        if len(parts) < 4:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token, choice = parts[2], parts[3]
        pending = pending_acp_permissions.get(token)
        if pending is None or pending.future.done():
            pending_acp_permissions.pop(token, None)
            await callback.answer("⏳ Permission request already handled or cancelled.")
            await _delete_message_safe(callback.message)
            return
        if pending.chat_id != chat_id:
            await callback.answer("⛔ Request belongs to another chat.", show_alert=True)
            return

        if choice == "cancel":
            pending.ui_handled = True
            pending_acp_permissions.pop(token, None)
            pending.future.set_result(PermissionDecision(cancelled=True))
            await callback.answer("🛑 Execution cancelled")
            await _delete_message_safe(callback.message)
            await _cancel_session(pending.session_key)
            return

        if not choice.isdigit():
            await callback.answer("Invalid choice.", show_alert=True)
            return
        idx = int(choice)
        if idx < 0 or idx >= len(pending.request.options):
            await callback.answer("Option not found.", show_alert=True)
            return

        pending.ui_handled = True
        pending_acp_permissions.pop(token, None)
        selected = pending.request.options[idx]
        pending.future.set_result(PermissionDecision(option_id=selected.option_id))
        await callback.answer(f"Selected: {selected.name}")
        await _delete_message_safe(callback.message)

    # ── Plan Approval Callbacks (Approve / Reject) ───────────────────────────

    @router.callback_query(F.data.startswith("plan:"))
    async def cb_plan_approval(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Access denied.", show_alert=True)
            return
        chat_id = ctx[0]
        parts = callback.data.split(":", 2)
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        action, token = parts[1], parts[2]
        pending = pending_plan_approvals.get(token)
        if pending is None:
            await callback.answer("⏳ This plan was already approved or rejected.")
            return
        if pending.chat_id != chat_id:
            await callback.answer("⛔ Plan belongs to another chat.", show_alert=True)
            return

        if action == "reject":
            pending_plan_approvals.pop(token, None)
            with contextlib.suppress(Exception):
                await callback.message.edit_reply_markup(reply_markup=None)
            await callback.answer("❌ Plan rejected")
            await _send_html_safe(
                pending.original_message,
                f"❌ <b>Plan <code>{html.escape(pending.plan_filename)}</code> rejected.</b>\n"
                "Reply in chat with what should be changed or clarified.",
            )
            return

        if action == "approve":
            if _is_session_running(pending.session_key):
                await callback.answer("⏳ A request is already running in this chat.", show_alert=True)
                return
            pending_plan_approvals.pop(token, None)
            with contextlib.suppress(Exception):
                await callback.message.edit_reply_markup(reply_markup=None)
            await callback.answer("✅ Plan approved — starting implementation!")
            await _send_html_safe(
                pending.original_message,
                f"✅ <b>Plan <code>{html.escape(pending.plan_filename)}</code> approved.</b> Starting implementation...",
            )
            exec_prompt = (
                f"The plan in {pending.plan_filename} has been approved by the user. "
                "Proceed with full implementation of the approved plan, execute all steps, and verify the result with tests."
            )
            await _execute_gemini_prompt(
                pending.original_message,
                exec_prompt,
                approval_mode_override=("default" if pending.was_plan_mode else None),
            )
            return

        await callback.answer()

    # ── Admin DM Panel Callbacks ─────────────────────────────────────────────

    @router.callback_query(F.data.startswith("adm:"))
    async def cb_admin_panel(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        if not _is_admin_dm_cb(callback):
            await callback.answer("⛔ Available only to administrators in private chat (DM).", show_alert=True)
            return

        chat_id = callback.message.chat.id
        user_id = callback.from_user.id if callback.from_user else None
        data = callback.data

        if data == "adm:home":
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_admin_home_view()
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:restart":
            pending_admin_actions.pop(chat_id, None)
            text, kb = render_restart_confirm(
                delay_seconds=DEFAULT_RESTART_DELAY_SECONDS,
                acp_running_count=runner.running_count(),
            )
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:restart:confirm:"):
            pending_admin_actions.pop(chat_id, None)
            raw_delay = data.split(":", 3)[3]
            delay = parse_restart_delay(raw_delay, default=DEFAULT_RESTART_DELAY_SECONDS)
            if delay is None:
                delay = DEFAULT_RESTART_DELAY_SECONDS
            ok, text = await _trigger_bot_restart(chat_id, delay)
            await callback.answer("🔁 Restart scheduled" if ok else "⏳ Already scheduled")
            await _edit_html_safe(callback.message, text)
            return

        if data == "adm:chats" or data.startswith("adm:chats:"):
            pending_admin_actions.pop(chat_id, None)
            page = 0
            if data.startswith("adm:chats:"):
                raw_page = data.split(":", 2)[2]
                if raw_page.isdigit():
                    page = int(raw_page)
            text, kb = render_chats_list(config.all_groups(), admin_chat_id=chat_id, page=page)
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:dm":
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_admin_dm_detail_view(chat_id)
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:dm_new":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            dm_state = storage.get_if_exists(make_session_key(chat_id, None))
            sid_hint = (
                f"Current session: <code>{html.escape(dm_state.session_id)}</code>\n"
                if dm_state is not None and dm_state.session_id
                else "No active session yet.\n"
            )
            await callback.answer()
            await _edit_html_safe(
                callback.message,
                "⚠️ <b>Reset Admin DM session?</b>\n\n"
                f"{sid_hint}"
                "The session will be deleted from disk, and the next message will start a new conversation.",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(text="🗑 Yes, reset", callback_data="adm:dm_new_ok"),
                            InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:dm"),
                        ]
                    ]
                ),
            )
            return

        if data == "adm:dm_new_ok":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            reset_cnt, deleted_disk = await _reset_chat_sessions_on_disk(chat_id)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            if reset_cnt or deleted_disk:
                await callback.answer(f"🆕 Admin DM session reset (deleted from disk: {deleted_disk})")
            else:
                await callback.answer("ℹ️ No active Admin DM session yet")
            text, kb = _build_admin_dm_detail_view(chat_id)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:dm_mode":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            mode_cycle: list[str | None] = [None, *VALID_APPROVAL_MODES]
            curr = rt_store.settings.admin_approval_mode
            nxt = mode_cycle[(mode_cycle.index(curr) + 1) % len(mode_cycle)] if curr in mode_cycle else None
            rt_store.update(admin_approval_mode=nxt)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            await callback.answer(f"🛡 DM Mode: {nxt or config.default_approval_mode}")
            text, kb = _build_admin_dm_detail_view(chat_id)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:dm_cwd":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            pending_admin_actions[chat_id] = _PendingAdminAction(
                kind="dm_cwd",
                menu_message=callback.message,
                user_id=user_id,
                created_at=time.monotonic(),
            )
            await callback.answer("📂 Send the folder path")
            await _edit_html_safe(
                callback.message,
                "📂 <b>Change Admin DM Working Directory</b>\n\n"
                f"Current: <code>{html.escape(str(_get_admin_cwd()))}</code>\n"
                "Send a new path to any folder on the machine (e.g. <code>C:\\Projects</code>, <code>/home/user/project</code>, or <code>~</code>).",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:dm")]]
                ),
            )
            return

        if data == "adm:dm_model":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            text, kb = render_model_picker(
                target_prefix="adm:dm_mset",
                current_model=rt_store.settings.admin_model,
                back_callback="adm:dm",
                title="Model for Admin DM",
            )
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:dm_mset:"):
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            val = data.split(":", 2)[2]
            if val == "custom":
                pending_admin_actions[chat_id] = _PendingAdminAction(
                    kind="dm_model",
                    menu_message=callback.message,
                    user_id=user_id,
                    created_at=time.monotonic(),
                )
                await callback.answer("✏️ Enter model ID")
                await _edit_html_safe(
                    callback.message,
                    "🧠 <b>Enter Model ID for Admin DM</b>\n"
                    "Send the model ID as text (or <code>-</code> to reset to default).",
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:dm")]]
                    ),
                )
                return
            rt_store.update(admin_model=None if val == "default" else val)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            await callback.answer(f"🧠 DM Model: {val}")
            text, kb = _build_admin_dm_detail_view(chat_id)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:dm_effort":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            cycle: list[str | None] = [None, *VALID_EFFORT_LEVELS]
            curr = rt_store.settings.admin_effort
            nxt = cycle[(cycle.index(curr) + 1) % len(cycle)] if curr in cycle else cycle[0]
            rt_store.update(admin_effort=nxt)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            await callback.answer(f"🎯 DM Effort: {nxt or 'default'}")
            text, kb = _build_admin_dm_detail_view(chat_id)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:dm_resp":
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            nxt_resp = "file" if rt_store.settings.admin_response_mode != "file" else "message"
            rt_store.update(admin_response_mode=nxt_resp)
            await callback.answer(
                "📄 DM Responses: .md file" if nxt_resp == "file" else "💬 DM Responses: message"
            )
            text, kb = _build_admin_dm_detail_view(chat_id)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:reset:"):
            try:
                target_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            sids = sorted(storage.group_session_ids(target_cid))
            if grp.is_private:
                sid_line = (
                    f"Current session: <code>{html.escape(sids[0])}</code>\n"
                    if sids
                    else "No active session yet.\n"
                )
                confirm_text = (
                    f"⚠️ <b>Reset session for chat «{html.escape(grp.name)}» (private chat)?</b>\n\n"
                    f"Chat ID: <code>{grp.chat_id}</code>\n"
                    f"{sid_line}"
                    "The session will be deleted from disk, and the next message will start a new conversation."
                )
            else:
                confirm_text = (
                    f"⚠️ <b>Reset all sessions for supergroup «{html.escape(grp.name)}»?</b>\n\n"
                    f"Chat ID: <code>{grp.chat_id}</code>\n"
                    f"Pinned topic sessions: <code>{len(sids)}</code>\n"
                    "All sessions for this supergroup will be deleted from disk."
                )
            await callback.answer()
            await _edit_html_safe(
                callback.message,
                confirm_text,
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(text="🗑 Yes, reset", callback_data=f"adm:resetok:{target_cid}"),
                            InlineKeyboardButton(text="↩️ Cancel", callback_data=f"adm:p:{target_cid}"),
                        ]
                    ]
                ),
            )
            return

        if data.startswith("adm:resetok:"):
            try:
                target_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            reset_cnt, deleted_disk = await _reset_chat_sessions_on_disk(target_cid)
            await _restart_chat_worker_after_settings_change(target_cid, unrestricted=False)
            if reset_cnt or deleted_disk:
                await callback.answer(f"🆕 Reset sessions: {reset_cnt} (deleted from disk: {deleted_disk})")
            else:
                await callback.answer("ℹ️ No saved sessions in this chat yet")
            text, kb = _build_chat_detail_view(grp)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:acp_stop:"):
            target = data.split(":", 2)[2]
            if target == "admin":
                wkey = runner.resolve_worker_key(chat_id=chat_id, unrestricted=True)
                stopped = await runner.stop_worker(wkey)
                await callback.answer("🛑 Admin DM ACP worker stopped" if stopped else "ℹ️ Worker was not running")
                text, kb = _build_admin_dm_detail_view(chat_id)
                await _edit_html_safe(callback.message, text, reply_markup=kb)
                return
            try:
                target_cid = int(target)
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            wkey = runner.resolve_worker_key(chat_id=target_cid, unrestricted=False)
            stopped = await runner.stop_worker(wkey)
            await callback.answer("🛑 ACP worker stopped" if stopped else "ℹ️ Worker was not running")
            text, kb = _build_chat_detail_view(grp)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:acp_restart:"):
            target = data.split(":", 2)[2]
            if target == "admin":
                try:
                    info = await runner.restart_worker(
                        chat_id=chat_id,
                        workspace_root=_get_admin_cwd(),
                        unrestricted=True,
                        allow_computer_access=True,
                    )
                    await callback.answer(f"🔄 Admin DM ACP restarted (PID {info.pid or '?'})")
                except Exception as exc:
                    await callback.answer(f"❌ Restart failed: {str(exc)[:120]}", show_alert=True)
                text, kb = _build_admin_dm_detail_view(chat_id)
                await _edit_html_safe(callback.message, text, reply_markup=kb)
                return
            try:
                target_cid = int(target)
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            ws_root = grp.working_dir if (grp.allow_computer_access and grp.working_dir is not None) else config.chat_sandbox_dir
            ws_root.mkdir(parents=True, exist_ok=True)
            try:
                info = await runner.restart_worker(
                    chat_id=target_cid,
                    workspace_root=ws_root,
                    unrestricted=False,
                    allow_computer_access=grp.allow_computer_access,
                )
                await callback.answer(f"🔄 ACP restarted (PID {info.pid or '?'})")
            except Exception as exc:
                await callback.answer(f"❌ Restart failed: {str(exc)[:120]}", show_alert=True)
            text, kb = _build_chat_detail_view(grp)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data == "adm:add":
            pending_admin_actions[chat_id] = _PendingAdminAction(
                kind="add_chat_id",
                menu_message=callback.message,
                user_id=user_id,
                created_at=time.monotonic(),
            )
            text, kb = render_add_chat_step_chat_id(unauth_groups)
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:add_pick:"):
            try:
                picked_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if picked_cid > 0 and config.is_admin(picked_cid):
                await callback.answer("⚠️ This ID is already an Admin DM.", show_alert=True)
                return
            default_title = f"Chat {picked_cid}" if picked_cid > 0 else f"Group {picked_cid}"
            picked_title = unauth_groups.get(picked_cid) or default_title
            type_label = "private chat" if picked_cid > 0 else "supergroup"
            pending_admin_actions[chat_id] = _PendingAdminAction(
                kind="add_name",
                menu_message=callback.message,
                user_id=user_id,
                created_at=time.monotonic(),
                draft_chat_id=picked_cid,
                draft_name=picked_title,
            )
            await callback.answer(f"Selected {picked_cid}")
            await _edit_html_safe(
                callback.message,
                "➕ <b>New Chat — Step 2/3</b>\n\n"
                f"• Chat ID: <code>{picked_cid}</code>\n"
                f"• Type: <b>{type_label}</b>\n"
                f"• Suggested name: <b>{html.escape(picked_title)}</b>\n\n"
                "Enter a different name as text or press the button below:",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [InlineKeyboardButton(text=f"✅ Keep «{picked_title[:32]}»", callback_data="adm:add_keep_name")],
                        [InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:chats")],
                    ]
                ),
            )
            return

        if data == "adm:add_keep_name":
            pend = pending_admin_actions.get(chat_id)
            if pend is None or pend.draft_chat_id is None:
                await callback.answer("⏳ Wizard expired.", show_alert=True)
                return
            pend.kind = "add_mode_wait"
            fallback_name = f"Chat {pend.draft_chat_id}" if pend.draft_chat_id > 0 else f"Group {pend.draft_chat_id}"
            name = pend.draft_name or fallback_name
            text, kb = render_add_chat_step_mode(pend.draft_chat_id, name)
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:add_mode:"):
            pend = pending_admin_actions.get(chat_id)
            if pend is None or pend.draft_chat_id is None:
                await callback.answer("⏳ Wizard expired.", show_alert=True)
                return
            mode_choice = data.split(":", 2)[2]
            fallback_name = f"Chat {pend.draft_chat_id}" if pend.draft_chat_id > 0 else f"Group {pend.draft_chat_id}"
            name = pend.draft_name or fallback_name
            if mode_choice == "chat":
                new_grp = GroupConfig(
                    chat_id=pend.draft_chat_id,
                    name=name,
                    allow_computer_access=False,
                    working_dir=None,
                )
                try:
                    config.upsert_group(new_grp)
                except ValueError as exc:
                    await callback.answer(f"❌ {exc}", show_alert=True)
                    return
                unauth_groups.pop(new_grp.chat_id, None)
                pending_admin_actions.pop(chat_id, None)
                await callback.answer("✅ Chat-only chat added!")
                text, kb = _build_chat_detail_view(new_grp)
                await _edit_html_safe(callback.message, text, reply_markup=kb)
                return
            pend.draft_access = True
            pend.kind = "add_dir"
            pend.created_at = time.monotonic()
            await callback.answer("📂 Enter the working directory path")
            await _edit_html_safe(
                callback.message,
                "➕ <b>New Chat — Working Directory</b>\n\n"
                f"• Chat ID: <code>{pend.draft_chat_id}</code>\n"
                f"• Name: <b>{html.escape(name)}</b>\n\n"
                "Send an absolute path to the working directory on this machine (e.g. <code>C:\\Projects\\MyProject</code> or <code>/home/user/project</code>).\n"
                "<i>If the folder does not exist yet, the bot will offer to create it.</i>",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:chats")]]
                ),
            )
            return

        if data == "adm:add_mkdir":
            pend = pending_admin_actions.get(chat_id)
            if pend is None or pend.pending_mkdir_path is None:
                await callback.answer("⏳ Wizard expired.", show_alert=True)
                return
            target_dir = pend.pending_mkdir_path
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                await callback.answer(f"❌ Failed to create folder: {exc}", show_alert=True)
                return
            pend.pending_mkdir_path = None
            if pend.kind == "proj_field" and pend.target_chat_id is not None:
                if _is_chat_busy(pend.target_chat_id):
                    await callback.answer(busy_settings_alert, show_alert=True)
                    return
                grp = config.get_group(pend.target_chat_id)
                if grp is None:
                    await callback.answer("Chat not found.", show_alert=True)
                    return
                updated = replace(grp, allow_computer_access=True, working_dir=target_dir.resolve())
                try:
                    config.upsert_group(updated)
                except ValueError as exc:
                    await callback.answer(f"❌ {exc}", show_alert=True)
                    return
                await _restart_chat_worker_after_settings_change(updated.chat_id, unrestricted=False)
                pending_admin_actions.pop(chat_id, None)
                await callback.answer("✅ Folder created and saved!")
                text, kb = _build_chat_detail_view(updated)
                await _edit_html_safe(callback.message, text, reply_markup=kb)
                return
            if pend.draft_chat_id is not None:
                fallback_name = f"Chat {pend.draft_chat_id}" if pend.draft_chat_id > 0 else f"Group {pend.draft_chat_id}"
                new_grp = GroupConfig(
                    chat_id=pend.draft_chat_id,
                    name=pend.draft_name or fallback_name,
                    allow_computer_access=True,
                    working_dir=target_dir.resolve(),
                )
                try:
                    config.upsert_group(new_grp)
                except ValueError as exc:
                    await callback.answer(f"❌ {exc}", show_alert=True)
                    return
                unauth_groups.pop(new_grp.chat_id, None)
                pending_admin_actions.pop(chat_id, None)
                await callback.answer("✅ Folder created, chat saved!")
                text, kb = _build_chat_detail_view(new_grp)
                await _edit_html_safe(callback.message, text, reply_markup=kb)
                return

        if data.startswith("adm:p:"):
            try:
                target_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_chat_detail_view(grp)
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:pt:"):
            parts = data.split(":")
            if len(parts) < 4:
                await callback.answer("Invalid data.", show_alert=True)
                return
            try:
                target_cid = int(parts[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            field = parts[3]
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return

            if field == "access":
                if grp.allow_computer_access:
                    updated = replace(
                        grp,
                        allow_computer_access=False,
                        working_dir=None,
                        enable_shell_command=False,
                        approval_mode=None,
                    )
                    try:
                        config.upsert_group(updated)
                    except ValueError as exc:
                        await callback.answer(f"❌ {exc}", show_alert=True)
                        return
                    await _restart_chat_worker_after_settings_change(target_cid, unrestricted=False)
                    await callback.answer("💬 Switched to chat-only mode")
                    text, kb = _build_chat_detail_view(updated)
                    await _edit_html_safe(callback.message, text, reply_markup=kb)
                else:
                    pending_admin_actions[chat_id] = _PendingAdminAction(
                        kind="proj_field",
                        menu_message=callback.message,
                        user_id=user_id,
                        created_at=time.monotonic(),
                        target_chat_id=target_cid,
                        field_name="dir",
                    )
                    await callback.answer("📂 Specify a working directory to enable PC access")
                    await _edit_html_safe(
                        callback.message,
                        f"📂 <b>Enable PC Access for «{html.escape(grp.name)}»</b>\n\n"
                        "Send an absolute path to the working directory on this machine:",
                        reply_markup=InlineKeyboardMarkup(
                            inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data=f"adm:p:{target_cid}")]]
                        ),
                    )
                return

            should_restart_worker = True
            if field == "effort":
                eff_cycle: list[str | None] = [None, *VALID_EFFORT_LEVELS]
                curr = grp.effort
                nxt = eff_cycle[(eff_cycle.index(curr) + 1) % len(eff_cycle)] if curr in eff_cycle else None
                updated = replace(grp, effort=nxt)
                answer_msg = f"🎯 Effort: {nxt or 'default'}"
            elif field == "mode":
                mode_cycle: list[str | None] = [None, *VALID_APPROVAL_MODES]
                curr = grp.approval_mode
                nxt = mode_cycle[(mode_cycle.index(curr) + 1) % len(mode_cycle)] if curr in mode_cycle else None
                updated = replace(grp, approval_mode=nxt)
                answer_msg = f"🛡 Mode: {nxt or 'default'}"
            elif field == "timeout":
                t_cycle: list[int | None] = [300, 600, 1200, 1800, None]
                curr = grp.timeout_seconds
                nxt = t_cycle[(t_cycle.index(curr) + 1) % len(t_cycle)] if curr in t_cycle else 600
                updated = replace(grp, timeout_seconds=nxt)
                answer_msg = f"⏱ Timeout: {nxt or config.command_timeout}s"
                should_restart_worker = False
            elif field == "resp":
                nxt_resp = "file" if grp.response_mode != "file" else "message"
                updated = replace(grp, response_mode=nxt_resp)
                answer_msg = (
                    "📄 Responses: .md file" if nxt_resp == "file" else "💬 Responses: message"
                )
                should_restart_worker = False
            elif field == "lock":
                updated = replace(grp, lock_settings=not grp.lock_settings)
                answer_msg = (
                    "🔒 User /settings locked"
                    if updated.lock_settings
                    else "🔓 User /settings unlocked"
                )
                should_restart_worker = False
            else:
                await callback.answer("Unknown field.", show_alert=True)
                return

            try:
                config.upsert_group(updated)
            except ValueError as exc:
                await callback.answer(f"❌ {exc}", show_alert=True)
                return
            if should_restart_worker:
                await _restart_chat_worker_after_settings_change(target_cid, unrestricted=False)
            await callback.answer(answer_msg)
            text, kb = _build_chat_detail_view(updated)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:pm:"):
            try:
                target_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            text, kb = render_model_picker(
                target_prefix=f"adm:pmset:{target_cid}",
                current_model=grp.model,
                back_callback=f"adm:p:{target_cid}",
                title=f"Model for «{grp.name}»",
            )
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:pmset:"):
            parts = data.split(":", 3)
            if len(parts) < 4:
                await callback.answer("Invalid data.", show_alert=True)
                return
            try:
                target_cid = int(parts[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            val = parts[3]
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            if val == "custom":
                pending_admin_actions[chat_id] = _PendingAdminAction(
                    kind="proj_field",
                    menu_message=callback.message,
                    user_id=user_id,
                    created_at=time.monotonic(),
                    target_chat_id=target_cid,
                    field_name="model",
                )
                await callback.answer("✏️ Enter model ID")
                await _edit_html_safe(
                    callback.message,
                    f"🧠 <b>Model for «{html.escape(grp.name)}»</b>\n"
                    "Send the model ID as text (or <code>-</code> for default).",
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data=f"adm:p:{target_cid}")]]
                    ),
                )
                return
            updated = replace(grp, model=None if val == "default" else val)
            try:
                config.upsert_group(updated)
            except ValueError as exc:
                await callback.answer(f"❌ {exc}", show_alert=True)
                return
            await _restart_chat_worker_after_settings_change(target_cid, unrestricted=False)
            await callback.answer(f"🧠 Model: {val}")
            text, kb = _build_chat_detail_view(updated)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("adm:pe:"):
            parts = data.split(":")
            if len(parts) < 4:
                await callback.answer("Invalid data.", show_alert=True)
                return
            try:
                target_cid = int(parts[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            field = parts[3]
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            pending_admin_actions[chat_id] = _PendingAdminAction(
                kind="proj_field",
                menu_message=callback.message,
                user_id=user_id,
                created_at=time.monotonic(),
                target_chat_id=target_cid,
                field_name=field,
            )
            prompts = {
                "name": f"✏️ Enter a new name for chat <b>{html.escape(grp.name)}</b>:",
                "dir": (
                    f"📂 Enter a new working directory path for <b>{html.escape(grp.name)}</b>\n"
                    f"Current: <code>{html.escape(str(grp.working_dir or 'not set'))}</code>"
                ),
                "sysprompt": (
                    f"📝 Enter a new <code>system_prompt</code> for <b>{html.escape(grp.name)}</b>\n"
                    "(send <code>-</code> to clear)."
                ),
            }
            await callback.answer("Send the new value as text")
            await _edit_html_safe(
                callback.message,
                prompts.get(field, "Send the new value as text:"),
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data=f"adm:p:{target_cid}")]]
                ),
            )
            return

        if data.startswith("adm:pdel:"):
            try:
                target_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            grp = config.get_group(target_cid)
            if grp is None:
                await callback.answer("Chat not found.", show_alert=True)
                return
            type_label = "private chat" if grp.is_private else "supergroup"
            await callback.answer()
            await _edit_html_safe(
                callback.message,
                f"⚠️ <b>Delete chat «{html.escape(grp.name)}» ({type_label})?</b>\n\n"
                f"Chat ID: <code>{grp.chat_id}</code>\n"
                "The chat will be removed from <code>groups.json</code> and its ACP worker stopped (files on disk will not be touched).",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(text="🗑 Yes, delete", callback_data=f"adm:pdelok:{target_cid}"),
                            InlineKeyboardButton(text="↩️ Cancel", callback_data=f"adm:p:{target_cid}"),
                        ]
                    ]
                ),
            )
            return

        if data.startswith("adm:pdelok:"):
            try:
                target_cid = int(data.split(":", 2)[2])
            except ValueError:
                await callback.answer("Invalid Chat ID.", show_alert=True)
                return
            if _is_chat_busy(target_cid):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            await runner.stop_worker(runner.resolve_worker_key(chat_id=target_cid, unrestricted=False))
            try:
                removed = config.delete_group(target_cid)
            except ValueError as exc:
                await callback.answer(f"❌ {exc}", show_alert=True)
                return
            await callback.answer("🗑 Chat deleted" if removed else "Chat already deleted")
            text, kb = render_chats_list(config.all_groups(), admin_chat_id=chat_id)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        await callback.answer()

    # ── Per-Chat /settings Callbacks (full-agent chats when unlocked) ────────

    @router.callback_query(F.data.startswith("cfg:"))
    async def cb_chat_settings(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Chat is not authorized.", show_alert=True)
            return
        chat_id, _, _, group_cfg = ctx
        if not group_cfg.allow_computer_access or group_cfg.working_dir is None:
            await callback.answer("🔒 Disabled: this chat is in chat-only mode.", show_alert=True)
            return
        if group_cfg.lock_settings:
            pending_admin_actions.pop(chat_id, None)
            await callback.answer(
                "🔒 Settings for this chat are locked by the administrator.",
                show_alert=True,
            )
            return

        user_id = callback.from_user.id if callback.from_user else None
        data = callback.data

        def _parse_owned_cid(raw_cid: str) -> int | None:
            try:
                parsed = int(raw_cid)
            except ValueError:
                return None
            return parsed if parsed == chat_id else None

        if data.startswith("cfg:p:"):
            if _parse_owned_cid(data.split(":", 2)[2]) is None:
                await callback.answer("⛔ This button belongs to another chat.", show_alert=True)
                return
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_chat_detail_view(group_cfg, is_admin_view=False)
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("cfg:pt:"):
            parts = data.split(":")
            if len(parts) < 4 or _parse_owned_cid(parts[2]) is None:
                await callback.answer("⛔ Invalid or foreign chat settings button.", show_alert=True)
                return
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            field = parts[3]
            should_restart_worker = True
            if field == "effort":
                eff_cycle: list[str | None] = [None, *VALID_EFFORT_LEVELS]
                curr = group_cfg.effort
                nxt = eff_cycle[(eff_cycle.index(curr) + 1) % len(eff_cycle)] if curr in eff_cycle else None
                updated = replace(group_cfg, effort=nxt)
                answer_msg = f"🎯 Effort: {nxt or 'default'}"
            elif field == "mode":
                mode_cycle: list[str | None] = [None, *VALID_APPROVAL_MODES]
                curr = group_cfg.approval_mode
                nxt = mode_cycle[(mode_cycle.index(curr) + 1) % len(mode_cycle)] if curr in mode_cycle else None
                updated = replace(group_cfg, approval_mode=nxt)
                answer_msg = f"🛡 Mode: {nxt or 'default'}"
            elif field == "timeout":
                t_cycle: list[int | None] = [300, 600, 1200, 1800, None]
                curr = group_cfg.timeout_seconds
                nxt = t_cycle[(t_cycle.index(curr) + 1) % len(t_cycle)] if curr in t_cycle else 600
                updated = replace(group_cfg, timeout_seconds=nxt)
                answer_msg = f"⏱ Timeout: {nxt or config.command_timeout}s"
                should_restart_worker = False
            elif field == "resp":
                nxt_resp = "file" if group_cfg.response_mode != "file" else "message"
                updated = replace(group_cfg, response_mode=nxt_resp)
                answer_msg = (
                    "📄 Responses: .md file" if nxt_resp == "file" else "💬 Responses: message"
                )
                should_restart_worker = False
            else:
                await callback.answer("Unknown or restricted field.", show_alert=True)
                return

            try:
                config.upsert_group(updated)
            except ValueError as exc:
                await callback.answer(f"❌ {exc}", show_alert=True)
                return
            if should_restart_worker:
                await _restart_chat_worker_after_settings_change(chat_id, unrestricted=False)
            await callback.answer(answer_msg)
            text, kb = _build_chat_detail_view(updated, is_admin_view=False)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("cfg:pm:"):
            if _parse_owned_cid(data.split(":", 2)[2]) is None:
                await callback.answer("⛔ This button belongs to another chat.", show_alert=True)
                return
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            text, kb = render_model_picker(
                target_prefix=f"cfg:pmset:{chat_id}",
                current_model=group_cfg.model,
                back_callback=f"cfg:p:{chat_id}",
                title=f"Model for «{group_cfg.name}»",
            )
            await callback.answer()
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("cfg:pmset:"):
            parts = data.split(":", 3)
            if len(parts) < 4 or _parse_owned_cid(parts[2]) is None:
                await callback.answer("⛔ Invalid or foreign chat settings button.", show_alert=True)
                return
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            val = parts[3]
            if val == "custom":
                pending_admin_actions[chat_id] = _PendingAdminAction(
                    kind="proj_field",
                    menu_message=callback.message,
                    user_id=user_id,
                    created_at=time.monotonic(),
                    target_chat_id=chat_id,
                    field_name="model",
                    is_admin_view=False,
                )
                await callback.answer("✏️ Enter model ID")
                await _edit_html_safe(
                    callback.message,
                    f"🧠 <b>Model for «{html.escape(group_cfg.name)}»</b>\n"
                    "Send the model ID as text (or <code>-</code> for default).",
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data=f"cfg:p:{chat_id}")]]
                    ),
                )
                return
            updated = replace(group_cfg, model=None if val == "default" else val)
            try:
                config.upsert_group(updated)
            except ValueError as exc:
                await callback.answer(f"❌ {exc}", show_alert=True)
                return
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=False)
            await callback.answer(f"🧠 Model: {val}")
            text, kb = _build_chat_detail_view(updated, is_admin_view=False)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        if data.startswith("cfg:pe:"):
            parts = data.split(":")
            if len(parts) < 4 or _parse_owned_cid(parts[2]) is None:
                await callback.answer("⛔ Invalid or foreign chat settings button.", show_alert=True)
                return
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            field = parts[3]
            if field != "sysprompt":
                await callback.answer("Unknown or restricted field.", show_alert=True)
                return
            pending_admin_actions[chat_id] = _PendingAdminAction(
                kind="proj_field",
                menu_message=callback.message,
                user_id=user_id,
                created_at=time.monotonic(),
                target_chat_id=chat_id,
                field_name="sysprompt",
                is_admin_view=False,
            )
            await callback.answer("Send the new value as text")
            await _edit_html_safe(
                callback.message,
                f"📝 Enter a new <code>system_prompt</code> for <b>{html.escape(group_cfg.name)}</b>\n"
                "(send <code>-</code> to clear).",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data=f"cfg:p:{chat_id}")]]
                ),
            )
            return

        if data.startswith("cfg:reset:"):
            if _parse_owned_cid(data.split(":", 2)[2]) is None:
                await callback.answer("⛔ This button belongs to another chat.", show_alert=True)
                return
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            sids = sorted(storage.group_session_ids(chat_id))
            if group_cfg.is_private:
                sid_line = (
                    f"Current session: <code>{html.escape(sids[0])}</code>\n"
                    if sids
                    else "No active session yet.\n"
                )
                confirm_text = (
                    f"⚠️ <b>Reset session for chat «{html.escape(group_cfg.name)}» (private chat)?</b>\n\n"
                    f"Chat ID: <code>{group_cfg.chat_id}</code>\n"
                    f"{sid_line}"
                    "The session will be deleted from disk, and the next message will start a new conversation."
                )
            else:
                confirm_text = (
                    f"⚠️ <b>Reset all sessions for supergroup «{html.escape(group_cfg.name)}»?</b>\n\n"
                    f"Chat ID: <code>{group_cfg.chat_id}</code>\n"
                    f"Pinned topic sessions: <code>{len(sids)}</code>\n"
                    "All sessions for this supergroup will be deleted from disk."
                )
            await callback.answer()
            await _edit_html_safe(
                callback.message,
                confirm_text,
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(text="🗑 Yes, reset", callback_data=f"cfg:resetok:{chat_id}"),
                            InlineKeyboardButton(text="↩️ Cancel", callback_data=f"cfg:p:{chat_id}"),
                        ]
                    ]
                ),
            )
            return

        if data.startswith("cfg:resetok:"):
            if _parse_owned_cid(data.split(":", 2)[2]) is None:
                await callback.answer("⛔ This button belongs to another chat.", show_alert=True)
                return
            if _is_chat_busy(chat_id):
                await callback.answer(busy_settings_alert, show_alert=True)
                return
            reset_cnt, deleted_disk = await _reset_chat_sessions_on_disk(chat_id)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=False)
            if reset_cnt or deleted_disk:
                await callback.answer(f"🆕 Reset sessions: {reset_cnt} (deleted from disk: {deleted_disk})")
            else:
                await callback.answer("ℹ️ No saved sessions in this chat yet")
            text, kb = _build_chat_detail_view(group_cfg, is_admin_view=False)
            await _edit_html_safe(callback.message, text, reply_markup=kb)
            return

        await callback.answer("Unknown or restricted action.", show_alert=True)

    # ── Interactive File Browser Callbacks ───────────────────────────────────

    @router.callback_query(F.data == "fs:noop")
    async def cb_fs_noop(callback: CallbackQuery) -> None:
        await callback.answer()

    @router.callback_query(F.data == "fs:dismiss")
    async def cb_fs_dismiss(callback: CallbackQuery) -> None:
        await callback.answer()
        if isinstance(callback.message, Message):
            with contextlib.suppress(TelegramBadRequest):
                await callback.message.delete()

    @router.callback_query(F.data == "fs:close")
    async def cb_fs_close(callback: CallbackQuery) -> None:
        await callback.answer()
        if isinstance(callback.message, Message):
            ctx = _ctx_cb(callback)
            if ctx is not None:
                pending_fs_actions.pop(ctx[2], None)
            try:
                await callback.message.delete()
            except TelegramBadRequest:
                await _edit_html_safe(callback.message, "🗂 <i>File manager closed.</i>")

    @router.callback_query(F.data.startswith("fs:d:"))
    async def cb_fs_dir(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_cb(callback)
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Menu expired or folder not found. Open /files again.",
                show_alert=True,
            )
            return

        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        active_cwd_rel = _rel_display(root, current_cwd)
        text, kb = render_directory_view(
            root,
            target_dir,
            store,
            page=page,
            active_cwd_rel=active_cwd_rel,
        )
        await callback.answer()
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:f:"))
    async def cb_fs_file(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        return_page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_file = store.resolve(root, token)
        if target_file is None or not target_file.exists() or not target_file.is_file():
            await callback.answer(
                "⏳ File was already deleted or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        text, kb = render_file_menu(
            root,
            target_file,
            store,
            return_page=return_page,
        )
        await callback.answer()
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:send:"))
    async def cb_fs_send(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, _, group_cfg = ctx
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]

        store = _token_store_for(chat_id)
        target_file = store.resolve(root, token)
        if target_file is None or not target_file.exists() or not target_file.is_file():
            await callback.answer(
                "⏳ File not found or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        try:
            err = await _send_project_file(callback.message, root, target_file)
        except Exception as exc:
            logger.exception("Failed to send file %s", target_file)
            await callback.answer(f"❌ Send failed: {exc}", show_alert=True)
            return

        if err:
            await callback.answer(f"⚠️ {err}", show_alert=True)
        else:
            await callback.answer("📤 File sent to chat")

    @router.callback_query(F.data.startswith("fs:del:"))
    async def cb_fs_delete_confirm(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, _, group_cfg = ctx
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        return_page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_file = store.resolve(root, token)
        if target_file is None or not target_file.exists() or not target_file.is_file():
            await callback.answer(
                "⏳ File was already deleted or menu expired. Open /files again.",
                show_alert=True,
            )
            return
        if is_protected_path(target_file, protected_bot_files):
            await callback.answer("🔒 Deleting bot configuration files is forbidden.", show_alert=True)
            return

        text, kb = render_delete_confirm(
            root,
            target_file,
            store,
            return_page=return_page,
        )
        await callback.answer()
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:delok:"))
    async def cb_fs_delete_execute(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        return_page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_file = store.resolve(root, token)
        if target_file is None or not target_file.exists() or not target_file.is_file():
            await callback.answer(
                "⏳ File was already deleted or menu expired. Open /files again.",
                show_alert=True,
            )
            return
        if is_protected_path(target_file, protected_bot_files):
            await callback.answer("🔒 Deleting bot configuration files is forbidden.", show_alert=True)
            return

        parent_dir = target_file.parent
        deleted_name = target_file.name
        try:
            target_file.unlink()
        except OSError as exc:
            await callback.answer(f"❌ Failed to delete file: {exc}", show_alert=True)
            return

        await callback.answer(f"🗑 Deleted: {deleted_name}")
        is_admin_dm = _is_admin_dm_cb(callback)
        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        active_cwd_rel = _rel_display(root, current_cwd)
        safe_parent = parent_dir if parent_dir.exists() and parent_dir.is_dir() else root
        text, kb = render_directory_view(
            root,
            safe_parent,
            store,
            page=return_page,
            active_cwd_rel=active_cwd_rel,
        )
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:cwd:"))
    async def cb_fs_set_cwd(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_cb(callback)
        if _is_chat_busy(chat_id):
            await callback.answer(busy_settings_alert, show_alert=True)
            return
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder not found or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        rel = _rel_display(root, target_dir)
        if is_admin_dm:
            rt_store.update(admin_cwd=str(target_dir.resolve()))
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            await callback.answer(f"📌 DM working dir: {target_dir.resolve()}")
        else:
            storage.update(session_key, cwd_rel=rel)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=False)
            await callback.answer(f"📌 Topic working dir: {display_path_header(rel)}")
        text, kb = render_directory_view(
            root,
            target_dir,
            store,
            page=page,
            active_cwd_rel=rel,
        )
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:mkdir:"))
    async def cb_fs_mkdir(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder not found or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        pending_fs_actions[session_key] = _PendingFsAction(
            kind="mkdir",
            target_dir=target_dir,
            menu_message=callback.message,
            return_page=page,
            user_id=callback.from_user.id if callback.from_user else None,
            created_at=time.monotonic(),
        )
        text, kb = render_create_prompt(
            root,
            target_dir,
            store,
            kind="mkdir",
            return_page=page,
        )
        await callback.answer("📁 Enter new folder name")
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:mkfile:"))
    async def cb_fs_mkfile(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder not found or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        text, kb = render_new_file_choice(
            root,
            target_dir,
            store,
            return_page=page,
        )
        await callback.answer()
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:mkfile_new:"))
    async def cb_fs_mkfile_new(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder not found or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        pending_fs_actions[session_key] = _PendingFsAction(
            kind="mkfile",
            target_dir=target_dir,
            menu_message=callback.message,
            return_page=page,
            user_id=callback.from_user.id if callback.from_user else None,
            created_at=time.monotonic(),
        )
        text, kb = render_create_prompt(
            root,
            target_dir,
            store,
            kind="mkfile",
            return_page=page,
        )
        await callback.answer("📄 Enter new file name")
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:mkfile_up:"))
    async def cb_fs_mkfile_upload(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder not found or menu expired. Open /files again.",
                show_alert=True,
            )
            return

        pending_fs_actions[session_key] = _PendingFsAction(
            kind="upload",
            target_dir=target_dir,
            menu_message=callback.message,
            return_page=page,
            user_id=callback.from_user.id if callback.from_user else None,
            created_at=time.monotonic(),
        )
        text, kb = render_create_prompt(
            root,
            target_dir,
            store,
            kind="upload",
            return_page=page,
        )
        await callback.answer("📥 Send a file or photo in chat")
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:cancelop:"))
    async def cb_fs_cancel_op(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        token = parts[2] if len(parts) >= 3 else "root"
        page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            target_dir = root

        is_admin_dm = _is_admin_dm_cb(callback)
        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        active_cwd_rel = _rel_display(root, current_cwd)
        text, kb = render_directory_view(
            root,
            target_dir,
            store,
            page=page,
            active_cwd_rel=active_cwd_rel,
        )
        await callback.answer("↩️ Cancelled")
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:deldir:"))
    async def cb_fs_delete_dir_confirm(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]
        return_page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder was already deleted or menu expired. Open /files again.",
                show_alert=True,
            )
            return
        if target_dir.resolve() == root.resolve():
            await callback.answer("⛔ Cannot delete the root working directory.", show_alert=True)
            return
        if is_protected_path(target_dir, protected_bot_files):
            await callback.answer(
                "🔒 Deleting a folder containing bot configuration files is forbidden.",
                show_alert=True,
            )
            return

        text, kb = render_delete_dir_confirm(
            root,
            target_dir,
            store,
            return_page=return_page,
        )
        await callback.answer()
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    @router.callback_query(F.data.startswith("fs:deldirok:"))
    async def cb_fs_delete_dir_execute(callback: CallbackQuery) -> None:
        if not isinstance(callback.message, Message) or not callback.data:
            await callback.answer()
            return
        ctx = _ctx_cb(callback)
        if ctx is None:
            await callback.answer("⛔ Group is not authorized.", show_alert=True)
            return
        chat_id, _, session_key, group_cfg = ctx
        pending_fs_actions.pop(session_key, None)
        root = await _require_computer_access_cb(callback, group_cfg)
        if root is None:
            return
        parts = callback.data.split(":")
        if len(parts) < 3:
            await callback.answer("Invalid button data.", show_alert=True)
            return
        token = parts[2]

        store = _token_store_for(chat_id)
        target_dir = store.resolve(root, token)
        if target_dir is None or not target_dir.exists() or not target_dir.is_dir():
            await callback.answer(
                "⏳ Folder was already deleted or menu expired. Open /files again.",
                show_alert=True,
            )
            return
        if target_dir.resolve() == root.resolve():
            await callback.answer("⛔ Cannot delete the root working directory.", show_alert=True)
            return
        if is_protected_path(target_dir, protected_bot_files):
            await callback.answer(
                "🔒 Deleting a folder containing bot configuration files is forbidden.",
                show_alert=True,
            )
            return

        parent_dir = target_dir.parent
        deleted_name = target_dir.name
        try:
            shutil.rmtree(target_dir)
        except OSError as exc:
            await callback.answer(f"❌ Failed to delete folder: {exc}", show_alert=True)
            return

        await callback.answer(f"🗑 Folder deleted: {deleted_name}")
        is_admin_dm = _is_admin_dm_cb(callback)
        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        active_cwd_rel = _rel_display(root, current_cwd)
        safe_parent = parent_dir if parent_dir.exists() and parent_dir.is_dir() else root
        text, kb = render_directory_view(
            root,
            safe_parent,
            store,
            page=0,
            active_cwd_rel=active_cwd_rel,
        )
        await _edit_html_safe(callback.message, text, reply_markup=kb)

    async def _handle_pending_fs_input(message: Message, raw_text: str) -> bool:
        ctx = _ctx(message)
        if ctx is None:
            return False
        chat_id, _, session_key, group_cfg = ctx
        pending = pending_fs_actions.get(session_key)
        if pending is None:
            return False
        if (time.monotonic() - pending.created_at) > PENDING_FS_TTL_SECONDS:
            pending_fs_actions.pop(session_key, None)
            return False
        msg_uid = message.from_user.id if message.from_user else None
        if pending.user_id is not None and msg_uid is not None and msg_uid != pending.user_id:
            return False

        root = await _require_computer_access_msg(message, group_cfg)
        if root is None:
            pending_fs_actions.pop(session_key, None)
            return True

        if not pending.target_dir.exists() or not pending.target_dir.is_dir():
            pending_fs_actions.pop(session_key, None)
            await _send_html_safe(
                message,
                "⏳ Target folder no longer exists. Open /files again.",
            )
            return True

        store = _token_store_for(chat_id)

        if pending.kind == "upload":
            pending.created_at = time.monotonic()
            await _send_html_safe(
                message,
                "📥 Waiting for a <b>file (document) or photo</b> to upload into the project.\n"
                "Send a file in this topic or press «↩️ Cancel» in the menu above.",
            )
            return True

        if pending.kind == "mkdir":
            target, err = validate_new_entry_path(root, pending.target_dir, raw_text)
            if err or target is None:
                pending.created_at = time.monotonic()
                await _send_html_safe(
                    message,
                    f"❌ <b>Invalid folder name:</b> {html.escape(err or 'unknown error')}\n"
                    "Try again or press «↩️ Cancel» in the menu above.",
                )
                return True
            if is_protected_path(target, protected_bot_files):
                pending.created_at = time.monotonic()
                await _send_html_safe(
                    message,
                    "🔒 Creating or modifying protected bot configuration files is forbidden.",
                )
                return True
            if target.exists():
                pending.created_at = time.monotonic()
                rel_existing = display_path_header(_rel_display(root, target))
                kind_word = "Folder" if target.is_dir() else "File"
                await _send_html_safe(
                    message,
                    f"⚠️ {kind_word} <code>{html.escape(rel_existing)}</code> already exists. "
                    "Enter a different name or press «↩️ Cancel».",
                )
                return True
            try:
                target.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                pending.created_at = time.monotonic()
                await _send_html_safe(
                    message,
                    f"❌ Failed to create folder: <code>{html.escape(str(exc))}</code>",
                )
                return True

            pending_fs_actions.pop(session_key, None)
            created_rel = display_path_header(_rel_display(root, target))
            is_admin_dm = _is_admin_dm_msg(message)
            current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
            dir_text, dir_kb = render_directory_view(
                root,
                pending.target_dir,
                store,
                page=pending.return_page,
                active_cwd_rel=_rel_display(root, current_cwd),
            )
            with contextlib.suppress(Exception):
                await _edit_html_safe(pending.menu_message, dir_text, reply_markup=dir_kb)
            await _send_html_safe(
                message,
                f"✅ <b>Folder created:</b> <code>{html.escape(created_rel)}</code>",
                reply_markup=_ok_dismiss_keyboard(),
            )
            with contextlib.suppress(TelegramBadRequest, Exception):
                await message.delete()
            return True

        # kind == "mkfile"
        first_line, _, content = raw_text.partition("\n")
        target, err = validate_new_entry_path(root, pending.target_dir, first_line)
        if err or target is None:
            pending.created_at = time.monotonic()
            await _send_html_safe(
                message,
                f"❌ <b>Invalid file name:</b> {html.escape(err or 'unknown error')}\n"
                "Try again or press «↩️ Cancel» in the menu above.",
            )
            return True
        if is_protected_path(target, protected_bot_files):
            pending.created_at = time.monotonic()
            await _send_html_safe(
                message,
                "🔒 Creating or modifying bot configuration files is forbidden.",
            )
            return True
        if target.exists():
            pending.created_at = time.monotonic()
            rel_existing = display_path_header(_rel_display(root, target))
            await _send_html_safe(
                message,
                f"⚠️ <code>{html.escape(rel_existing)}</code> already exists. "
                "Enter a different name or press «↩️ Cancel».",
            )
            return True
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            pending.created_at = time.monotonic()
            await _send_html_safe(
                message,
                f"❌ Failed to create file: <code>{html.escape(str(exc))}</code>",
            )
            return True

        pending_fs_actions.pop(session_key, None)
        created_rel = display_path_header(_rel_display(root, target))
        is_admin_dm = _is_admin_dm_msg(message)
        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        dir_text, dir_kb = render_directory_view(
            root,
            pending.target_dir,
            store,
            page=pending.return_page,
            active_cwd_rel=_rel_display(root, current_cwd),
        )
        with contextlib.suppress(Exception):
            await _edit_html_safe(pending.menu_message, dir_text, reply_markup=dir_kb)
        await _send_html_safe(
            message,
            f"✅ <b>File created:</b> <code>{html.escape(created_rel)}</code>",
            reply_markup=_ok_dismiss_keyboard(),
        )
        with contextlib.suppress(TelegramBadRequest, Exception):
            await message.delete()
        return True

    async def _handle_pending_fs_upload(
        message: Message,
        media: object,
        default_filename: str,
    ) -> bool:
        ctx = _ctx(message)
        if ctx is None:
            return False
        chat_id, _, session_key, group_cfg = ctx
        pending = pending_fs_actions.get(session_key)
        if pending is None or pending.kind != "upload":
            return False
        if (time.monotonic() - pending.created_at) > PENDING_FS_TTL_SECONDS:
            pending_fs_actions.pop(session_key, None)
            return False
        msg_uid = message.from_user.id if message.from_user else None
        if pending.user_id is not None and msg_uid is not None and msg_uid != pending.user_id:
            return False

        root = await _require_computer_access_msg(message, group_cfg)
        if root is None:
            pending_fs_actions.pop(session_key, None)
            return True
        if message.bot is None:
            return True
        if not pending.target_dir.exists() or not pending.target_dir.is_dir():
            pending_fs_actions.pop(session_key, None)
            await _send_html_safe(
                message,
                "⏳ Target folder no longer exists. Open /files again.",
            )
            return True

        caption = (message.caption or "").strip()
        raw_name = caption if caption else default_filename
        target, err = validate_new_entry_path(root, pending.target_dir, raw_name)
        if err or target is None:
            if not caption:
                fallback_name = _safe_filename(default_filename)
                target, err = validate_new_entry_path(root, pending.target_dir, fallback_name)
            if err or target is None:
                pending.created_at = time.monotonic()
                await _send_html_safe(
                    message,
                    f"❌ <b>Invalid file name:</b> {html.escape(err or 'unknown error')}\n"
                    "Send the file again with a valid name in the caption, or press «↩️ Cancel».",
                )
                return True

        if is_protected_path(target, protected_bot_files):
            pending.created_at = time.monotonic()
            await _send_html_safe(
                message,
                "🔒 Overwriting bot configuration files is forbidden.",
            )
            return True
        if target.exists():
            pending.created_at = time.monotonic()
            rel_existing = display_path_header(_rel_display(root, target))
            await _send_html_safe(
                message,
                f"⚠️ <code>{html.escape(rel_existing)}</code> already exists. "
                "Send the file with a different name in the caption, or press «↩️ Cancel».",
            )
            return True

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            await message.bot.download(media, destination=target)
        except Exception as exc:
            pending.created_at = time.monotonic()
            logger.exception("Failed to download uploaded file to %s", target)
            await _send_html_safe(
                message,
                f"❌ Failed to save file: <code>{html.escape(str(exc))}</code>",
            )
            return True

        pending_fs_actions.pop(session_key, None)
        store = _token_store_for(chat_id)
        created_rel = display_path_header(_rel_display(root, target))
        is_admin_dm = _is_admin_dm_msg(message)
        current_cwd = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm)
        dir_text, dir_kb = render_directory_view(
            root,
            pending.target_dir,
            store,
            page=pending.return_page,
            active_cwd_rel=_rel_display(root, current_cwd),
        )
        with contextlib.suppress(Exception):
            await _edit_html_safe(pending.menu_message, dir_text, reply_markup=dir_kb)
        await _send_html_safe(
            message,
            f"✅ <b>File uploaded:</b> <code>{html.escape(created_rel)}</code>",
            reply_markup=_ok_dismiss_keyboard(),
        )
        with contextlib.suppress(TelegramBadRequest, Exception):
            await message.delete()
        return True

    async def _handle_pending_admin_input(message: Message, raw_text: str) -> bool:
        chat_id = message.chat.id
        pending = pending_admin_actions.get(chat_id)
        if pending is None:
            return False
        is_adm = _is_admin_dm_msg(message)
        if pending.is_admin_view and not is_adm:
            return False
        if not pending.is_admin_view:
            ctx = _ctx(message)
            if ctx is None:
                pending_admin_actions.pop(chat_id, None)
                return False
            _, _, _, cur_grp = ctx
            if (
                not cur_grp.allow_computer_access
                or cur_grp.lock_settings
                or pending.kind != "proj_field"
                or pending.target_chat_id != chat_id
                or pending.field_name not in {"model", "sysprompt"}
            ):
                pending_admin_actions.pop(chat_id, None)
                return False
        if (time.monotonic() - pending.created_at) > PENDING_ADMIN_TTL_SECONDS:
            pending_admin_actions.pop(chat_id, None)
            return False
        msg_uid = message.from_user.id if message.from_user else None
        if pending.user_id is not None and msg_uid is not None and msg_uid != pending.user_id:
            return False

        cleaned = raw_text.strip()
        if not cleaned:
            return True

        if pending.kind == "dm_cwd":
            if _is_chat_busy(chat_id):
                await _send_html_safe(message, f"⚠️ {html.escape(busy_settings_alert)}")
                return True
            candidate = Path(cleaned.strip('"').strip("'")).expanduser()
            if not candidate.is_absolute():
                candidate = (_get_admin_cwd() / candidate).resolve()
            else:
                candidate = candidate.resolve()
            if not candidate.exists() or not candidate.is_dir():
                pending.created_at = time.monotonic()
                await _send_html_safe(
                    message,
                    f"❌ Folder not found: <code>{html.escape(str(candidate))}</code>\n"
                    "Enter an existing path or press «↩️ Cancel».",
                )
                return True
            rt_store.update(admin_cwd=str(candidate))
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_admin_dm_detail_view(chat_id)
            with contextlib.suppress(Exception):
                await _edit_html_safe(pending.menu_message, text, reply_markup=kb)
            await _send_html_safe(
                message,
                f"✅ <b>Admin DM working directory updated:</b> <code>{html.escape(str(candidate))}</code>",
                reply_markup=_ok_dismiss_keyboard(),
            )
            return True

        if pending.kind == "dm_model":
            if _is_chat_busy(chat_id):
                await _send_html_safe(message, f"⚠️ {html.escape(busy_settings_alert)}")
                return True
            new_model = None if cleaned == "-" else cleaned
            rt_store.update(admin_model=new_model)
            await _restart_chat_worker_after_settings_change(chat_id, unrestricted=True)
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_admin_dm_detail_view(chat_id)
            with contextlib.suppress(Exception):
                await _edit_html_safe(pending.menu_message, text, reply_markup=kb)
            await _send_html_safe(
                message,
                f"✅ <b>Admin DM model:</b> <code>{html.escape(new_model or 'default')}</code>",
                reply_markup=_ok_dismiss_keyboard(),
            )
            return True

        if pending.kind == "proj_field" and pending.target_chat_id is not None:
            if _is_chat_busy(pending.target_chat_id):
                await _send_html_safe(message, f"⚠️ {html.escape(busy_settings_alert)}")
                return True
            grp = config.get_group(pending.target_chat_id)
            if grp is None:
                pending_admin_actions.pop(chat_id, None)
                await _send_html_safe(message, "⚠️ Chat was already deleted.")
                return True
            field = pending.field_name
            if field == "name":
                updated = replace(grp, name=cleaned[:120])
            elif field == "model":
                updated = replace(grp, model=None if cleaned == "-" else cleaned)
            elif field == "sysprompt":
                updated = replace(grp, system_prompt=None if cleaned == "-" else cleaned)
            elif field == "dir":
                candidate = Path(cleaned.strip('"').strip("'")).expanduser().resolve()
                if not candidate.exists():
                    pending.pending_mkdir_path = candidate
                    pending.created_at = time.monotonic()
                    cb_prefix = "adm" if pending.is_admin_view else "cfg"
                    await _send_html_safe(
                        message,
                        f"📁 Folder <code>{html.escape(str(candidate))}</code> does not exist yet.\n"
                        "Create it automatically?",
                        reply_markup=InlineKeyboardMarkup(
                            inline_keyboard=[
                                [InlineKeyboardButton(text="📁 Create folder & save", callback_data=f"{cb_prefix}:add_mkdir")],
                                [InlineKeyboardButton(text="↩️ Cancel", callback_data=f"{cb_prefix}:p:{grp.chat_id}")],
                            ]
                        ),
                    )
                    return True
                if not candidate.is_dir():
                    await _send_html_safe(
                        message,
                        f"❌ Path is not a directory: <code>{html.escape(str(candidate))}</code>",
                    )
                    return True
                updated = replace(grp, allow_computer_access=True, working_dir=candidate)
            else:
                pending_admin_actions.pop(chat_id, None)
                return True

            try:
                config.upsert_group(updated)
            except ValueError as exc:
                await _send_html_safe(
                    message,
                    f"❌ Failed to save chat settings: <code>{html.escape(str(exc))}</code>",
                )
                return True
            if field in {"dir", "model", "sysprompt"}:
                await _restart_chat_worker_after_settings_change(updated.chat_id, unrestricted=False)
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_chat_detail_view(updated, is_admin_view=pending.is_admin_view)
            with contextlib.suppress(Exception):
                await _edit_html_safe(pending.menu_message, text, reply_markup=kb)
            await _send_html_safe(
                message,
                f"✅ <b>Chat «{html.escape(updated.name)}» updated.</b>",
                reply_markup=_ok_dismiss_keyboard(),
            )
            return True

        if pending.kind == "add_chat_id":
            try:
                cid = int(cleaned)
            except ValueError:
                await _send_html_safe(
                    message,
                    "❌ Enter an integer: negative <code>-100...</code> (supergroup) or positive User ID (private chat).",
                )
                return True
            if cid == 0:
                await _send_html_safe(
                    message,
                    "❌ Chat ID cannot be <code>0</code>.",
                )
                return True
            if cid > 0 and config.is_admin(cid):
                await _send_html_safe(
                    message,
                    f"⚠️ Chat ID <code>{cid}</code> already belongs to Admin DM.",
                )
                return True
            if config.get_group(cid) is not None:
                await _send_html_safe(
                    message,
                    f"⚠️ Chat <code>{cid}</code> is already in the chat list.",
                )
                return True
            type_label = "private chat" if cid > 0 else "supergroup"
            pending.draft_chat_id = cid
            pending.kind = "add_name"
            pending.created_at = time.monotonic()
            await _send_html_safe(
                message,
                "➕ <b>New Chat — Step 2/3</b>\n\n"
                f"• Chat ID: <code>{cid}</code>\n"
                f"• Type: <b>{type_label}</b>\n"
                "Enter a clear name for this chat (e.g. <code>My App</code> or a username):",
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[[InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:chats")]]
                ),
            )
            return True

        if pending.kind == "add_name" and pending.draft_chat_id is not None:
            pending.draft_name = cleaned[:120]
            pending.kind = "add_mode_wait"
            pending.created_at = time.monotonic()
            text, kb = render_add_chat_step_mode(pending.draft_chat_id, pending.draft_name)
            await _send_html_safe(message, text, reply_markup=kb)
            return True

        if pending.kind == "add_dir" and pending.draft_chat_id is not None:
            candidate = Path(cleaned.strip('"').strip("'")).expanduser().resolve()
            if not candidate.exists():
                pending.pending_mkdir_path = candidate
                pending.created_at = time.monotonic()
                await _send_html_safe(
                    message,
                    f"📁 Folder <code>{html.escape(str(candidate))}</code> does not exist yet.\n"
                    "Create it automatically?",
                    reply_markup=InlineKeyboardMarkup(
                        inline_keyboard=[
                            [InlineKeyboardButton(text="📁 Create folder & save", callback_data="adm:add_mkdir")],
                            [InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:chats")],
                        ]
                    ),
                )
                return True
            if not candidate.is_dir():
                await _send_html_safe(
                    message,
                    f"❌ Path is not a directory: <code>{html.escape(str(candidate))}</code>",
                )
                return True
            fallback_name = f"Chat {pending.draft_chat_id}" if pending.draft_chat_id > 0 else f"Group {pending.draft_chat_id}"
            new_grp = GroupConfig(
                chat_id=pending.draft_chat_id,
                name=pending.draft_name or fallback_name,
                allow_computer_access=True,
                working_dir=candidate,
            )
            try:
                config.upsert_group(new_grp)
            except ValueError as exc:
                await _send_html_safe(message, f"❌ Failed to save chat: <code>{html.escape(str(exc))}</code>")
                return True
            unauth_groups.pop(new_grp.chat_id, None)
            pending_admin_actions.pop(chat_id, None)
            text, kb = _build_chat_detail_view(new_grp)
            await _send_html_safe(message, text, reply_markup=kb)
            return True

        return False

    # ── File / Photo Uploads -> Antigravity ACP ──────────────────────────────

    @router.message(F.document)
    async def handle_document(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        _, thread_id, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_msg(message)
        root = await _require_computer_access_msg(message, group_cfg)
        if root is None:
            return
        doc = message.document
        if doc is None or message.bot is None:
            return
        default_name = doc.file_name or f"doc_{doc.file_unique_id}"
        if await _handle_pending_fs_upload(message, doc, default_name):
            return
        base_dir = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm) if is_admin_dm else root
        upload_dir = base_dir / ".telegram_uploads" / ("admin" if is_admin_dm else str(thread_id or 0))
        upload_dir.mkdir(parents=True, exist_ok=True)
        filename = _safe_filename(default_name)
        dest = upload_dir / f"{int(time.time())}_{filename}"
        try:
            await message.bot.download(doc, destination=dest)
        except Exception as exc:
            logger.warning("Failed to download document %s: %s", default_name, exc)
            await _send_html_safe(
                message,
                f"❌ <b>Failed to download file from Telegram:</b>\n"
                f"<code>{html.escape(str(exc)[:300])}</code>\n"
                "<i>Telegram Bot API file download limit is 20 MB.</i>",
            )
            return

        rel_dest = str(dest) if is_admin_dm else _rel_display(root, dest)
        caption = (message.caption or "").strip()
        if caption:
            prompt = (
                f"The user sent a file saved at: {rel_dest}\n\n"
                f"User task:\n{caption}"
            )
            await _execute_gemini_prompt(message, prompt)
        else:
            await _send_html_safe(
                message,
                f"📥 File saved: <code>{html.escape(rel_dest)}</code>\n"
                "Send instructions on what to do with this file (or add a caption when uploading).",
            )

    @router.message(F.photo)
    async def handle_photo(message: Message) -> None:
        ctx = _ctx(message)
        if ctx is None:
            return
        _, thread_id, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_msg(message)
        root = await _require_computer_access_msg(message, group_cfg)
        if root is None:
            return
        if not message.photo or message.bot is None:
            return
        photo = message.photo[-1]
        default_photo_name = f"photo_{photo.file_unique_id}.jpg"
        if await _handle_pending_fs_upload(message, photo, default_photo_name):
            return
        base_dir = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm) if is_admin_dm else root
        upload_dir = base_dir / ".telegram_uploads" / ("admin" if is_admin_dm else str(thread_id or 0))
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / f"{int(time.time())}_{photo.file_unique_id}.jpg"
        try:
            await message.bot.download(photo, destination=dest)
        except Exception as exc:
            logger.warning("Failed to download photo %s: %s", photo.file_unique_id, exc)
            await _send_html_safe(
                message,
                f"❌ <b>Failed to download image from Telegram:</b>\n"
                f"<code>{html.escape(str(exc)[:300])}</code>",
            )
            return

        rel_dest = str(dest) if is_admin_dm else _rel_display(root, dest)
        caption = (message.caption or "").strip()
        prompt = (
            f"The user sent an image saved at: {rel_dest}\n\n"
            f"User task:\n{caption or 'Analyze this image in the context of the project.'}"
        )
        await _execute_gemini_prompt(message, prompt)

    _AUDIO_MIME_EXTENSIONS: dict[str, str] = {
        "audio/ogg": ".ogg",
        "audio/opus": ".opus",
        "audio/mpeg": ".mp3",
        "audio/mp3": ".mp3",
        "audio/mp4": ".m4a",
        "audio/m4a": ".m4a",
        "audio/x-m4a": ".m4a",
        "audio/wav": ".wav",
        "audio/x-wav": ".wav",
        "audio/flac": ".flac",
        "audio/aac": ".aac",
        "audio/webm": ".webm",
    }

    def _audio_extension_for(mime_type: str | None, fallback: str = ".ogg") -> str:
        if mime_type:
            cleaned = mime_type.split(";", 1)[0].strip().lower()
            if cleaned in _AUDIO_MIME_EXTENSIONS:
                return _AUDIO_MIME_EXTENSIONS[cleaned]
        return fallback

    async def _handle_audio_like_message(
        message: Message,
        *,
        media: object,
        is_voice: bool,
        default_filename: str,
        mime_type: str,
        duration: int | None = None,
        title: str | None = None,
        performer: str | None = None,
    ) -> None:
        ctx = _ctx(message)
        if ctx is None or message.bot is None:
            return
        _, thread_id, session_key, group_cfg = ctx
        is_admin_dm = _is_admin_dm_msg(message)
        has_disk_access = is_admin_dm or (group_cfg.allow_computer_access and group_cfg.working_dir is not None)

        if has_disk_access and await _handle_pending_fs_upload(message, media, default_filename):
            return

        if _is_session_running(session_key):
            await message.answer(
                "⏳ A request is already running in this chat.\n"
                "Please wait for it to finish or send /cancel."
            )
            return

        caption = (message.caption or "").strip()
        meta_parts: list[str] = []
        if performer:
            meta_parts.append(f"performer: {performer}")
        if title:
            meta_parts.append(f"title: {title}")
        if duration is not None:
            meta_parts.append(f"duration: {duration}s")

        if has_disk_access:
            root = group_cfg.working_dir
            assert root is not None
            base_dir = _effective_cwd_for(group_cfg, session_key, is_admin_dm=is_admin_dm) if is_admin_dm else root
            upload_dir = base_dir / ".telegram_uploads" / ("admin" if is_admin_dm else str(thread_id or 0))
            upload_dir.mkdir(parents=True, exist_ok=True)
            filename = _safe_filename(default_filename)
            dest = upload_dir / f"{int(time.time())}_{filename}"
            try:
                await message.bot.download(media, destination=dest)
            except Exception as exc:
                logger.warning("Failed to download audio/voice %s: %s", default_filename, exc)
                await _send_html_safe(
                    message,
                    f"❌ <b>Failed to download audio from Telegram:</b>\n"
                    f"<code>{html.escape(str(exc)[:300])}</code>\n"
                    "<i>Telegram Bot API file download limit is 20 MB.</i>",
                )
                return

            raw_bytes = dest.read_bytes()
            data_b64 = (
                base64.b64encode(raw_bytes).decode("ascii")
                if raw_bytes and len(raw_bytes) <= MAX_INLINE_AUDIO_BYTES
                else ""
            )
            attachment = AudioAttachment(data_b64=data_b64, mime_type=mime_type, file_path=dest)
            rel_dest = str(dest) if is_admin_dm else _rel_display(root, dest)
            meta_parts.append(f"saved at: {rel_dest}")
            meta_suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
            if is_voice:
                task_line = (
                    f"Additional user caption:\n{caption}\n\n"
                    "Listen to the voice message (using read_file if audio is not attached inline) "
                    "and respond directly to the user's request."
                    if caption
                    else "Listen to this voice message (using read_file if audio is not attached inline) "
                    "and respond directly to the user's spoken request."
                )
                prompt = f"The user sent a voice message{meta_suffix}.\n\n{task_line}"
            else:
                task_line = (
                    caption
                    or "Listen to and analyze this audio file (using read_file if audio is not attached inline) in the context of the project."
                )
                prompt = f"The user sent an audio file{meta_suffix}.\n\nUser task:\n{task_line}"
            await _execute_gemini_prompt(message, prompt, audio_attachments=(attachment,))
            return

        # Chat-only mode: download strictly into memory (never touch workspace disk)
        buf = io.BytesIO()
        try:
            await message.bot.download(media, destination=buf)
        except Exception as exc:
            logger.warning("Failed to download chat-only audio/voice %s: %s", default_filename, exc)
            await _send_html_safe(
                message,
                f"❌ <b>Failed to download audio from Telegram:</b>\n"
                f"<code>{html.escape(str(exc)[:300])}</code>",
            )
            return

        raw_bytes = buf.getvalue()
        if not raw_bytes:
            await _send_html_safe(message, "❌ Downloaded audio file is empty.")
            return
        if len(raw_bytes) > MAX_INLINE_AUDIO_BYTES:
            limit_mb = MAX_INLINE_AUDIO_BYTES // (1024 * 1024)
            await _send_html_safe(
                message,
                f"⚠️ Audio file is too large for chat-only mode (max {limit_mb} MB).",
            )
            return

        attachment = AudioAttachment(
            data_b64=base64.b64encode(raw_bytes).decode("ascii"),
            mime_type=mime_type,
            file_path=None,
        )
        meta_suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""
        if is_voice:
            task_line = (
                f"Additional user caption:\n{caption}\n\n"
                "Listen to the attached voice message and respond directly to the user's request."
                if caption
                else "Listen to the attached voice message and respond directly to the user's spoken request."
            )
            prompt = f"The user sent a voice message{meta_suffix}.\n\n{task_line}"
        else:
            task_line = caption or "Listen to and analyze the attached audio file."
            prompt = f"The user sent an audio file{meta_suffix}.\n\nUser task:\n{task_line}"
        await _execute_gemini_prompt(message, prompt, audio_attachments=(attachment,))

    @router.message(F.voice)
    async def handle_voice(message: Message) -> None:
        voice = message.voice
        if voice is None:
            return
        mime_type = (voice.mime_type or "audio/ogg").split(";", 1)[0].strip() or "audio/ogg"
        ext = _audio_extension_for(mime_type, fallback=".ogg")
        default_name = f"voice_{voice.file_unique_id}{ext}"
        await _handle_audio_like_message(
            message,
            media=voice,
            is_voice=True,
            default_filename=default_name,
            mime_type=mime_type,
            duration=voice.duration,
        )

    @router.message(F.audio)
    async def handle_audio(message: Message) -> None:
        audio = message.audio
        if audio is None:
            return
        mime_type = (audio.mime_type or "audio/mpeg").split(";", 1)[0].strip() or "audio/mpeg"
        ext = _audio_extension_for(mime_type, fallback=".mp3")
        default_name = audio.file_name or f"audio_{audio.file_unique_id}{ext}"
        await _handle_audio_like_message(
            message,
            media=audio,
            is_voice=False,
            default_filename=default_name,
            mime_type=mime_type,
            duration=audio.duration,
            title=audio.title,
            performer=audio.performer,
        )

    # ── Plain Text Messages -> Antigravity ACP ───────────────────────────────

    @router.message(F.text)
    async def handle_text_prompt(message: Message) -> None:
        nonlocal cached_bot_username
        text = (message.text or "").strip()
        if not text:
            return
        # Handle pending admin/file-browser inputs first so Unix paths like /home/user/proj work
        if await _handle_pending_admin_input(message, message.text or text):
            return
        if await _handle_pending_fs_input(message, message.text or text):
            return
        # Handle slash commands: forward native Antigravity commands, reject unknown ones
        if text.startswith("/"):
            first_token = text.split()[0]
            base_cmd = first_token.split("@", 1)[0].lower()
            if "@" in first_token:
                target_bot = first_token.split("@", 1)[1].lower()
                if cached_bot_username is None and message.bot is not None:
                    with contextlib.suppress(Exception):
                        me = await message.bot.get_me()
                        cached_bot_username = (me.username or "").lower()
                if cached_bot_username and target_bot != cached_bot_username:
                    return
            if base_cmd in NATIVE_AGY_SLASH_COMMANDS:
                ctx = _ctx(message)
                if ctx is not None and (_is_admin_dm_msg(message) or ctx[3].allow_computer_access):
                    rest = text[len(first_token):].lstrip()
                    forwarded = f"{base_cmd} {rest}".strip()
                    mode_override = "plan" if base_cmd == "/plan" else None
                    await _execute_gemini_prompt(message, forwarded, approval_mode_override=mode_override)
                    return
            await message.answer("❓ Unknown command.")
            return
        await _execute_gemini_prompt(message, text)

    return router
