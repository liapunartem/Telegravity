from __future__ import annotations

import html
from collections.abc import Collection, Mapping
from pathlib import Path

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from acp_runner import AcpWorkerInfo, PermissionRequest
from config import GroupConfig, RuntimeSettings

COMMON_MODELS = (
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
)


def _permission_icon(kind: str, option_id: str) -> str:
    low = f"{kind} {option_id}".lower()
    if "allow_always" in low or ("always" in low and "allow" in low):
        return "♾️"
    if "allow" in low or "approve" in low:
        return "✅"
    if "reject_always" in low or ("always" in low and ("reject" in low or "deny" in low)):
        return "🚫"
    if "reject" in low or "deny" in low:
        return "❌"
    return "🔘"


def _chat_type_badge(chat_id: int) -> tuple[str, str]:
    if chat_id > 0:
        return "👤", "private chat"
    return "👥", "supergroup"


def _format_worker_lines(worker: AcpWorkerInfo | None) -> list[str]:
    if worker is None:
        return ["• ACP worker: ⚪ <i>not running (0 RAM)</i>"]
    mode_tag = "🔒 sandbox" if worker.sandbox else "🔓 full PC"
    return [
        f"• ACP worker: 🟢 <code>PID {worker.pid or '?'}</code> · {mode_tag}",
        (
            f"• Active tasks: <code>{worker.active_turns}</code> · "
            f"loaded sessions: <code>{worker.loaded_sessions}</code> · "
            f"idle: <code>{int(worker.idle_seconds)}s</code>"
        ),
    ]


def render_acp_permission_prompt(
    token: str,
    req: PermissionRequest,
) -> tuple[str, InlineKeyboardMarkup]:
    """Renders an interactive Telegram approval card for an ACP `session/request_permission`."""
    lines = [
        "🔐 <b>Permission Request (Antigravity ACP)</b>",
        "",
        f"• Action: <b>{html.escape(req.title)}</b>",
    ]
    if req.kind:
        lines.append(f"• Kind: <code>{html.escape(req.kind)}</code>")
    if req.summary:
        lines.append(f"<pre>{html.escape(req.summary[:1200])}</pre>")

    rows: list[list[InlineKeyboardButton]] = []
    for idx, opt in enumerate(req.options):
        icon = _permission_icon(opt.kind, opt.option_id)
        label = f"{icon} {opt.name}"[:60]
        rows.append(
            [
                InlineKeyboardButton(
                    text=label,
                    callback_data=f"acp:perm:{token}:{idx}",
                )
            ]
        )

    rows.append(
        [
            InlineKeyboardButton(
                text="🛑 Cancel",
                callback_data=f"acp:perm:{token}:cancel",
            ),
        ]
    )

    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_plan_approval_keyboard(token: str) -> InlineKeyboardMarkup:
    """Inline buttons attached under a plan .md document for one-tap execution or rejection."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Approve Plan",
                    callback_data=f"plan:approve:{token}",
                ),
                InlineKeyboardButton(
                    text="❌ Reject Plan",
                    callback_data=f"plan:reject:{token}",
                ),
            ]
        ]
    )


def render_admin_home(
    *,
    chats_count: int,
    acp_workers_count: int,
    acp_running_count: int,
) -> tuple[str, InlineKeyboardMarkup]:
    lines = [
        "🛠 <b>Admin Panel</b>",
        "",
        f"💬 <b>Total chats:</b> <code>{chats_count}</code> (including Admin DM)",
        f"🔋 <b>Active ACP workers:</b> <code>{acp_workers_count}</code> · running tasks: <code>{acp_running_count}</code>",
        "",
        "<i>Open «💬 Chats» (/chats) to configure any chat (supergroup, private chat, or Admin DM) and manage its ACP worker.</i>",
    ]

    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=f"💬 Chats ({chats_count})", callback_data="adm:chats"),
                InlineKeyboardButton(text="➕ Add Chat", callback_data="adm:add"),
            ],
            [
                InlineKeyboardButton(text="🔁 Restart Bot", callback_data="adm:restart"),
                InlineKeyboardButton(text="🔄 Refresh", callback_data="adm:home"),
            ],
        ]
    )
    return "\n".join(lines), kb


def render_restart_confirm(
    *,
    delay_seconds: int = 10,
    acp_running_count: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    lines = [
        "🔁 <b>Restart Telegravity Bot</b>",
        "",
        f"• A new terminal tab/window will open with a <code>{delay_seconds}s</code> countdown.",
        "• The current bot process will stop gracefully (and be force-closed if needed before the new process starts).",
        "• You will receive a confirmation message in this chat once the new process is up.",
    ]
    if acp_running_count > 0:
        lines.append("")
        lines.append(
            f"⚠️ <b>Warning:</b> there are <code>{acp_running_count}</code> active agent task(s) — they will be interrupted."
        )
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"✅ Restart ({delay_seconds}s)",
                    callback_data=f"adm:restart:confirm:{delay_seconds}",
                ),
            ],
            [
                InlineKeyboardButton(text="⬅️ Cancel", callback_data="adm:home"),
            ],
        ]
    )
    return "\n".join(lines), kb


CHATS_PER_PAGE = 15


def render_chats_list(
    groups: Mapping[int, GroupConfig],
    *,
    admin_chat_id: int,
    page: int = 0,
    per_page: int = CHATS_PER_PAGE,
) -> tuple[str, InlineKeyboardMarkup]:
    sorted_groups = sorted(groups.values(), key=lambda g: g.name.lower())
    total_pages = max(1, (len(sorted_groups) + per_page - 1) // per_page)
    safe_page = max(0, min(page, total_pages - 1))
    start = safe_page * per_page
    page_groups = sorted_groups[start : start + per_page]

    header = "💬 <b>Chats</b>" if total_pages == 1 else f"💬 <b>Chats</b> (page {safe_page + 1}/{total_pages})"
    lines = [
        header,
        "",
        f"🛠 <b>Admin DM</b> · <i>admin panel</i>\n   └ <code>{admin_chat_id}</code>",
    ]
    rows: list[list[InlineKeyboardButton]] = [
        [InlineKeyboardButton(text="🛠 Admin DM · admin panel", callback_data="adm:dm")]
    ]

    for grp in page_groups:
        type_icon, type_label = _chat_type_badge(grp.chat_id)
        access_icon = "💻" if grp.allow_computer_access else "💬"
        dir_hint = f" · <code>{html.escape(str(grp.working_dir))}</code>" if grp.working_dir else ""
        lines.append(
            f"{type_icon} <b>{html.escape(grp.name)}</b> · <i>{type_label}</i>\n"
            f"   └ {access_icon} <code>{grp.chat_id}</code>{dir_hint}"
        )
        btn_text = f"{type_icon} {grp.name[:26]} · {type_label}"
        rows.append([InlineKeyboardButton(text=btn_text, callback_data=f"adm:p:{grp.chat_id}")])

    if total_pages > 1:
        pager: list[InlineKeyboardButton] = []
        if safe_page > 0:
            pager.append(InlineKeyboardButton(text="⬅️", callback_data=f"adm:chats:{safe_page - 1}"))
        pager.append(InlineKeyboardButton(text=f"{safe_page + 1}/{total_pages}", callback_data="fs:noop"))
        if safe_page + 1 < total_pages:
            pager.append(InlineKeyboardButton(text="➡️", callback_data=f"adm:chats:{safe_page + 1}"))
        rows.append(pager)

    rows.append(
        [
            InlineKeyboardButton(text="➕ Add Chat", callback_data="adm:add"),
            InlineKeyboardButton(text="⬅️ Back", callback_data="adm:home"),
        ]
    )
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_admin_dm_detail(
    *,
    admin_chat_id: int,
    runtime: RuntimeSettings,
    dm_cwd: Path,
    session_id: str | None,
    worker: AcpWorkerInfo | None,
    default_model: str | None,
    default_effort: str | None,
    default_approval_mode: str,
    is_busy: bool = False,
) -> tuple[str, InlineKeyboardMarkup]:
    dm_model = runtime.admin_model or f"{default_model or 'CLI'} (default)"
    dm_effort = runtime.admin_effort or f"{default_effort or 'CLI'} (default)"
    dm_mode = runtime.admin_approval_mode or f"{default_approval_mode} (default)"
    dm_resp_label = "📄 .md File" if runtime.admin_response_mode == "file" else "💬 Message"
    sid_line = f"<code>{html.escape(session_id)}</code>" if session_id else "<i>not created yet</i>"

    lines = [
        "🛠 <b>Admin DM · admin panel</b>",
        "",
        f"• Chat ID: <code>{admin_chat_id}</code>",
        "• Type: <b>admin panel</b>",
        "• Access mode: 🔓 <b>Full PC access</b>",
        f"• Working directory: <code>{html.escape(str(dm_cwd))}</code>",
        f"• Approval mode: <code>{html.escape(dm_mode)}</code>",
        f"• Response format: <b>{dm_resp_label}</b>",
        f"• Model: <code>{html.escape(dm_model)}</code>",
        f"• Effort: <code>{html.escape(dm_effort)}</code>",
        f"• Session: {sid_line}",
        *_format_worker_lines(worker),
    ]
    if is_busy:
        lines.append("")
        lines.append("🔒 <i>A task is currently running — settings changes are locked until completion.</i>")

    resp_btn_text = (
        "💬 Responses: message"
        if runtime.admin_response_mode == "file"
        else "📄 Responses: .md file"
    )
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(text="📂 Change Folder", callback_data="adm:dm_cwd"),
            InlineKeyboardButton(text="🛡 Approval Mode", callback_data="adm:dm_mode"),
        ],
        [
            InlineKeyboardButton(text="🧠 Model", callback_data="adm:dm_model"),
            InlineKeyboardButton(text="🎯 Effort", callback_data="adm:dm_effort"),
        ],
        [
            InlineKeyboardButton(text=resp_btn_text, callback_data="adm:dm_resp"),
            InlineKeyboardButton(text="🆕 Reset Session", callback_data="adm:dm_new"),
        ],
        [
            InlineKeyboardButton(text="🛑 Stop ACP", callback_data="adm:acp_stop:admin"),
            InlineKeyboardButton(text="🔄 Restart ACP", callback_data="adm:acp_restart:admin"),
        ],
        [
            InlineKeyboardButton(text="🔄 Refresh", callback_data="adm:dm"),
            InlineKeyboardButton(text="⬅️ Chats", callback_data="adm:chats"),
        ],
    ]
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_chat_detail(
    group: GroupConfig,
    *,
    default_model: str | None,
    default_effort: str | None,
    default_approval_mode: str,
    default_timeout: int,
    worker: AcpWorkerInfo | None = None,
    session_ids: Collection[str] = (),
    is_busy: bool = False,
    is_admin_view: bool = True,
) -> tuple[str, InlineKeyboardMarkup]:
    type_icon, type_label = _chat_type_badge(group.chat_id)
    access_label = "💻 Agent (PC folder)" if group.allow_computer_access else "💬 Chat-only"
    model_val = group.model or f"{default_model or 'CLI'} (default)"
    effort_val = group.effort or f"{default_effort or 'CLI'} (default)"
    mode_val = group.approval_mode or f"{default_approval_mode} (default)"
    timeout_val = group.timeout_seconds or default_timeout
    resp_label = "📄 .md File" if group.response_mode == "file" else "💬 Message"
    sys_preview = (
        html.escape(group.system_prompt[:120] + ("…" if len(group.system_prompt) > 120 else ""))
        if group.system_prompt
        else "<i>not set</i>"
    )
    sid_list = list(session_ids)
    if group.is_private:
        session_line = (
            f"• Session: <code>{html.escape(sid_list[0])}</code>"
            if sid_list
            else "• Session: <i>not created yet</i>"
        )
    else:
        session_line = f"• Pinned topic sessions: <code>{len(sid_list)}</code>"

    lines = [
        f"{type_icon} <b>{html.escape(group.name)} · {type_label}</b>",
        "",
        f"• Chat ID: <code>{group.chat_id}</code>",
        f"• Type: <b>{type_label}</b>",
        f"• Access mode: <b>{access_label}</b>",
    ]
    if group.allow_computer_access:
        lines.append(
            f"• Working directory: <code>{html.escape(str(group.working_dir or 'not set'))}</code>"
        )
        lines.append(f"• Approval mode: <code>{html.escape(mode_val)}</code>")
        if is_admin_view:
            lines.append(
                f"• User /settings: {'🔒 locked' if group.lock_settings else '🔓 unlocked'}"
            )
    lines.extend(
        [
            f"• Model: <code>{html.escape(model_val)}</code>",
            f"• Effort: <code>{html.escape(effort_val)}</code>",
            f"• Response format: <b>{resp_label}</b>",
            f"• Timeout: <code>{timeout_val}s</code>",
            f"• System prompt: {sys_preview}",
            session_line,
            *_format_worker_lines(worker),
        ]
    )
    if is_busy:
        lines.append("")
        lines.append("🔒 <i>A task is currently running — settings changes are locked until completion.</i>")

    cid = group.chat_id
    prefix = "adm" if is_admin_view else "cfg"
    reset_label = "🆕 Reset Session" if group.is_private else "🆕 Reset Sessions"
    resp_btn_text = (
        "💬 Responses: message"
        if group.response_mode == "file"
        else "📄 Responses: .md file"
    )
    rows: list[list[InlineKeyboardButton]] = []
    if is_admin_view:
        rows.append(
            [
                InlineKeyboardButton(text="✏️ Rename", callback_data=f"{prefix}:pe:{cid}:name"),
                InlineKeyboardButton(
                    text=("💬 Switch to chat-only" if group.allow_computer_access else "💻 Enable PC access"),
                    callback_data=f"adm:pt:{cid}:access",
                ),
            ]
        )
        if group.allow_computer_access:
            rows.append(
                [
                    InlineKeyboardButton(text="📂 Change Folder", callback_data=f"{prefix}:pe:{cid}:dir"),
                    InlineKeyboardButton(text="🛡 Approval Mode", callback_data=f"{prefix}:pt:{cid}:mode"),
                ]
            )
            rows.append(
                [
                    InlineKeyboardButton(
                        text=("🔓 Unlock /settings" if group.lock_settings else "🔒 Lock /settings"),
                        callback_data=f"adm:pt:{cid}:lock",
                    ),
                ]
            )
        rows.append(
            [
                InlineKeyboardButton(text="🧠 Model", callback_data=f"{prefix}:pm:{cid}"),
                InlineKeyboardButton(text="🎯 Effort", callback_data=f"{prefix}:pt:{cid}:effort"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="⏱ Timeout", callback_data=f"{prefix}:pt:{cid}:timeout"),
                InlineKeyboardButton(text="📝 System Prompt", callback_data=f"{prefix}:pe:{cid}:sysprompt"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text=resp_btn_text, callback_data=f"{prefix}:pt:{cid}:resp"),
                InlineKeyboardButton(text=reset_label, callback_data=f"{prefix}:reset:{cid}"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="🛑 Stop ACP", callback_data=f"adm:acp_stop:{cid}"),
                InlineKeyboardButton(text="🔄 Restart ACP", callback_data=f"adm:acp_restart:{cid}"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="🔄 Refresh", callback_data=f"adm:p:{cid}"),
                InlineKeyboardButton(text="🗑 Delete Chat", callback_data=f"adm:pdel:{cid}"),
                InlineKeyboardButton(text="⬅️ Chats", callback_data="adm:chats"),
            ]
        )
    else:
        rows.append(
            [
                InlineKeyboardButton(text="🧠 Model", callback_data=f"cfg:pm:{cid}"),
                InlineKeyboardButton(text="🎯 Effort", callback_data=f"cfg:pt:{cid}:effort"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="🛡 Approval Mode", callback_data=f"cfg:pt:{cid}:mode"),
                InlineKeyboardButton(text="📝 System Prompt", callback_data=f"cfg:pe:{cid}:sysprompt"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text=resp_btn_text, callback_data=f"cfg:pt:{cid}:resp"),
                InlineKeyboardButton(text="⏱ Timeout", callback_data=f"cfg:pt:{cid}:timeout"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text=reset_label, callback_data=f"cfg:reset:{cid}"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(text="🔄 Refresh", callback_data=f"cfg:p:{cid}"),
                InlineKeyboardButton(text="✖️ Close", callback_data="fs:close"),
            ]
        )
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_model_picker(
    *,
    target_prefix: str,
    current_model: str | None,
    back_callback: str,
    title: str,
) -> tuple[str, InlineKeyboardMarkup]:
    lines = [
        f"🧠 <b>{html.escape(title)}</b>",
        f"Current: <code>{html.escape(current_model or 'default')}</code>",
        "",
        "Select a model or enter a custom model ID:",
    ]
    rows: list[list[InlineKeyboardButton]] = []
    for model_name in COMMON_MODELS:
        mark = "✅ " if current_model == model_name else ""
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{mark}{model_name}",
                    callback_data=f"{target_prefix}:{model_name}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text=("✅ Default" if current_model is None else "Default"),
                callback_data=f"{target_prefix}:default",
            ),
            InlineKeyboardButton(
                text="✏️ Enter Custom",
                callback_data=f"{target_prefix}:custom",
            ),
        ]
    )
    rows.append([InlineKeyboardButton(text="⬅️ Back", callback_data=back_callback)])
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_add_chat_step_chat_id(
    recent_unauth_chats: Mapping[int, str],
) -> tuple[str, InlineKeyboardMarkup]:
    lines = [
        "➕ <b>New Chat — Step 1/3</b>",
        "",
        "Enter the <code>chat_id</code> of a supergroup (negative, e.g. <code>-1001234567890</code>) "
        "or a private chat (positive User ID, e.g. <code>123456789</code>).",
        "<i>Tip: send /status in the target chat or supergroup — it will automatically appear below.</i>",
    ]
    rows: list[list[InlineKeyboardButton]] = []
    if recent_unauth_chats:
        lines.append("")
        lines.append("<b>Recently detected unauthorized chats:</b>")
        for cid, title in list(recent_unauth_chats.items())[:8]:
            icon, label = _chat_type_badge(cid)
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"{icon} {title[:22]} · {label}",
                        callback_data=f"adm:add_pick:{cid}",
                    )
                ]
            )
    rows.append([InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:chats")])
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_add_chat_step_mode(
    chat_id: int,
    name: str,
) -> tuple[str, InlineKeyboardMarkup]:
    type_icon, type_label = _chat_type_badge(chat_id)
    lines = [
        "➕ <b>New Chat — Step 3/3</b>",
        "",
        f"• Chat ID: <code>{chat_id}</code>",
        f"• Type: {type_icon} <b>{type_label}</b>",
        f"• Name: <b>{html.escape(name)}</b>",
        "",
        "Select the access mode for this chat:",
    ]
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="💻 Full Agent (PC working directory)",
                    callback_data="adm:add_mode:agent",
                )
            ],
            [
                InlineKeyboardButton(
                    text="💬 Chat-only (no computer access)",
                    callback_data="adm:add_mode:chat",
                )
            ],
            [InlineKeyboardButton(text="↩️ Cancel", callback_data="adm:chats")],
        ]
    )
    return "\n".join(lines), kb
