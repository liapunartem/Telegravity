from __future__ import annotations

import html
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from aiogram import BaseMiddleware
from aiogram.enums import ChatMemberStatus, ChatType, ParseMode
from aiogram.types import CallbackQuery, Chat, Message, TelegramObject

from config import Config, GroupConfig

logger = logging.getLogger(__name__)

ADMIN_CACHE_TTL_SECONDS = 60.0
MAX_RECENT_UNAUTH_GROUPS = 100
ADMIN_STATUSES = {ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR}


def _extract_command(text: str | None) -> str:
    if not text:
        return ""
    first = text.strip().split()[0].lower()
    if not first.startswith("/"):
        return ""
    return first.split("@", 1)[0]


def _chat_display_title(chat: Chat, user: Any | None = None) -> str:
    if getattr(chat, "type", None) == ChatType.PRIVATE or chat.id > 0:
        parts: list[str] = []
        full_name = getattr(chat, "full_name", None) or (
            getattr(user, "full_name", None) if user is not None else None
        )
        first_name = getattr(chat, "first_name", None) or (
            getattr(user, "first_name", None) if user is not None else None
        )
        last_name = getattr(chat, "last_name", None) or (
            getattr(user, "last_name", None) if user is not None else None
        )
        username = getattr(chat, "username", None) or (
            getattr(user, "username", None) if user is not None else None
        )
        if full_name and str(full_name).strip():
            parts.append(str(full_name).strip())
        elif first_name or last_name:
            combined = " ".join(
                p for p in (str(first_name or "").strip(), str(last_name or "").strip()) if p
            )
            if combined:
                parts.append(combined)
        if username and str(username).strip():
            uname = f"@{str(username).strip().lstrip('@')}"
            if uname not in " ".join(parts):
                parts.append(uname)
        return " ".join(parts).strip() or f"Chat {chat.id}"
    return (chat.title or f"Group {chat.id}").strip()


def _format_group_config_snippet(chat: Chat, user: Any | None = None) -> str:
    title = _chat_display_title(chat, user=user)
    chat_only_obj = {
        "chat_id": chat.id,
        "name": title,
        "allow_computer_access": False,
        "model": "gemini-4-neon",
        "effort": "medium",
    }
    agent_obj = {
        "chat_id": chat.id,
        "name": title,
        "allow_computer_access": True,
        "working_dir": "C:\\Path\\To\\Workspace",
        "model": "gemini-4-argon",
        "effort": "high",
        "approval_mode": "default",
    }
    return (
        json.dumps(chat_only_obj, ensure_ascii=False, indent=2)
        + "\n\n// Or a full agent with access limited to working_dir:\n"
        + json.dumps(agent_obj, ensure_ascii=False, indent=2)
    )


class GroupAuthMiddleware(BaseMiddleware):
    """Restricts bot access to Admin DM and authorized Telegram chats (supergroups & private chats)."""

    def __init__(
        self,
        groups_or_config: Config | Mapping[int, GroupConfig],
        groups_config_path: Path | None = None,
        *,
        require_bot_admin: bool = True,
        admin_user_ids: frozenset[int] | set[int] | None = None,
        recent_unauth_groups: dict[int, str] | None = None,
    ) -> None:
        if isinstance(groups_or_config, Config):
            self._config: Config | None = groups_or_config
            self._static_groups: Mapping[int, GroupConfig] = groups_or_config.groups
            cfg_path = groups_config_path or groups_or_config.groups_config_path
            self._admin_user_ids: frozenset[int] = (
                frozenset(admin_user_ids)
                if admin_user_ids is not None
                else groups_or_config.admin_user_ids
            )
        else:
            self._config = None
            self._static_groups = groups_or_config
            cfg_path = groups_config_path
            self._admin_user_ids = frozenset(admin_user_ids) if admin_user_ids is not None else frozenset()
        self._config_label = cfg_path.name if cfg_path is not None else "groups.json"
        self._require_bot_admin = require_bot_admin
        self._admin_cache: dict[int, tuple[bool, float]] = {}
        self.recent_unauth_groups: dict[int, str] = (
            recent_unauth_groups if recent_unauth_groups is not None else {}
        )

    def _record_unauth_chat(self, chat_id: int, title: str) -> None:
        self.recent_unauth_groups.pop(chat_id, None)
        self.recent_unauth_groups[chat_id] = title
        while len(self.recent_unauth_groups) > MAX_RECENT_UNAUTH_GROUPS:
            oldest_key = next(iter(self.recent_unauth_groups))
            self.recent_unauth_groups.pop(oldest_key, None)

    def _is_admin_user(self, user_id: int | None) -> bool:
        if user_id is None:
            return False
        if self._config is not None:
            return self._config.is_admin(user_id) or (user_id in self._admin_user_ids)
        return user_id in self._admin_user_ids

    def _lookup_group(self, chat_id: int) -> GroupConfig | None:
        if self._config is not None:
            return self._config.get_group(chat_id)
        return self._static_groups.get(chat_id)

    async def _check_bot_is_admin(self, bot: Any, chat_id: int) -> bool | None:
        """Returns True/False if admin status could be checked via Telegram API, or None if unavailable."""
        if bot is None or not hasattr(bot, "get_chat_member"):
            return None
        now = time.monotonic()
        cached = self._admin_cache.get(chat_id)
        if cached is not None and cached[0] and (now - cached[1]) < ADMIN_CACHE_TTL_SECONDS:
            return True
        try:
            bot_id = getattr(bot, "id", None)
            if bot_id is None and hasattr(bot, "get_me"):
                me = await bot.get_me()
                bot_id = getattr(me, "id", None)
            if bot_id is None:
                return None
            member = await bot.get_chat_member(chat_id, bot_id)
            is_admin = getattr(member, "status", None) in ADMIN_STATUSES
            if is_admin:
                self._admin_cache[chat_id] = (True, now)
            else:
                self._admin_cache.pop(chat_id, None)
            return is_admin
        except Exception as exc:
            logger.debug("Could not verify bot admin status in chat_id=%s: %s", chat_id, exc)
            return None

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = getattr(event, "from_user", None)
        if user is not None and getattr(user, "is_bot", False):
            return None

        chat: Chat | None = None
        if isinstance(event, Message):
            chat = event.chat
        elif isinstance(event, CallbackQuery) and event.message is not None:
            chat = event.message.chat

        if chat is None or chat.type == ChatType.CHANNEL:
            return None

        user_id = getattr(user, "id", None) if user is not None else None

        # Admin-only private chat (DM) with full computer access & project/engine management
        if chat.type == ChatType.PRIVATE and self._is_admin_user(user_id):
            data["is_admin_dm"] = True
            return await handler(event, data)

        group_cfg = self._lookup_group(chat.id)
        if group_cfg is not None:
            self.recent_unauth_groups.pop(chat.id, None)
            if group_cfg.is_private:
                if chat.type != ChatType.PRIVATE:
                    if isinstance(event, Message):
                        await event.answer(
                            "⚠️ <b>Invalid chat type for this Chat ID.</b>",
                            parse_mode=ParseMode.HTML,
                        )
                    elif isinstance(event, CallbackQuery):
                        await event.answer("⚠️ Expected a private chat.", show_alert=True)
                    return None
                data["group_config"] = group_cfg
                return await handler(event, data)

            if chat.type != ChatType.SUPERGROUP:
                if isinstance(event, Message):
                    await event.answer(
                        "⚠️ <b>This chat is not a supergroup.</b>\n"
                        "Enable <b>Topics</b> in group settings (Telegram will automatically convert it to a supergroup), "
                        f"get the new ID via /status, and update <code>{html.escape(self._config_label)}</code>.",
                        parse_mode=ParseMode.HTML,
                    )
                elif isinstance(event, CallbackQuery):
                    await event.answer("⚠️ A supergroup with Topics enabled is required.", show_alert=True)
                return None

            cmd = _extract_command(event.text) if isinstance(event, Message) else ""
            if self._require_bot_admin and cmd != "/status":
                bot = data.get("bot") or getattr(event, "bot", None)
                is_admin = await self._check_bot_is_admin(bot, chat.id)
                if is_admin is False:
                    if isinstance(event, Message):
                        await event.answer(
                            "⚠️ <b>The bot needs administrator rights in this supergroup.</b>\n"
                            "Grant the bot administrator privileges in group settings so it can read messages across all Topics.",
                            parse_mode=ParseMode.HTML,
                        )
                    elif isinstance(event, CallbackQuery):
                        await event.answer(
                            "⚠️ Grant the bot administrator rights in this supergroup.",
                            show_alert=True,
                        )
                    return None

            data["group_config"] = group_cfg
            return await handler(event, data)

        # Unauthorized chat or DM
        if isinstance(event, CallbackQuery):
            await event.answer(
                f"⛔ Chat is not authorized in {self._config_label}.",
                show_alert=True,
            )
            return None

        if not isinstance(event, Message):
            return None

        # Ignore non-content service updates in unauthorized groups to avoid spam
        has_user_content = bool(
            event.text
            or event.caption
            or event.document
            or event.photo
            or event.voice
            or event.audio
        )
        if not has_user_content:
            return None

        cmd = _extract_command(event.text)

        if chat.type == ChatType.PRIVATE:
            if chat.id > 0:
                self._record_unauth_chat(chat.id, _chat_display_title(chat, user=user))
            if cmd in {"/status", "/start"}:
                snippet = _format_group_config_snippet(chat, user=user)
                await event.answer(
                    "🆔 <b>Private Chat Info</b>\n\n"
                    f"• Chat ID: <code>{chat.id}</code>\n"
                    f"• Your User ID: <code>{user_id}</code>\n"
                    "• Type: <code>private chat</code>\n"
                    f"• Access status: ⛔ <i>not yet added to {html.escape(self._config_label)}</i>\n\n"
                    "Share this Chat ID with an administrator to add via <code>/chats</code> "
                    f"(or add to <code>{html.escape(self._config_label)}</code>):\n"
                    f"<pre>{html.escape(snippet)}</pre>\n\n"
                    "<i>You can also connect the bot to supergroups with Topics enabled.</i>",
                    parse_mode=ParseMode.HTML,
                )
                return None

            await event.answer(
                f"⛔ This private chat is not authorized yet (<code>{html.escape(self._config_label)}</code>).\n\n"
                f"• Chat ID / User ID: <code>{chat.id}</code>\n"
                "Send <code>/status</code> to get a ready-to-use config snippet for the administrator, "
                "or add the bot to a supergroup with Topics enabled.",
                parse_mode=ParseMode.HTML,
            )
            return None

        if chat.type == ChatType.SUPERGROUP and chat.id < 0:
            self._record_unauth_chat(chat.id, _chat_display_title(chat, user=user))

        if cmd in {"/status", "/start"}:
            is_supergroup = chat.type == ChatType.SUPERGROUP
            is_forum = bool(getattr(chat, "is_forum", False))
            bot = data.get("bot") or getattr(event, "bot", None)
            is_admin = await self._check_bot_is_admin(bot, chat.id)
            topics_line = (
                "✅ Enabled (Topics)"
                if is_forum
                else "⚠️ Disabled — enable <b>Topics</b> in group settings!"
            )
            admin_line = (
                "✅ Administrator"
                if is_admin is True
                else "⚠️ Not an administrator — grant the bot admin rights!"
                if is_admin is False
                else "ℹ️ Not checked"
            )
            type_warning = (
                ""
                if is_supergroup
                else "\n⚠️ <i>This is currently a regular group. Once Topics are enabled, Telegram will change the Chat ID to <code>-100...</code> — run /status again afterwards.</i>\n"
            )
            snippet = _format_group_config_snippet(chat)
            await event.answer(
                "🆔 <b>Group Info</b>\n\n"
                f"• Chat ID: <code>{chat.id}</code>\n"
                f"• Your User ID: <code>{user_id}</code>\n"
                f"• Type: <code>{html.escape(str(chat.type))}</code>\n"
                f"• Topics: {topics_line}\n"
                f"• Bot rights: {admin_line}\n"
                f"• Access status: ⛔ <i>not yet added to {html.escape(self._config_label)}</i>\n"
                f"{type_warning}\n"
                f"Share this Chat ID with an administrator to add to <code>{html.escape(self._config_label)}</code>:\n"
                f"<pre>{html.escape(snippet)}</pre>",
                parse_mode=ParseMode.HTML,
            )
            return None

        logger.warning(
            "Unauthorized group access attempt: chat_id=%s chat_type=%s user_id=%s",
            chat.id,
            chat.type,
            user_id,
        )
        await event.answer(
            f"⛔ This group is not listed in the access config (<code>{html.escape(self._config_label)}</code>).\n"
            f"Chat ID: <code>{chat.id}</code>\n"
            "Send <code>/status</code> to get a ready-to-use config snippet.",
            parse_mode=ParseMode.HTML,
        )
        return None
