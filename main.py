from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
from pathlib import Path

# Ensure sibling modules import cleanly regardless of current working directory
BOT_DIR = Path(__file__).resolve().parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand, BotCommandScopeAllPrivateChats, BotCommandScopeChat

from acp_runner import AcpRunner
from bot_restart import RESTART_NOTICE_FILENAME, consume_restart_notice
from config import Config, RuntimeSettingsStore
from handlers import create_router, sync_deleted_topics
from middlewares import GroupAuthMiddleware
from storage import StateStorage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("telegravity")


TOPIC_SYNC_INTERVAL_SECONDS = 60

BOT_COMMANDS = [
    BotCommand(command="status", description="Topic status, IDs, settings, sessions & quota"),
    BotCommand(command="settings", description="Chat model & behavior settings (computer-access chats)"),
    BotCommand(command="plan", description="Create an implementation plan"),
    BotCommand(command="cancel", description="Cancel active request in this topic"),
    BotCommand(command="files", description="File manager (computer-access chats)"),
]

ADMIN_DM_COMMANDS = [
    BotCommand(command="admin", description="Admin panel"),
    BotCommand(command="chats", description="Manage chats, settings & ACP workers"),
    BotCommand(command="plan", description="Create an implementation plan"),
    BotCommand(command="status", description="Admin DM status & quota"),
    BotCommand(command="files", description="File manager (full PC)"),
    BotCommand(command="sh", description="Run a shell command"),
    BotCommand(command="restart", description="Restart the bot process"),
    BotCommand(command="cancel", description="Cancel active request"),
]


async def _deleted_topics_sync_loop(
    bot: Bot,
    config: Config,
    storage: StateStorage,
    runner: AcpRunner,
    *,
    interval_seconds: int = TOPIC_SYNC_INTERVAL_SECONDS,
) -> None:
    """Periodically detects deleted Telegram forum topics and removes their disk sessions."""
    first_pass = True
    while True:
        try:
            allowed_chats = {cid for cid in config.all_groups() if cid < 0}
            if allowed_chats:
                cleaned = await sync_deleted_topics(
                    bot,
                    storage,
                    runner,
                    allowed_chat_ids=allowed_chats,
                    allow_chat_action_fallback=first_pass,
                )
                if cleaned:
                    logger.info(
                        "Cleaned up %d deleted topic(s) and their disk sessions: %s",
                        len(cleaned),
                        ", ".join(cleaned),
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Deleted topics sync pass failed: %s", exc)
        first_pass = False
        await asyncio.sleep(interval_seconds)


async def main() -> None:
    config = Config.from_env()

    if not config.groups:
        logger.warning(
            "No authorized supergroups configured in %s! "
            "Create a supergroup with Topics enabled, add the bot, run /status there, "
            "and add the group to %s (see groups.example.json).",
            config.groups_config_path,
            config.groups_config_path,
        )
    else:
        logger.info("Loaded %d authorized supergroup(s) from %s:", len(config.groups), config.groups_config_path)
        for grp in config.groups.values():
            if grp.allow_computer_access:
                logger.info(
                    "  - %s (chat_id=%s): computer_access=True, working_dir=%s",
                    grp.name,
                    grp.chat_id,
                    grp.working_dir,
                )
            else:
                logger.info(
                    "  - %s (chat_id=%s): computer_access=False (chat-only)",
                    grp.name,
                    grp.chat_id,
                )

    storage = StateStorage(
        state_file=config.state_file,
        backend="agy",
    )
    runtime_settings = RuntimeSettingsStore(config.runtime_settings_file)
    runner = AcpRunner(
        cli_path=config.agy_cli_path,
        default_timeout=config.command_timeout,
        gemini_api_key=config.gemini_api_key,
    )

    logger.info(
        "Engine: Antigravity ACP (agy acp) | Admin DM IDs: %s",
        sorted(config.admin_user_ids) if config.admin_user_ids else "disabled (set ADMIN_USER_IDS in .env)",
    )

    cli_ok, cli_info = await runner.check_cli()
    if cli_ok:
        logger.info("%s detected: %s", runner.display_name, cli_info)
    else:
        logger.warning("%s check failed: %s", runner.display_name, cli_info)

    bot = Bot(
        token=config.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()

    async def _request_graceful_stop() -> None:
        logger.info("Graceful stop requested for bot restart...")
        with contextlib.suppress(RuntimeError):
            await dp.stop_polling()

    recent_unauth_groups: dict[int, str] = {}
    router = create_router(
        config=config,
        storage=storage,
        runner=runner,
        runtime_settings=runtime_settings,
        recent_unauth_groups=recent_unauth_groups,
        on_restart_requested=_request_graceful_stop,
    )
    auth_mw = GroupAuthMiddleware(
        config,
        groups_config_path=config.groups_config_path,
        recent_unauth_groups=recent_unauth_groups,
    )
    router.message.middleware(auth_mw)
    router.callback_query.middleware(auth_mw)
    dp.include_router(router)

    await bot.set_my_commands(BOT_COMMANDS)
    with contextlib.suppress(Exception):
        await bot.delete_my_commands(scope=BotCommandScopeAllPrivateChats())
    for admin_id in sorted(config.admin_user_ids):
        with contextlib.suppress(Exception):
            await bot.set_my_commands(ADMIN_DM_COMMANDS, scope=BotCommandScopeChat(chat_id=admin_id))
    logger.info("Starting Telegram bot polling...")
    restart_notice = consume_restart_notice(config.state_file.parent / RESTART_NOTICE_FILENAME)
    if restart_notice is not None:
        notify_chat_id = restart_notice["chat_id"]
        old_pid = restart_notice.get("old_pid")
        pid_line = (
            f"• Previous PID: <code>{old_pid}</code> → new PID: <code>{os.getpid()}</code>"
            if isinstance(old_pid, int) and old_pid > 0
            else f"• New process: <code>PID {os.getpid()}</code>"
        )
        try:
            await bot.send_message(
                chat_id=notify_chat_id,
                text=f"✅ <b>Telegravity bot restarted successfully!</b>\n{pid_line}",
            )
        except Exception as exc:
            logger.warning("Failed to send restart confirmation to chat_id=%s: %s", notify_chat_id, exc)
    topic_sync_task = asyncio.create_task(
        _deleted_topics_sync_loop(bot, config, storage, runner)
    )

    try:
        await dp.start_polling(bot, drop_pending_updates=True)
    finally:
        topic_sync_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await topic_sync_task
        await runner.shutdown_all()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)
