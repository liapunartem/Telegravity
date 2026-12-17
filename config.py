from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path: Path | str | None = None, override: bool = False) -> bool:
        if not dotenv_path:
            return False
        path = Path(dotenv_path)
        if not path.is_file():
            return False
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and (override or key not in os.environ):
                os.environ[key] = val
        return True

logger = logging.getLogger(__name__)

BOT_DIR = Path(__file__).resolve().parent
DEFAULT_GROUPS_CONFIG_PATH = BOT_DIR / "groups.json"

VALID_APPROVAL_MODES = ("yolo", "auto_edit", "plan", "default")
VALID_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
VALID_RESPONSE_MODES = ("message", "file")


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_admin_user_ids(raw: str | None) -> frozenset[int]:
    if not raw or not raw.strip():
        return frozenset()
    ids: set[int] = set()
    for token in raw.replace(";", ",").replace(" ", ",").split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            uid = int(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid Telegram user ID in ADMIN_USER_IDS: {cleaned!r}") from exc
        if uid <= 0:
            raise ValueError(f"ADMIN_USER_IDS must contain positive user IDs, got {uid}.")
        ids.add(uid)
    return frozenset(ids)


@dataclass(frozen=True)
class GroupConfig:
    """Backend-controlled access and agent policy for one authorized Telegram supergroup.

    Users in Telegram cannot modify these settings; they are governed exclusively by
    the backend `groups.json` file.
    """

    chat_id: int
    name: str
    allow_computer_access: bool
    working_dir: Path | None = None
    enable_shell_command: bool = False
    model: str | None = None
    effort: str | None = None
    approval_mode: str | None = None
    system_prompt: str | None = None
    timeout_seconds: int | None = None
    response_mode: str = "message"
    lock_settings: bool = False

    @property
    def is_private(self) -> bool:
        return self.chat_id > 0

    @property
    def chat_type(self) -> str:
        return "private" if self.chat_id > 0 else "supergroup"


def _parse_group_entry(
    entry: Any,
    index: int,
    *,
    fallback_enable_shell: bool = False,
    check_working_dir_exists: bool = True,
) -> GroupConfig:
    if not isinstance(entry, dict):
        raise ValueError(f"groups[{index}] must be a JSON object.")

    raw_chat_id = entry.get("chat_id")
    if isinstance(raw_chat_id, bool) or raw_chat_id is None:
        raise ValueError(f"groups[{index}].chat_id is required and must be a non-zero integer.")
    try:
        chat_id = int(raw_chat_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"groups[{index}].chat_id must be an integer, got {raw_chat_id!r}."
        ) from exc
    if chat_id == 0:
        raise ValueError(
            f"groups[{index}].chat_id must be a non-zero Telegram chat ID (negative for supergroups, positive for private chats), got 0."
        )

    raw_allow = entry.get("allow_computer_access")
    raw_agent_type = entry.get("agent_type")
    if isinstance(raw_allow, bool):
        allow_computer_access = raw_allow
    elif raw_allow is None and isinstance(raw_agent_type, str):
        kind = raw_agent_type.strip().lower()
        if kind in {"agent", "computer", "workspace"}:
            allow_computer_access = True
        elif kind in {"chat", "chat_only", "gemini_chat"}:
            allow_computer_access = False
        else:
            raise ValueError(
                f"groups[{index}].agent_type must be 'agent' or 'chat', got {raw_agent_type!r}."
            )
    else:
        raise ValueError(
            f"groups[{index}].allow_computer_access is required and must be true or false."
        )

    raw_name = entry.get("name")
    default_name = f"Chat {chat_id}" if chat_id > 0 else f"Group {chat_id}"
    name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else default_name

    working_dir: Path | None = None
    raw_working_dir = entry.get("working_dir")
    if allow_computer_access:
        if not isinstance(raw_working_dir, str) or not raw_working_dir.strip():
            raise ValueError(
                f"groups[{index}] ({name}, chat_id={chat_id}): working_dir is required when allow_computer_access is true."
            )
        resolved = Path(raw_working_dir.strip().strip('"').strip("'")).expanduser().resolve()
        if check_working_dir_exists and (not resolved.exists() or not resolved.is_dir()):
            raise ValueError(
                f"groups[{index}] ({name}, chat_id={chat_id}): working_dir does not exist or is not a directory: {resolved}"
            )
        working_dir = resolved
    else:
        # Chat-only groups must never receive a host working directory
        working_dir = None

    # Legacy `enable_shell_command` key is silently ignored (/sh is strictly Admin DM only)
    enable_shell_command = False

    raw_model = entry.get("model") if entry.get("model") is not None else entry.get("default_model")
    model = str(raw_model).strip() if isinstance(raw_model, str) and raw_model.strip() else None

    raw_effort = entry.get("effort") if entry.get("effort") is not None else entry.get("default_effort")
    effort: str | None = None
    if isinstance(raw_effort, str) and raw_effort.strip():
        eff = raw_effort.strip().lower()
        if eff not in VALID_EFFORT_LEVELS:
            raise ValueError(
                f"groups[{index}].effort must be one of {VALID_EFFORT_LEVELS}, got {eff!r}."
            )
        effort = eff

    raw_approval = (
        entry.get("approval_mode")
        if entry.get("approval_mode") is not None
        else entry.get("default_approval_mode")
    )
    approval_mode: str | None = None
    if allow_computer_access and isinstance(raw_approval, str) and raw_approval.strip():
        mode = raw_approval.strip().lower()
        if mode not in VALID_APPROVAL_MODES:
            raise ValueError(
                f"groups[{index}].approval_mode must be one of {VALID_APPROVAL_MODES}, got {mode!r}."
            )
        approval_mode = mode

    # Legacy `engine` key is silently ignored (bot always uses Antigravity ACP)
    raw_sys_prompt = entry.get("system_prompt")
    system_prompt = (
        str(raw_sys_prompt).strip()
        if isinstance(raw_sys_prompt, str) and raw_sys_prompt.strip()
        else None
    )

    raw_timeout = entry.get("timeout_seconds")
    timeout_seconds: int | None = None
    if raw_timeout is not None:
        if isinstance(raw_timeout, bool):
            raise ValueError(f"groups[{index}].timeout_seconds must be an integer.")
        try:
            timeout_seconds = max(30, int(raw_timeout))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"groups[{index}].timeout_seconds must be an integer, got {raw_timeout!r}."
            ) from exc

    raw_response_mode = entry.get("response_mode")
    response_mode = "message"
    if isinstance(raw_response_mode, str) and raw_response_mode.strip():
        rmode = raw_response_mode.strip().lower()
        if rmode not in VALID_RESPONSE_MODES:
            raise ValueError(
                f"groups[{index}].response_mode must be one of {VALID_RESPONSE_MODES}, got {rmode!r}."
            )
        response_mode = rmode
    elif raw_response_mode is not None:
        raise ValueError(
            f"groups[{index}].response_mode must be one of {VALID_RESPONSE_MODES}, got {raw_response_mode!r}."
        )

    raw_lock_settings = entry.get("lock_settings")
    if raw_lock_settings is None:
        lock_settings = False
    elif isinstance(raw_lock_settings, bool):
        lock_settings = raw_lock_settings
    else:
        raise ValueError(f"groups[{index}].lock_settings must be a boolean if provided.")

    return GroupConfig(
        chat_id=chat_id,
        name=name,
        allow_computer_access=allow_computer_access,
        working_dir=working_dir,
        enable_shell_command=enable_shell_command,
        model=model,
        effort=effort,
        approval_mode=approval_mode,
        system_prompt=system_prompt,
        timeout_seconds=timeout_seconds,
        response_mode=response_mode,
        lock_settings=lock_settings,
    )


def group_config_to_dict(group: GroupConfig) -> dict[str, Any]:
    """Serializes one GroupConfig to a clean groups.json entry."""
    entry: dict[str, Any] = {
        "chat_id": int(group.chat_id),
        "name": group.name,
        "allow_computer_access": bool(group.allow_computer_access),
    }
    if group.allow_computer_access and group.working_dir is not None:
        entry["working_dir"] = str(group.working_dir.resolve())
    if group.model:
        entry["model"] = group.model
    if group.effort:
        entry["effort"] = group.effort
    if group.allow_computer_access and group.approval_mode:
        entry["approval_mode"] = group.approval_mode
    if group.system_prompt:
        entry["system_prompt"] = group.system_prompt
    if group.timeout_seconds is not None:
        entry["timeout_seconds"] = int(group.timeout_seconds)
    if group.response_mode != "message":
        entry["response_mode"] = group.response_mode
    if group.lock_settings:
        entry["lock_settings"] = True
    return entry


def save_groups_config(config_path: Path, groups: Mapping[int, GroupConfig]) -> None:
    """Atomically writes validated supergroup configs to groups.json."""
    serialized_list: list[dict[str, Any]] = []
    for idx, grp in enumerate(groups.values()):
        entry = group_config_to_dict(grp)
        # Validate schema round-trip without failing on unrelated stale working_dir paths
        _parse_group_entry(entry, idx, check_working_dir_exists=False)
        serialized_list.append(entry)

    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"groups": serialized_list}
    tmp_path = config_path.with_suffix(config_path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(config_path)


def load_groups_config(
    config_path: Path,
    *,
    fallback_enable_shell: bool = False,
) -> dict[int, GroupConfig]:
    """Loads and validates supergroup access policies from a JSON file."""
    if not config_path.exists():
        return {}

    try:
        raw_text = config_path.read_text(encoding="utf-8-sig")
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse groups config {config_path}: {exc}") from exc

    if isinstance(payload, dict):
        raw_groups = payload.get("groups")
        if not isinstance(raw_groups, list):
            raise ValueError(f"Groups config {config_path} must contain a 'groups' array.")
    elif isinstance(payload, list):
        raw_groups = payload
    else:
        raise ValueError(f"Groups config {config_path} must be a JSON object or array.")

    groups: dict[int, GroupConfig] = {}
    for idx, entry in enumerate(raw_groups):
        group_cfg = _parse_group_entry(
            entry,
            idx,
            fallback_enable_shell=fallback_enable_shell,
        )
        if group_cfg.chat_id in groups:
            raise ValueError(f"Duplicate chat_id {group_cfg.chat_id} in {config_path}.")
        groups[group_cfg.chat_id] = group_cfg

    return groups


class GroupConfigRegistry:
    """Provides read-only access to groups.json with automatic hot-reload on file modification."""

    def __init__(
        self,
        config_path: Path,
        initial_groups: dict[int, GroupConfig],
        *,
        fallback_enable_shell: bool = False,
        auto_reload: bool = True,
    ) -> None:
        self._config_path = config_path
        self._fallback_enable_shell = fallback_enable_shell
        self._auto_reload = auto_reload
        self._groups: dict[int, GroupConfig] = dict(initial_groups)
        self._last_mtime_ns: int | None = self._stat_mtime_ns()

    def _stat_mtime_ns(self) -> int | None:
        try:
            return self._config_path.stat().st_mtime_ns
        except OSError:
            return None

    def maybe_reload(self) -> bool:
        if not self._auto_reload:
            return False
        current_mtime = self._stat_mtime_ns()
        if current_mtime == self._last_mtime_ns:
            return False
        self._last_mtime_ns = current_mtime
        if current_mtime is None:
            logger.warning(
                "Groups config file %s is missing; keeping previous valid configuration (%d group(s)).",
                self._config_path,
                len(self._groups),
            )
            return False
        try:
            reloaded = load_groups_config(
                self._config_path,
                fallback_enable_shell=self._fallback_enable_shell,
            )
        except ValueError as exc:
            logger.error(
                "Failed to hot-reload %s (%s); keeping previous valid configuration.",
                self._config_path,
                exc,
            )
            return False
        self._groups = reloaded
        logger.info("Hot-reloaded %d supergroup(s) from %s", len(self._groups), self._config_path)
        return True

    def get(self, chat_id: int) -> GroupConfig | None:
        self.maybe_reload()
        return self._groups.get(chat_id)

    def all_groups(self) -> dict[int, GroupConfig]:
        self.maybe_reload()
        return dict(self._groups)

    def upsert(self, group: GroupConfig) -> None:
        self.maybe_reload()
        _parse_group_entry(group_config_to_dict(group), 0, check_working_dir_exists=True)
        updated = dict(self._groups)
        updated[group.chat_id] = group
        save_groups_config(self._config_path, updated)
        self._groups = updated
        self._last_mtime_ns = self._stat_mtime_ns()

    def delete(self, chat_id: int) -> bool:
        self.maybe_reload()
        if chat_id not in self._groups:
            return False
        updated = dict(self._groups)
        del updated[chat_id]
        save_groups_config(self._config_path, updated)
        self._groups = updated
        self._last_mtime_ns = self._stat_mtime_ns()
        return True


@dataclass
class RuntimeSettings:
    """Admin-adjustable runtime settings (persisted in runtime_settings.json)."""

    admin_model: str | None = None
    admin_effort: str | None = None
    admin_cwd: str | None = None
    admin_approval_mode: str | None = None
    admin_response_mode: str = "message"


class RuntimeSettingsStore:
    """Persists admin-controlled Admin DM preferences."""

    def __init__(self, settings_file: Path) -> None:
        self._path = settings_file
        self._settings = RuntimeSettings()
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load runtime settings %s: %s", self._path, exc)
            return
        if not isinstance(raw, dict):
            return
        adm_model = raw.get("admin_model")
        self._settings.admin_model = (
            adm_model.strip() if isinstance(adm_model, str) and adm_model.strip() else None
        )
        adm_effort = raw.get("admin_effort")
        if isinstance(adm_effort, str) and adm_effort.strip().lower() in VALID_EFFORT_LEVELS:
            self._settings.admin_effort = adm_effort.strip().lower()
        else:
            self._settings.admin_effort = None
        adm_cwd = raw.get("admin_cwd")
        self._settings.admin_cwd = (
            adm_cwd.strip() if isinstance(adm_cwd, str) and adm_cwd.strip() else None
        )
        adm_mode = raw.get("admin_approval_mode")
        if isinstance(adm_mode, str) and adm_mode.strip().lower() in VALID_APPROVAL_MODES:
            self._settings.admin_approval_mode = adm_mode.strip().lower()
        else:
            self._settings.admin_approval_mode = None
        adm_resp = raw.get("admin_response_mode")
        if isinstance(adm_resp, str) and adm_resp.strip().lower() in VALID_RESPONSE_MODES:
            self._settings.admin_response_mode = adm_resp.strip().lower()
        else:
            self._settings.admin_response_mode = "message"

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(asdict(self._settings), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self._path)

    @property
    def settings(self) -> RuntimeSettings:
        return self._settings

    def update(self, **kwargs: object) -> RuntimeSettings:
        if "admin_model" in kwargs:
            val = kwargs["admin_model"]
            self._settings.admin_model = (
                val.strip() if isinstance(val, str) and val.strip() else None
            )
        if "admin_effort" in kwargs:
            val = kwargs["admin_effort"]
            if val is None or val == "":
                self._settings.admin_effort = None
            elif isinstance(val, str) and val.lower() in VALID_EFFORT_LEVELS:
                self._settings.admin_effort = val.lower()
            else:
                raise ValueError(f"admin_effort must be one of {VALID_EFFORT_LEVELS} or None, got {val!r}")
        if "admin_cwd" in kwargs:
            val = kwargs["admin_cwd"]
            self._settings.admin_cwd = (
                str(val).strip() if val is not None and str(val).strip() else None
            )
        if "admin_approval_mode" in kwargs:
            val = kwargs["admin_approval_mode"]
            if val is None or val == "":
                self._settings.admin_approval_mode = None
            elif isinstance(val, str) and val.lower() in VALID_APPROVAL_MODES:
                self._settings.admin_approval_mode = val.lower()
            else:
                raise ValueError(
                    f"admin_approval_mode must be one of {VALID_APPROVAL_MODES} or None, got {val!r}"
                )
        if "admin_response_mode" in kwargs:
            val = kwargs["admin_response_mode"]
            if val is None or val == "":
                self._settings.admin_response_mode = "message"
            elif isinstance(val, str) and val.lower() in VALID_RESPONSE_MODES:
                self._settings.admin_response_mode = val.lower()
            else:
                raise ValueError(
                    f"admin_response_mode must be one of {VALID_RESPONSE_MODES}, got {val!r}"
                )
        self._save()
        return self._settings


@dataclass(frozen=True)
class Config:
    bot_token: str
    groups: dict[int, GroupConfig]
    groups_config_path: Path
    agy_cli_path: str
    default_model: str | None
    default_effort: str | None
    default_approval_mode: str
    command_timeout: int
    enable_shell_command: bool
    state_file: Path
    chat_sandbox_dir: Path
    gemini_api_key: str | None = None
    admin_user_ids: frozenset[int] = frozenset()
    runtime_settings_file: Path = BOT_DIR / "runtime_settings.json"
    _registry: GroupConfigRegistry | None = None

    def is_admin(self, user_id: int | None) -> bool:
        return user_id is not None and int(user_id) in self.admin_user_ids

    def _sync_groups_snapshot(self) -> None:
        if self._registry is not None and self._registry.maybe_reload():
            self.groups.clear()
            self.groups.update(self._registry._groups)

    def get_group(self, chat_id: int) -> GroupConfig | None:
        if self._registry is not None:
            self._sync_groups_snapshot()
            return self._registry._groups.get(chat_id)
        return self.groups.get(chat_id)

    def all_groups(self) -> dict[int, GroupConfig]:
        if self._registry is not None:
            self._sync_groups_snapshot()
            return dict(self._registry._groups)
        return dict(self.groups)

    def upsert_group(self, group: GroupConfig) -> None:
        if self._registry is not None:
            self._registry.upsert(group)
            self.groups.clear()
            self.groups.update(self._registry._groups)
        else:
            _parse_group_entry(group_config_to_dict(group), 0, check_working_dir_exists=True)
            save_groups_config(self.groups_config_path, {**self.groups, group.chat_id: group})
            self.groups[group.chat_id] = group

    def delete_group(self, chat_id: int) -> bool:
        if self._registry is not None:
            removed = self._registry.delete(chat_id)
            self.groups.pop(chat_id, None)
            return removed
        if chat_id not in self.groups:
            return False
        updated = dict(self.groups)
        del updated[chat_id]
        save_groups_config(self.groups_config_path, updated)
        self.groups.pop(chat_id, None)
        return True

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> Config:
        target_env = env_path or (BOT_DIR / ".env")
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=False)

        bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not bot_token:
            raise ValueError(
                "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and set your token."
            )

        raw_cli_path = os.getenv("AGY_CLI_PATH", "").strip() or "agy"
        agy_cli_path = raw_cli_path.strip('"').strip("'") or "agy"

        default_model = (
            os.getenv("AGY_MODEL", "").strip()
            or os.getenv("GEMINI_MODEL", "").strip()
            or None
        )

        raw_effort = os.getenv("AGY_EFFORT", "").strip().lower()
        if raw_effort and raw_effort not in VALID_EFFORT_LEVELS:
            raise ValueError(
                f"AGY_EFFORT must be one of {VALID_EFFORT_LEVELS}, got {raw_effort!r}"
            )
        default_effort = raw_effort or None

        default_approval_mode = (
            os.getenv("AGY_APPROVAL_MODE", "").strip()
            or os.getenv("GEMINI_APPROVAL_MODE", "default").strip()
        ).lower()
        if default_approval_mode not in VALID_APPROVAL_MODES:
            raise ValueError(
                f"AGY_APPROVAL_MODE / GEMINI_APPROVAL_MODE must be one of {VALID_APPROVAL_MODES}, got {default_approval_mode!r}"
            )

        raw_timeout = (
            os.getenv("AGY_TIMEOUT_SECONDS", "").strip()
            or os.getenv("GEMINI_TIMEOUT_SECONDS", "1200").strip()
        )
        try:
            command_timeout = max(30, int(raw_timeout))
        except ValueError as exc:
            raise ValueError(f"Invalid AGY_TIMEOUT_SECONDS / GEMINI_TIMEOUT_SECONDS: {raw_timeout!r}") from exc

        enable_shell_command = _parse_bool(os.getenv("ENABLE_SHELL_COMMAND"), default=False)
        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        raw_admins = os.getenv("ADMIN_USER_IDS", "").strip() or os.getenv("ADMIN_USER_ID", "").strip()
        admin_user_ids = _parse_admin_user_ids(raw_admins)

        raw_groups_path = os.getenv("GROUPS_CONFIG_PATH", "").strip().strip('"').strip("'")
        if raw_groups_path:
            groups_config_path = Path(raw_groups_path).expanduser()
            if not groups_config_path.is_absolute():
                groups_config_path = (BOT_DIR / groups_config_path).resolve()
            else:
                groups_config_path = groups_config_path.resolve()
        else:
            groups_config_path = DEFAULT_GROUPS_CONFIG_PATH.resolve()

        groups = load_groups_config(
            groups_config_path,
            fallback_enable_shell=enable_shell_command,
        )
        registry = GroupConfigRegistry(
            groups_config_path,
            groups,
            fallback_enable_shell=enable_shell_command,
            auto_reload=True,
        )

        state_file = BOT_DIR / "state.json"
        chat_sandbox_dir = BOT_DIR / "chat_sandbox"
        runtime_settings_file = BOT_DIR / "runtime_settings.json"

        return cls(
            bot_token=bot_token,
            groups=groups,
            groups_config_path=groups_config_path,
            agy_cli_path=agy_cli_path,
            default_model=default_model,
            default_effort=default_effort,
            default_approval_mode=default_approval_mode,
            command_timeout=command_timeout,
            enable_shell_command=enable_shell_command,
            state_file=state_file,
            chat_sandbox_dir=chat_sandbox_dir,
            gemini_api_key=gemini_api_key,
            admin_user_ids=admin_user_ids,
            runtime_settings_file=runtime_settings_file,
            _registry=registry,
        )
