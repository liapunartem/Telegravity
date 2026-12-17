from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def make_session_key(chat_id: int, thread_id: int | None = None) -> str:
    """Builds a stable storage/runner key scoped to a supergroup topic."""
    normalized_thread = int(thread_id) if thread_id else 0
    return f"{int(chat_id)}:{normalized_thread}"


def parse_session_key(session_key: str) -> tuple[int | None, int | None]:
    """Extracts (chat_id, thread_id) from a session key (`chat_id:thread_id` or legacy `chat_id`)."""
    raw = str(session_key).strip()
    if ":" in raw:
        chat_part, thread_part = raw.split(":", 1)
        try:
            chat_id = int(chat_part)
            thread_val = int(thread_part)
            return chat_id, (thread_val if thread_val > 0 else None)
        except ValueError:
            return None, None
    try:
        return int(raw), None
    except ValueError:
        return None, None


def _to_optional_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


_LEGACY_STATE_FIELDS = (
    "known_session_ids",
    "model",
    "effort",
    "approval_mode",
    "session_input_tokens",
    "session_output_tokens",
    "session_thinking_tokens",
    "session_cache_read_tokens",
    "session_total_tokens",
    "session_requests",
    "last_total_tokens",
    "total_input_tokens",
    "total_output_tokens",
    "total_thinking_tokens",
    "total_cache_read_tokens",
    "total_tokens",
    "total_requests",
)


@dataclass
class ChatState:
    session_id: str | None = None
    cwd_rel: str = "."
    backend: str | None = None
    chat_id: int | None = None
    thread_id: int | None = None
    topic_name: str | None = None


class StateStorage:
    """Persists per-topic pinned CLI sessions to a local JSON file."""

    def __init__(
        self,
        state_file: Path,
        backend: str | None = None,
    ) -> None:
        self._state_file = state_file
        self._backend = backend
        self._states: dict[str, ChatState] = {}
        self._load()

    def _normalize_key(self, session_key: str | int) -> str:
        if isinstance(session_key, int):
            return make_session_key(session_key, None)
        raw = str(session_key).strip()
        if ":" in raw:
            return raw
        chat_id, thread_id = parse_session_key(raw)
        if chat_id is not None:
            return make_session_key(chat_id, thread_id)
        return raw

    def _load(self) -> None:
        if not self._state_file.exists():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            changed = False
            for raw_key, payload in raw.items():
                if not isinstance(payload, dict):
                    continue
                norm_key = self._normalize_key(raw_key)
                if norm_key != str(raw_key):
                    changed = True
                parsed_chat_id, parsed_thread_id = parse_session_key(norm_key)
                saved_chat_id = _to_optional_int(payload.get("chat_id"))
                saved_thread_id = _to_optional_int(payload.get("thread_id"))
                chat_id = saved_chat_id if saved_chat_id is not None else parsed_chat_id
                thread_id = saved_thread_id if saved_thread_id is not None else parsed_thread_id
                topic_name_raw = payload.get("topic_name")
                topic_name = str(topic_name_raw).strip() if isinstance(topic_name_raw, str) and topic_name_raw.strip() else None

                if any(legacy_key in payload for legacy_key in _LEGACY_STATE_FIELDS):
                    changed = True

                saved_backend = payload.get("backend")
                backend_switched = bool(self._backend and saved_backend != self._backend)
                if backend_switched:
                    changed = True
                    self._states[norm_key] = ChatState(
                        session_id=None,
                        cwd_rel=payload.get("cwd_rel", "."),
                        backend=self._backend,
                        chat_id=chat_id,
                        thread_id=thread_id,
                        topic_name=topic_name,
                    )
                else:
                    sid = payload.get("session_id")
                    sid_clean = sid.strip() if isinstance(sid, str) and sid.strip() else None
                    self._states[norm_key] = ChatState(
                        session_id=sid_clean,
                        cwd_rel=payload.get("cwd_rel", "."),
                        backend=saved_backend or self._backend,
                        chat_id=chat_id,
                        thread_id=thread_id,
                        topic_name=topic_name,
                    )
            if changed:
                self._save()
        except Exception as exc:
            logger.warning("Failed to load state file %s: %s", self._state_file, exc)
            try:
                backup = self._state_file.with_name(
                    f"{self._state_file.name}.corrupt.{int(time.time())}"
                )
                shutil.copy2(self._state_file, backup)
                logger.warning("Backed up corrupted state file to %s", backup)
            except OSError as backup_exc:
                logger.warning("Could not back up corrupted state file %s: %s", self._state_file, backup_exc)

    def _save(self) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        serialized = {key: asdict(state) for key, state in self._states.items()}
        tmp_path = self._state_file.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(serialized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self._state_file)

    def get(
        self,
        session_key: str | int,
        *,
        topic_name: str | None = None,
    ) -> ChatState:
        key = self._normalize_key(session_key)
        if key not in self._states:
            chat_id, thread_id = parse_session_key(key)
            self._states[key] = ChatState(
                session_id=None,
                cwd_rel=".",
                backend=self._backend,
                chat_id=chat_id,
                thread_id=thread_id,
                topic_name=topic_name,
            )
            self._save()
        return self._states[key]

    def get_if_exists(self, session_key: str | int) -> ChatState | None:
        key = self._normalize_key(session_key)
        return self._states.get(key)

    def update(self, session_key: str | int, **kwargs: object) -> ChatState:
        state = self.get(session_key)
        for field_name, value in kwargs.items():
            if hasattr(state, field_name):
                setattr(state, field_name, value)
        self._save()
        return state

    def delete_topic(self, session_key: str | int) -> ChatState | None:
        """Removes a deleted topic and its pinned session record from state."""
        key = self._normalize_key(session_key)
        removed = self._states.pop(key, None)
        if removed is not None:
            self._save()
        return removed

    def list_all_topics(self) -> list[tuple[str, ChatState]]:
        """Lists all stored topic states across all supergroups."""
        items = list(self._states.items())
        items.sort(
            key=lambda pair: (
                pair[1].chat_id if pair[1].chat_id is not None else (parse_session_key(pair[0])[0] or 0),
                0 if pair[1].thread_id is None else 1,
                pair[1].thread_id or 0,
            )
        )
        return items

    def list_group_topics(self, chat_id: int) -> list[tuple[str, ChatState]]:
        """Lists all stored topic states belonging to a specific supergroup."""
        items: list[tuple[str, ChatState]] = []
        for key, state in self._states.items():
            state_chat_id = state.chat_id if state.chat_id is not None else parse_session_key(key)[0]
            if state_chat_id == chat_id:
                items.append((key, state))
        items.sort(key=lambda pair: (0 if pair[1].thread_id is None else 1, pair[1].thread_id or 0))
        return items

    def group_session_ids(self, chat_id: int) -> set[str]:
        """Returns all pinned session IDs belonging to a supergroup."""
        sids: set[str] = set()
        for _, state in self.list_group_topics(chat_id):
            if state.session_id:
                sids.add(state.session_id)
        return sids

    def find_session_owner(self, session_id: str) -> int | None:
        """Returns the owning chat_id if session_id is pinned to any stored topic."""
        for key, state in self._states.items():
            if state.session_id == session_id:
                return state.chat_id if state.chat_id is not None else parse_session_key(key)[0]
        return None
