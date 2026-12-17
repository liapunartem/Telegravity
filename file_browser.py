from __future__ import annotations

import hashlib
import html
import re
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Sequence

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

ITEMS_PER_PAGE = 10
MAX_TOKEN_ENTRIES = 4096
MAX_DIR_NAME_LEN = 38
MAX_FILE_NAME_LEN = 30
ROOT_TOKEN = "root"

_INVALID_NAME_CHARS_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def validate_new_entry_path(
    project_dir: Path,
    base_dir: Path,
    raw_name: str,
) -> tuple[Path | None, str | None]:
    """Validates a relative file/folder name to be created inside base_dir within project_dir."""
    cleaned = raw_name.strip()
    if not cleaned:
        return None, "Name cannot be empty."
    if "\n" in cleaned or "\r" in cleaned:
        return None, "Name must not contain line breaks."
    if cleaned.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", cleaned):
        return None, "Provide a relative name without a leading slash or drive letter."

    parts = [p for p in re.split(r"[/\\]+", cleaned) if p != ""]
    if not parts:
        return None, "Invalid name."

    for part in parts:
        if part in {".", ".."}:
            return None, "Using '.' or '..' in the name is not allowed."
        if _INVALID_NAME_CHARS_RE.search(part):
            return None, "Name contains forbidden characters (< > : \" | ? *)."
        if part.endswith((" ", ".")):
            return None, "Name cannot end with a space or dot."
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            return None, f"Reserved system name: {part}."
        if len(part) > 150:
            return None, "Name is too long (maximum 150 characters per segment)."

    root = project_dir.resolve()
    base = base_dir.resolve()
    try:
        base.relative_to(root)
    except ValueError:
        return None, "Base directory is outside the project root."

    target = (base.joinpath(*parts)).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None, "Path escapes the group's working directory."
    if target == root:
        return None, "Invalid path."
    return target, None


def is_protected_path(target: Path, protected_files: Sequence[Path]) -> bool:
    """Returns True if target is one of protected_files or is an ancestor directory containing one."""
    resolved_target = target.resolve()
    for p in protected_files:
        resolved_p = p.resolve()
        if resolved_target == resolved_p:
            return True
        try:
            resolved_p.relative_to(resolved_target)
            return True
        except ValueError:
            continue
    return False


def resolve_within_project(project_dir: Path, base_cwd: Path, raw_path: str) -> Path | None:
    """Resolves a relative path safely inside project_dir, returning None if it escapes."""
    root = project_dir.resolve()
    raw = raw_path.strip()
    if raw in {"", ".", "/"}:
        target = root if raw == "/" else base_cwd.resolve()
    else:
        candidate = Path(raw)
        target = (
            (root / raw.lstrip("/\\")).resolve()
            if raw.startswith(("/", "\\"))
            else (base_cwd / candidate).resolve()
        )

    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target


def rel_display(project_dir: Path, target: Path) -> str:
    try:
        rel = target.resolve().relative_to(project_dir.resolve())
        return "." if str(rel) == "." else rel.as_posix()
    except ValueError:
        return str(target)


def display_path_header(rel: str) -> str:
    return "/" if rel in {"", "."} else f"/{rel}"


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


def truncate_label(name: str, max_len: int) -> str:
    if len(name) <= max_len:
        return name
    return f"{name[: max_len - 1]}…"


class PathTokenStore:
    """Maps project-relative paths to short callback-safe tokens (always <= 16 chars)."""

    def __init__(self, max_entries: int = MAX_TOKEN_ENTRIES) -> None:
        self._max_entries = max(64, max_entries)
        self._token_to_rel: OrderedDict[str, str] = OrderedDict()
        self._rel_to_token: dict[str, str] = {}

    def register(self, project_dir: Path, target: Path) -> str:
        rel = rel_display(project_dir, target)
        if rel == ".":
            return ROOT_TOKEN

        existing = self._rel_to_token.get(rel)
        if existing is not None:
            self._token_to_rel.move_to_end(existing)
            return existing

        digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()
        token = digest[:12]
        suffix = 0
        while token in self._token_to_rel and self._token_to_rel[token] != rel:
            suffix += 1
            token = f"{digest[:10]}{suffix:x}"

        self._token_to_rel[token] = rel
        self._rel_to_token[rel] = token

        while len(self._token_to_rel) > self._max_entries:
            old_token, old_rel = self._token_to_rel.popitem(last=False)
            self._rel_to_token.pop(old_rel, None)

        return token

    def resolve(self, project_dir: Path, token: str) -> Path | None:
        if token == ROOT_TOKEN:
            return project_dir.resolve()
        rel = self._token_to_rel.get(token)
        if rel is None:
            return None
        self._token_to_rel.move_to_end(token)
        return resolve_within_project(project_dir, project_dir, rel)


def _list_directory_entries(target_dir: Path) -> tuple[list[Path], str | None]:
    try:
        raw_entries = list(target_dir.iterdir())
    except OSError as exc:
        return [], str(exc)

    def _sort_key(p: Path) -> tuple[bool, str]:
        try:
            is_dir = p.is_dir()
        except OSError:
            is_dir = False
        return (not is_dir, p.name.lower())

    return sorted(raw_entries, key=_sort_key), None


def render_directory_view(
    project_dir: Path,
    target_dir: Path,
    token_store: PathTokenStore,
    *,
    page: int = 0,
    active_cwd_rel: str = ".",
    items_per_page: int = ITEMS_PER_PAGE,
) -> tuple[str, InlineKeyboardMarkup]:
    root = project_dir.resolve()
    resolved_dir = target_dir.resolve()
    rel = rel_display(root, resolved_dir)
    dir_token = token_store.register(root, resolved_dir)

    entries, list_error = _list_directory_entries(resolved_dir)
    dir_count = 0
    file_count = 0
    for entry in entries:
        try:
            if entry.is_dir():
                dir_count += 1
            else:
                file_count += 1
        except OSError:
            file_count += 1

    total_items = len(entries)
    total_pages = max(1, (total_items + items_per_page - 1) // items_per_page)
    safe_page = max(0, min(page, total_pages - 1))
    start = safe_page * items_per_page
    page_entries = entries[start : start + items_per_page]

    header_lines = [
        "🗂 <b>File Manager</b>",
        f"📂 Path: <code>{html.escape(display_path_header(rel))}</code>",
    ]
    if list_error is not None:
        header_lines.append(f"⚠️ Failed to read folder: <code>{html.escape(list_error)}</code>")
    else:
        stats = f"📊 Folders: {dir_count} · Files: {file_count}"
        if total_pages > 1:
            stats += f" · Page {safe_page + 1}/{total_pages}"
        header_lines.append(stats)

    if rel == active_cwd_rel:
        header_lines.append("📌 <i>Active CLI working directory</i>")
    else:
        header_lines.append(
            f"📌 CLI working directory: <code>{html.escape(display_path_header(active_cwd_rel))}</code>"
        )

    if list_error is None and total_items == 0:
        header_lines.append("\n<i>(folder is empty)</i>")

    rows: list[list[InlineKeyboardButton]] = []

    if resolved_dir != root:
        parent_dir = resolved_dir.parent
        parent_token = token_store.register(root, parent_dir)
        nav_row = [
            InlineKeyboardButton(text="⬆️ .. (up)", callback_data=f"fs:d:{parent_token}:0")
        ]
        if parent_dir != root:
            nav_row.append(
                InlineKeyboardButton(text="🏠 Root", callback_data=f"fs:d:{ROOT_TOKEN}:0")
            )
        rows.append(nav_row)

    for entry in page_entries:
        try:
            resolved_entry = entry.resolve()
            resolved_entry.relative_to(root)
        except (OSError, ValueError):
            continue

        entry_token = token_store.register(root, resolved_entry)
        try:
            is_dir = resolved_entry.is_dir()
        except OSError:
            is_dir = False

        if is_dir:
            label = f"📁 {truncate_label(entry.name, MAX_DIR_NAME_LEN)}/"
            cb_data = f"fs:d:{entry_token}:0"
        else:
            try:
                size_str = format_size(resolved_entry.stat().st_size)
            except OSError:
                size_str = "?"
            label = f"📄 {truncate_label(entry.name, MAX_FILE_NAME_LEN)} ({size_str})"
            cb_data = f"fs:f:{entry_token}:{safe_page}"

        rows.append([InlineKeyboardButton(text=label, callback_data=cb_data)])

    if total_pages > 1:
        pager_row: list[InlineKeyboardButton] = []
        if safe_page > 0:
            pager_row.append(
                InlineKeyboardButton(
                    text="⬅️ Prev",
                    callback_data=f"fs:d:{dir_token}:{safe_page - 1}",
                )
            )
        pager_row.append(
            InlineKeyboardButton(
                text=f"{safe_page + 1} / {total_pages}",
                callback_data="fs:noop",
            )
        )
        if safe_page + 1 < total_pages:
            pager_row.append(
                InlineKeyboardButton(
                    text="Next ➡️",
                    callback_data=f"fs:d:{dir_token}:{safe_page + 1}",
                )
            )
        rows.append(pager_row)

    if rel != active_cwd_rel:
        rows.append(
            [
                InlineKeyboardButton(
                    text="📌 Set as working directory",
                    callback_data=f"fs:cwd:{dir_token}:{safe_page}",
                )
            ]
        )

    rows.append(
        [
            InlineKeyboardButton(
                text="📁+ New Folder",
                callback_data=f"fs:mkdir:{dir_token}:{safe_page}",
            ),
            InlineKeyboardButton(
                text="📄+ New File",
                callback_data=f"fs:mkfile:{dir_token}:{safe_page}",
            ),
        ]
    )

    if resolved_dir != root:
        rows.append(
            [
                InlineKeyboardButton(
                    text="🗑 Delete Folder",
                    callback_data=f"fs:deldir:{dir_token}:{safe_page}",
                )
            ]
        )

    rows.append(
        [
            InlineKeyboardButton(
                text="🔄 Refresh",
                callback_data=f"fs:d:{dir_token}:{safe_page}",
            ),
            InlineKeyboardButton(text="✖️ Close", callback_data="fs:close"),
        ]
    )

    return "\n".join(header_lines), InlineKeyboardMarkup(inline_keyboard=rows)


def render_file_menu(
    project_dir: Path,
    target_file: Path,
    token_store: PathTokenStore,
    *,
    return_page: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    root = project_dir.resolve()
    resolved_file = target_file.resolve()
    rel = rel_display(root, resolved_file)
    file_token = token_store.register(root, resolved_file)
    parent_token = token_store.register(root, resolved_file.parent)

    try:
        st = resolved_file.stat()
        size_line = f"📏 Size: <code>{format_size(st.st_size)}</code> ({st.st_size:,} bytes)"
        mtime_str = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        mtime_line = f"🕒 Modified: <code>{mtime_str}</code>"
    except OSError:
        size_line = "📏 Size: <code>unknown</code>"
        mtime_line = "🕒 Modified: <code>unknown</code>"

    text = (
        "📄 <b>File Menu</b>\n\n"
        f"📍 Path: <code>{html.escape(display_path_header(rel))}</code>\n"
        f"{size_line}\n"
        f"{mtime_line}\n\n"
        "Choose an action:"
    )

    rows = [
        [InlineKeyboardButton(text="📤 Send to Chat", callback_data=f"fs:send:{file_token}")],
        [
            InlineKeyboardButton(
                text="🗑 Delete File",
                callback_data=f"fs:del:{file_token}:{return_page}",
            )
        ],
        [
            InlineKeyboardButton(
                text="⬅️ Back to Folder",
                callback_data=f"fs:d:{parent_token}:{return_page}",
            ),
            InlineKeyboardButton(text="✖️ Close", callback_data="fs:close"),
        ],
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def render_delete_confirm(
    project_dir: Path,
    target_file: Path,
    token_store: PathTokenStore,
    *,
    return_page: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    root = project_dir.resolve()
    resolved_file = target_file.resolve()
    rel = rel_display(root, resolved_file)
    file_token = token_store.register(root, resolved_file)

    text = (
        "⚠️ <b>Confirm Deletion</b>\n\n"
        "Are you sure you want to delete this file?\n"
        f"📄 <code>{html.escape(display_path_header(rel))}</code>\n\n"
        "<i>This action cannot be undone.</i>"
    )

    rows = [
        [
            InlineKeyboardButton(
                text="🗑 Yes, delete",
                callback_data=f"fs:delok:{file_token}:{return_page}",
            )
        ],
        [
            InlineKeyboardButton(
                text="↩️ Cancel",
                callback_data=f"fs:f:{file_token}:{return_page}",
            )
        ],
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def render_delete_dir_confirm(
    project_dir: Path,
    target_dir: Path,
    token_store: PathTokenStore,
    *,
    return_page: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    root = project_dir.resolve()
    resolved_dir = target_dir.resolve()
    rel = rel_display(root, resolved_dir)
    dir_token = token_store.register(root, resolved_dir)

    entries, list_error = _list_directory_entries(resolved_dir)
    if list_error is not None:
        contents_note = f"⚠️ Could not inspect contents: <code>{html.escape(list_error)}</code>"
    elif entries:
        contents_note = (
            f"⚠️ Contains <b>{len(entries)}</b> item(s) — "
            "they will be deleted together with the folder."
        )
    else:
        contents_note = "Folder is empty."

    text = (
        "⚠️ <b>Confirm Folder Deletion</b>\n\n"
        "Are you sure you want to delete this folder?\n"
        f"📁 <code>{html.escape(display_path_header(rel))}</code>\n\n"
        f"{contents_note}\n"
        "<i>This action cannot be undone.</i>"
    )

    rows = [
        [
            InlineKeyboardButton(
                text="🗑 Yes, delete folder",
                callback_data=f"fs:deldirok:{dir_token}:{return_page}",
            )
        ],
        [
            InlineKeyboardButton(
                text="↩️ Cancel",
                callback_data=f"fs:d:{dir_token}:{return_page}",
            )
        ],
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def render_new_file_choice(
    project_dir: Path,
    target_dir: Path,
    token_store: PathTokenStore,
    *,
    return_page: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    root = project_dir.resolve()
    resolved_dir = target_dir.resolve()
    rel = rel_display(root, resolved_dir)
    dir_token = token_store.register(root, resolved_dir)

    text = (
        "📄 <b>New File</b>\n\n"
        f"📂 In directory: <code>{html.escape(display_path_header(rel))}</code>\n\n"
        "Choose how to add a file:"
    )

    rows = [
        [
            InlineKeyboardButton(
                text="✍️ Name & create a new file",
                callback_data=f"fs:mkfile_new:{dir_token}:{return_page}",
            )
        ],
        [
            InlineKeyboardButton(
                text="📥 Upload file from chat",
                callback_data=f"fs:mkfile_up:{dir_token}:{return_page}",
            )
        ],
        [
            InlineKeyboardButton(
                text="↩️ Cancel",
                callback_data=f"fs:d:{dir_token}:{return_page}",
            )
        ],
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def render_create_prompt(
    project_dir: Path,
    target_dir: Path,
    token_store: PathTokenStore,
    *,
    kind: str,
    return_page: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    root = project_dir.resolve()
    resolved_dir = target_dir.resolve()
    rel = rel_display(root, resolved_dir)
    dir_token = token_store.register(root, resolved_dir)

    if kind == "mkdir":
        text = (
            "📁 <b>Create New Folder</b>\n\n"
            f"📂 In directory: <code>{html.escape(display_path_header(rel))}</code>\n\n"
            "Send the <b>folder name</b> as your next message in this topic.\n"
            "<i>Nested paths are supported, e.g.:</i> <code>docs/notes</code>"
        )
    elif kind == "upload":
        text = (
            "📥 <b>Upload File to Project</b>\n\n"
            f"📂 In directory: <code>{html.escape(display_path_header(rel))}</code>\n\n"
            "Send a <b>file (document) or photo</b> as your next message in this topic — "
            "it will be saved directly into this folder.\n"
            "<i>Optionally specify a custom filename in the message caption.</i>"
        )
    else:
        text = (
            "📄 <b>Create New File</b>\n\n"
            f"📂 In directory: <code>{html.escape(display_path_header(rel))}</code>\n\n"
            "Send the <b>file name</b> as your next message in this topic.\n"
            "To write initial content right away, put it starting on the second line:\n"
            "<pre>notes.txt\nFile content here...</pre>"
        )

    rows = [
        [
            InlineKeyboardButton(
                text="↩️ Cancel",
                callback_data=f"fs:cancelop:{dir_token}:{return_page}",
            )
        ]
    ]
    return text, InlineKeyboardMarkup(inline_keyboard=rows)
