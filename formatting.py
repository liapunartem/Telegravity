from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from acp_runner import StreamProgress

TELEGRAM_MAX_MESSAGE_LEN = 4096
SAFE_CHUNK_LEN = 3600

_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_FILE_LINK_RE = re.compile(r"\[([^\]]+)\]\((file://[^)\s]+)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_STRIKE_RE = re.compile(r"~~(.+?)~~", re.DOTALL)
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")


def markdown_to_telegram_html(text: str) -> str:
    """Converts common Markdown formatting into safe Telegram HTML.

    Fenced code blocks and inline code spans are extracted first so inner text is
    strictly HTML-escaped and never corrupted by inline formatting regexes.
    """
    if not text:
        return ""

    placeholders: list[str] = []

    def _stash(rendered_html: str) -> str:
        token = f"\x00PH{len(placeholders)}\x00"
        placeholders.append(rendered_html)
        return token

    def _replace_fenced(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        code = html.escape(match.group(2).rstrip("\n"))
        if lang:
            safe_lang = html.escape(lang, quote=True)
            return _stash(f'<pre><code class="language-{safe_lang}">{code}</code></pre>')
        return _stash(f"<pre><code>{code}</code></pre>")

    work = _FENCED_CODE_RE.sub(_replace_fenced, text)

    def _replace_inline_code(match: re.Match[str]) -> str:
        return _stash(f"<code>{html.escape(match.group(1))}</code>")

    work = _INLINE_CODE_RE.sub(_replace_inline_code, work)

    def _replace_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1))
        url = html.escape(match.group(2), quote=True)
        return _stash(f'<a href="{url}">{label}</a>')

    work = _LINK_RE.sub(_replace_link, work)

    def _replace_file_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1))
        return _stash(f"<code>{label}</code>")

    work = _FILE_LINK_RE.sub(_replace_file_link, work)

    # Escape all remaining raw text before inserting Telegram HTML tags
    work = html.escape(work)

    # Headings -> bold lines
    work = _HEADING_RE.sub(r"<b>\2</b>", work)
    # Bold, strikethrough, italic
    work = _BOLD_RE.sub(r"<b>\1</b>", work)
    work = _STRIKE_RE.sub(r"<s>\1</s>", work)
    work = _ITALIC_RE.sub(r"<i>\1</i>", work)

    # Restore stashed HTML fragments
    for idx, fragment in enumerate(placeholders):
        work = work.replace(f"\x00PH{idx}\x00", fragment)

    return work


def split_markdown_chunks(text: str, max_len: int = SAFE_CHUNK_LEN) -> list[str]:
    """Splits long Markdown text into chunks <= max_len while keeping fenced code blocks closed."""
    if not text:
        return []
    if len(text) <= max_len:
        return [text]

    chunks: list[str] = []
    remaining = text
    open_fence_lang: str | None = None

    while remaining:
        safe_fence_lang = open_fence_lang[:32] if open_fence_lang is not None else None
        prefix = f"```{safe_fence_lang}\n" if safe_fence_lang is not None else ""
        budget = max_len - len(prefix) - 8  # Reserve space for closing ```
        if budget < 32:
            prefix = "```\n" if safe_fence_lang is not None else ""
            budget = max(32, max_len - len(prefix) - 8)

        if len(remaining) <= budget:
            chunk = prefix + remaining
            chunks.append(chunk)
            break

        # Prefer splitting at paragraph or line boundary
        split_at = remaining.rfind("\n\n", 0, budget)
        if split_at < budget // 3:
            split_at = remaining.rfind("\n", 0, budget)
        if split_at < budget // 3:
            split_at = remaining.rfind(" ", 0, budget)
        if split_at <= 0:
            split_at = budget

        part = remaining[:split_at]
        remaining = remaining[split_at:].lstrip("\n")

        # Track whether a fenced code block stays open at the end of `part`
        fence_lang = open_fence_lang
        for line in part.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                # Single-line inline triple-backtick span like ```foo``` opens and closes on the same line
                if len(stripped) > 3 and stripped.endswith("```") and stripped.count("```") >= 2:
                    continue
                if fence_lang is None:
                    fence_lang = stripped[3:].strip()
                else:
                    fence_lang = None

        chunk = prefix + part
        if fence_lang is not None:
            chunk = chunk.rstrip("\n") + "\n```"

        chunks.append(chunk)
        open_fence_lang = fence_lang

    return chunks


def render_live_status(progress: StreamProgress, cli_label: str = "Antigravity ACP") -> str:
    """Renders a compact Telegram HTML progress snapshot while the CLI is running."""
    elapsed = int(progress.elapsed_seconds)
    header = f"⏳ <b>{html.escape(cli_label)} is working...</b> ({elapsed}s)"
    if progress.model:
        header += f" · <code>{html.escape(progress.model)}</code>"

    lines: list[str] = [header]

    if progress.tools:
        recent_tools = progress.tools[-6:]
        lines.append("")
        lines.append("<b>Tools:</b>")
        for tool in recent_tools:
            icon = "🔄" if tool.status == "running" else ("✅" if tool.status == "success" else "❌")
            name = html.escape(tool.tool_name)
            if tool.summary:
                lines.append(f"{icon} <code>{name}</code> — <code>{html.escape(tool.summary)}</code>")
            else:
                lines.append(f"{icon} <code>{name}</code>")

    if progress.text.strip():
        preview = progress.text.strip()
        max_preview = 2600
        if len(preview) > max_preview:
            preview = "…\n" + preview[-max_preview:]
        lines.append("")
        lines.append(markdown_to_telegram_html(preview))

    rendered = "\n".join(lines)
    if len(rendered) > TELEGRAM_MAX_MESSAGE_LEN - 64:
        # Fallback to plain escaped preview if HTML tags pushed length over 4096
        plain_preview = progress.text.strip()[-2000:]
        rendered = f"{header}\n\n<pre>{html.escape(plain_preview)}</pre>"
    return rendered
