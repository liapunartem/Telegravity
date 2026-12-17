# Telegravity — Antigravity ACP (`agy acp`) Telegram Bot

A Telegram bot built with **`aiogram 3`** for remote interaction with **Antigravity ACP (`agy acp`)** via **Telegram Supergroups with Topics**, **private chats (DM)**, and an **Admin DM** control panel.

> **Requirements:** Python `>= 3.10` and an installed, authenticated [Antigravity CLI (`agy`)](https://antigravity.google/cli).

---

## Access, Security & Session Architecture

- **Three chat types (`supergroup`, `private chat`, `admin panel`)**:
  - **Supergroup (`chat_id < 0`)**: each Forum Topic gets its own pinned session; different topics run in parallel, and when a topic is deleted in Telegram, the bot automatically cleans up its disk session (`agy conversations clean --yes <id>`).
  - **Private chat (`chat_id > 0`)**: a direct user chat with all supergroup configuration options and **one pinned session** per chat.
  - **Admin Panel (Admin DM, restricted to `ADMIN_USER_IDS` in `.env`)**: full computer access without a single-folder restriction (`/files`, `/sh`, any working directory), remote bot restart (`/restart`), and management of all chats via `/admin` and `/chats`.
- **Dedicated ACP worker process per chat/group (`agy acp --stdio`)**:
  - Each chat/supergroup and Admin DM runs in its own isolated ACP worker; process status (PID, active tasks, idle time) and lifecycle controls (stop / restart / reset sessions on disk) are available right inside each chat's detail view in `/chats`.
  - Interactive Telegram permission cards (*Allow once / Allow always / Reject / 🛑 Cancel*); once approved, rejected, or cancelled, the permission card is automatically removed from the chat. Default approval mode is **`default`**.
  - **Busy-chat settings lock & auto-restart**: while the agent is executing a task in a chat, changing that chat's settings (or working directory) is locked until completion or `/cancel`. Whenever settings change while idle, the chat's ACP worker automatically restarts with the updated configuration.
  - In **`/plan`** mode, the bot automatically sends newly created/updated plan `.md` artifacts to Telegram with **`✅ Approve Plan`** (immediately executes in the chat's configured mode) and **`❌ Reject Plan`** buttons.
- **Backend-governed permissions and settings (`groups.json` or `/chats` in Admin DM)**:
  - Send `/status` in any supergroup or private chat and it automatically appears in the **`➕ Add Chat`** wizard in the Admin Panel.
  - `groups.json` **hot-reloads** automatically without restarting the bot; worker profiles update automatically on change.
  - **Per-chat `/settings` with admin lock (`lock_settings`)**: full-agent chats (`allow_computer_access: true`) can configure safe model & behavior settings via `/settings` (*Model*, *Effort*, *Approval Mode*, *System Prompt*, *Response format*, *Timeout*, and *Reset Session(s)*). Security boundaries and infrastructure controls (*working_dir*, *Agent / Chat-only*, *Rename*, *ACP worker stop/restart*, *Delete Chat*, and *Lock /settings*) remain Admin-only in `/chats`. Administrators can toggle **`🔒 Lock /settings`** per chat in `/chats` (or set `"lock_settings": true` in `groups.json`) to freeze `/settings` for that chat.
- **Two operating modes per chat**:
  1. **Full Agent (`"allow_computer_access": true`)** — scoped to `working_dir`:
     - The ACP worker runs with `--sandbox` (never `--dangerously-skip-permissions`) rooted at `working_dir`.
     - The initial system prompt enforces `working_dir` boundaries and forbids modifying bot config files.
     - The interactive file manager (`/files`) enforces `working_dir` boundaries and protects bot config files (`groups.json`, `.env`, `state.json`, `runtime_settings.json`).
     - Uploaded documents, photos, voice messages, and audio files are saved inside `<working_dir>/.telegram_uploads/`.
     - 🔒 **`/sh` is Admin DM only:** host shell execution via `/sh` is strictly restricted to **Admin DM** (`ADMIN_USER_IDS`) and cannot be run from supergroups or non-admin private chats.
  2. **Chat-Only (`"allow_computer_access": false`)** — text conversation only:
     - All system commands (`/files`, `/sh`, file/photo uploads, artifact auto-delivery, native slash commands) are blocked.
     - The ACP worker runs inside an empty `chat_sandbox/` folder with `--sandbox --include-default-customizations=false`, in `plan` mode, and forcibly rejects all tool permission requests (`session/request_permission`).

---

## Quick Start

### 1. Install & Authenticate Antigravity CLI (`agy`)

**Windows (PowerShell):**
```powershell
irm https://antigravity.google/cli/install.ps1 | iex
agy --version
agy models
agy
```

### 2. Install Python Dependencies

```powershell
git clone https://github.com/<your-username>/Telegravity.git
cd Telegravity
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On Linux/macOS, activate the virtual environment with `source .venv/bin/activate`.)*

### 3. Configure `.env` and `groups.json`

1. Copy `.env.example` to `.env`, set `TELEGRAM_BOT_TOKEN`, and optionally set `ADMIN_USER_IDS`.
2. Create a private Telegram group, enable **Topics** (converting it into a supergroup), add the bot, and grant it **administrator** privileges.
3. Run `python main.py` and send `/status` in the group or private chat — the bot replies with `chat_id`, `user_id`, and a ready-to-use JSON snippet.
4. Add the chat via `/chats` in Admin DM, or copy `groups.example.json` to `groups.json`:

```json
{
  "groups": [
    {
      "chat_id": -1001234567890,
      "name": "My Project Workspace (Full Agent)",
      "allow_computer_access": true,
      "working_dir": "C:\\Path\\To\\MyProject",
      "model": "gemini-4-argon",
      "effort": "high",
      "approval_mode": "default",
      "timeout_seconds": 1200
    },
    {
      "chat_id": -1009876543210,
      "name": "Discussion Group (Chat-Only)",
      "allow_computer_access": false,
      "model": "gemini-4-neon",
      "effort": "medium"
    }
  ]
}
```

#### Environment Variables (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `TELEGRAM_BOT_TOKEN` | Yes | — | Telegram Bot API token from `@BotFather` |
| `ADMIN_USER_IDS` | No | *(disabled)* | Comma-separated Telegram User IDs with Admin DM access (`/admin`, `/chats`, `/restart`) |
| `AGY_CLI_PATH` | No | `agy` | Path to the Antigravity CLI executable |
| `AGY_MODEL` | No | *(CLI default)* | Default model (falls back to `GEMINI_MODEL`) |
| `AGY_EFFORT` | No | *(CLI default)* | Reasoning effort (`low` / `medium` / `high` / `xhigh` / `max`) |
| `AGY_APPROVAL_MODE` | No | `default` | Default approval policy (`default` / `auto_edit` / `plan` / `yolo`; falls back to `GEMINI_APPROVAL_MODE`) |
| `AGY_TIMEOUT_SECONDS` | No | `1200` | Per-request timeout in seconds, minimum `30` (falls back to `GEMINI_TIMEOUT_SECONDS`) |
| `GROUPS_CONFIG_PATH` | No | `groups.json` | Path to the chat access configuration file |
| `AGY_BRAIN_DIR` | No | `~/.gemini/antigravity-cli/brain` | Antigravity plan artifacts directory |
| `GEMINI_API_KEY` | No | — | Optional API key if required by your CLI setup |

#### `groups.json` Entry Fields

| Field | Required | Description |
|---|---|---|
| `chat_id` | Yes | Negative supergroup ID (`-100...`) or positive private user chat ID |
| `allow_computer_access` | Yes | `true` — full agent scoped to `working_dir`; `false` — text chat only |
| `working_dir` | Yes, if `allow_computer_access: true` | Existing folder on disk; both the agent and `/files` are scoped to it |
| `name` | No | Display name in status messages, Admin Panel, and logs |
| `model` | No | Agent model (e.g. `gemini-4-argon`, `gemini-4-neon`) |
| `effort` | No | Reasoning depth (`low` / `medium` / `high` / `xhigh` / `max`) |
| `approval_mode` | No | Permission policy (`default` / `auto_edit` / `plan` / `yolo`) |
| `system_prompt` | No | Extra system instructions prepended to the first turn of a session |
| `timeout_seconds` | No | Per-chat request timeout in seconds |
| `response_mode` | No | Response delivery format: `message` (default) or `file` (`response.md` attachment) |
| `lock_settings` | No | Lock `/settings` in this chat so only admins in `/chats` can change its settings (default `false`) |

---

## Bot Commands

| Command | Availability | Description |
|---|---|---|
| *Any text message* | All authorized chats | Sends a prompt to the pinned session of the current topic / chat |
| *File / photo + caption* | `allow_computer_access: true` & Admin DM | Saves the file to `<working_dir>/.telegram_uploads/` and passes it to the agent |
| *Voice / audio message* | All authorized chats | Sends inline ACP audio (if supported by backend) and saves to `.telegram_uploads/` for computer-access chats & Admin DM |
| `/start` | All chats | Welcome message or opens Admin Panel (in Admin DM) |
| `/status` | All chats | Topic status, `Chat ID`, `User ID`, settings, active sessions, and account quota |
| `/settings` | Computer-access chats (when unlocked) & Admin DM | Configure safe model & behavior settings (Model, Effort, Approval Mode, System Prompt, Response format, Timeout) and reset sessions |
| `/plan <task>` | Computer-access chats & Admin DM | Creates an implementation plan (auto-sends the `.md` artifact with Approve / Reject buttons) |
| `/goal`, `/grill-me`, `/boost`, `/compact`, `/learn`, `/browser`, `/teamwork`, `/schedule` | Computer-access chats & Admin DM | Forwarded directly as native Antigravity slash commands |
| `/cancel` | All authorized chats | Cancels the active request or pending interactive input in the current topic |
| `/files` | `allow_computer_access: true` & Admin DM | Interactive file manager (browse, create/delete, upload, and send files) |
| `/sh <command>` | Admin DM only | Runs a host shell command in the Admin DM working directory |
| `/admin` | Admin DM only | Main Admin Panel |
| `/chats` | Admin DM only | Manage all chats, settings, disk session resets, and ACP workers |
| `/restart [seconds]` | Admin DM only | Gracefully restarts the Telegravity bot process (default delay: `10s`) |

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
