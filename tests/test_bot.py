from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

BOT_DIR = Path(__file__).resolve().parent.parent
if str(BOT_DIR) not in sys.path:
    sys.path.insert(0, str(BOT_DIR))

from config import Config, GroupConfig, GroupConfigRegistry, load_groups_config
from file_browser import (
    ROOT_TOKEN,
    PathTokenStore,
    format_size,
    is_protected_path,
    render_create_prompt,
    render_delete_confirm,
    render_delete_dir_confirm,
    render_directory_view,
    render_file_menu,
    render_new_file_choice,
    resolve_within_project,
    validate_new_entry_path,
)
from formatting import markdown_to_telegram_html, render_live_status, split_markdown_chunks
from acp_runner import (
    AcpRunner,
    AcpTurnAccumulator,
    GeminiResult,
    QuotaBucket,
    QuotaGroup,
    StreamProgress,
    parse_agy_usage_output,
    resolve_agy_executable,
    summarize_tool_parameters,
)
from storage import StateStorage, make_session_key, parse_session_key


def _make_test_config(tmp_path: Path, groups: dict[int, GroupConfig]) -> Config:
    return Config(
        bot_token="123:ABC",
        groups=groups,
        groups_config_path=tmp_path / "groups.json",
        agy_cli_path="agy",
        default_model="gemini-4-neon",
        default_effort="high",
        default_approval_mode="default",
        command_timeout=600,
        enable_shell_command=False,
        state_file=tmp_path / "state.json",
        chat_sandbox_dir=tmp_path / "chat_sandbox",
        runtime_settings_file=tmp_path / "runtime_settings.json",
    )


class TestFormatting(unittest.TestCase):
    def test_markdown_to_telegram_html_escapes_and_formats(self) -> None:
        md = (
            "# Title\n"
            "Check **bold**, *italic*, ~~old~~, `a < b & c`, [site](https://example.com), "
            "and [implementation_plan.md](file:///C:/Projects/demo/plan.md).\n\n"
            "```python\n"
            "if x < 10 and y > 2:\n"
            "    print('ok')\n"
            "```\n"
        )
        rendered = markdown_to_telegram_html(md)
        self.assertIn("<b>Title</b>", rendered)
        self.assertIn("<b>bold</b>", rendered)
        self.assertIn("<i>italic</i>", rendered)
        self.assertIn("<s>old</s>", rendered)
        self.assertIn("<code>a &lt; b &amp; c</code>", rendered)
        self.assertIn('<a href="https://example.com">site</a>', rendered)
        self.assertIn("<code>implementation_plan.md</code>", rendered)
        self.assertNotIn("file:///", rendered)
        self.assertIn('<pre><code class="language-python">if x &lt; 10 and y &gt; 2:', rendered)

    def test_split_markdown_chunks_preserves_fenced_code_blocks(self) -> None:
        code_lines = "\n".join(f"line_{i} = {i}" for i in range(120))
        md = f"Intro text\n\n```python\n{code_lines}\n```\n\nOutro."
        chunks = split_markdown_chunks(md, max_len=400)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 420)
            self.assertEqual(chunk.count("```") % 2, 0, f"Unbalanced fence in chunk:\n{chunk}")


class TestAcpCore(unittest.TestCase):
    def test_summarize_tool_parameters(self) -> None:
        self.assertEqual(summarize_tool_parameters({"command": "pytest -q"}), "pytest -q")
        self.assertEqual(summarize_tool_parameters({"file_path": "src/main.py"}), "src/main.py")
        self.assertEqual(summarize_tool_parameters({}), "")

    def test_resolve_agy_executable_auto_discovers_candidate_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agy_dir = Path(tmp) / "agy_bin"
            agy_dir.mkdir()
            fake_exe = agy_dir / ("agy.exe" if os.name == "nt" else "agy")
            fake_exe.write_text("", encoding="utf-8")

            with (
                patch("acp_runner.shutil.which", return_value=None),
                patch("acp_runner._candidate_bin_dirs", return_value=[agy_dir]),
            ):
                resolved = resolve_agy_executable("agy")
            self.assertEqual(resolved, [str(fake_exe.resolve())])

    def test_worker_profiles_sandbox_admin_and_chat_only(self) -> None:
        runner = AcpRunner(cli_path="agy")
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            chat_sb = Path(tmp) / "chat_sandbox"
            chat_sb.mkdir()
            with patch("acp_runner.resolve_agy_executable", return_value=["C:\\agy\\agy.exe"]):
                # Dedicated 1:1 ACP worker per chat/group even when sharing the same working_dir
                w_grp1 = runner._get_or_create_worker(
                    chat_id=-1001, workspace_root=ws, unrestricted=False, allow_computer_access=True
                )
                w_grp2 = runner._get_or_create_worker(
                    chat_id=-1002, workspace_root=ws, unrestricted=False, allow_computer_access=True
                )
                w_priv = runner._get_or_create_worker(
                    chat_id=9001, workspace_root=chat_sb, unrestricted=False, allow_computer_access=False
                )
                w_adm = runner._get_or_create_worker(
                    chat_id=4200, workspace_root=ws, unrestricted=True, allow_computer_access=True
                )
            self.assertIsNot(w_grp1, w_grp2)
            self.assertEqual(w_grp1.worker_key, "chat:-1001")
            self.assertEqual(w_grp2.worker_key, "chat:-1002")
            self.assertTrue(w_grp1.sandbox)
            self.assertIn("--sandbox", w_grp1._argv)
            self.assertEqual(w_priv.worker_key, "chat:9001")
            self.assertTrue(w_priv.sandbox)
            self.assertEqual(w_adm.worker_key, "admin:4200")
            self.assertFalse(w_adm.sandbox)
            self.assertNotIn("--sandbox", w_adm._argv)

            # stop_worker terminates only the targeted worker
            w_grp1.shutdown = AsyncMock()
            w_grp1._proc = MagicMock(returncode=None, pid=1111)
            w_grp1.initialized = True
            self.assertIsNotNone(runner.get_worker_info("chat:-1001"))
            self.assertTrue(_step_coro(runner.stop_worker("chat:-1001")))
            w_grp1.shutdown.assert_awaited_once()
            self.assertIsNone(runner.get_worker_info("chat:-1001"))
            self.assertIn("chat:-1002", runner._workers)


class TestGroupsConfigAndStorage(unittest.TestCase):
    def test_load_groups_config_validates_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            ws.mkdir()
            groups_path = Path(tmp) / "groups.json"
            groups_path.write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "chat_id": -100111111,
                                "name": "Agent Group",
                                "allow_computer_access": True,
                                "working_dir": str(ws),
                                "model": "gemini-4-argon",
                                "effort": "high",
                                "approval_mode": "auto_edit",
                                "enable_shell_command": True,
                                "timeout_seconds": 900,
                            },
                            {
                                "chat_id": -100222222,
                                "name": "Chat Group",
                                "allow_computer_access": False,
                                "working_dir": str(ws),  # Must be ignored for chat-only!
                                "enable_shell_command": True,  # Must be forced False!
                                "model": "gemini-4-neon",
                                "system_prompt": "Be concise.",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            groups = load_groups_config(groups_path)
            self.assertEqual(len(groups), 2)

            agent_grp = groups[-100111111]
            self.assertTrue(agent_grp.allow_computer_access)
            self.assertEqual(agent_grp.working_dir, ws.resolve())
            self.assertEqual(agent_grp.model, "gemini-4-argon")
            self.assertEqual(agent_grp.effort, "high")
            self.assertEqual(agent_grp.approval_mode, "auto_edit")
            # Legacy enable_shell_command is silently ignored (/sh is strictly Admin DM only)
            self.assertFalse(agent_grp.enable_shell_command)
            self.assertEqual(agent_grp.timeout_seconds, 900)

            chat_grp = groups[-100222222]
            self.assertFalse(chat_grp.allow_computer_access)
            self.assertIsNone(chat_grp.working_dir)
            self.assertFalse(chat_grp.enable_shell_command)
            self.assertEqual(chat_grp.system_prompt, "Be concise.")

    def test_load_groups_config_rejects_invalid_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"

            # Zero chat_id rejected
            p.write_text(json.dumps({"groups": [{"chat_id": 0, "allow_computer_access": False}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_groups_config(p)

            # Positive chat_id accepted as a private chat
            p.write_text(
                json.dumps({"groups": [{"chat_id": 12345, "name": "Alice", "allow_computer_access": False}]}),
                encoding="utf-8",
            )
            loaded_priv = load_groups_config(p)
            self.assertIn(12345, loaded_priv)
            self.assertTrue(loaded_priv[12345].is_private)
            self.assertEqual(loaded_priv[12345].chat_type, "private")

            # Missing working_dir when allow_computer_access=true rejected
            p.write_text(json.dumps({"groups": [{"chat_id": -100123, "allow_computer_access": True}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_groups_config(p)

            # Non-existent working_dir rejected
            p.write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "chat_id": -100123,
                                "allow_computer_access": True,
                                "working_dir": str(Path(tmp) / "does_not_exist"),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_groups_config(p)

            # Duplicate chat_id rejected
            p.write_text(
                json.dumps(
                    {
                        "groups": [
                            {"chat_id": -100123, "allow_computer_access": False},
                            {"chat_id": -100123, "allow_computer_access": False},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_groups_config(p)

    def test_groups_registry_hot_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            groups_path = Path(tmp) / "groups.json"
            groups_path.write_text(
                json.dumps({"groups": [{"chat_id": -1001, "name": "V1", "allow_computer_access": False}]}),
                encoding="utf-8",
            )
            initial = load_groups_config(groups_path)
            registry = GroupConfigRegistry(groups_path, initial)
            self.assertEqual(registry.get(-1001).name, "V1")
            self.assertIsNone(registry.get(-1002))

            # Modify file with a newer mtime
            time.sleep(0.02)
            groups_path.write_text(
                json.dumps(
                    {
                        "groups": [
                            {"chat_id": -1001, "name": "V2", "allow_computer_access": False},
                            {"chat_id": -1002, "name": "New", "allow_computer_access": False},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            os.utime(groups_path, (time.time() + 2, time.time() + 2))
            self.assertEqual(registry.get(-1001).name, "V2")
            self.assertEqual(registry.get(-1002).name, "New")

    def test_config_from_env_loads_groups_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            ws = Path(tmp) / "proj"
            ws.mkdir()
            groups_file = Path(tmp) / "groups.json"
            groups_file.write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "chat_id": -100555,
                                "name": "Demo Project",
                                "allow_computer_access": True,
                                "working_dir": str(ws),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "TELEGRAM_BOT_TOKEN": "123:ABC",
                    "GROUPS_CONFIG_PATH": str(groups_file),
                    "CLI_BACKEND": "agy",
                    "AGY_MODEL": "gemini-4-argon",
                    "GEMINI_APPROVAL_MODE": "yolo",
                },
                clear=True,
            ):
                cfg = Config.from_env(env_path=env_file)
            self.assertEqual(cfg.bot_token, "123:ABC")
            self.assertEqual(cfg.agy_cli_path, "agy")
            grp = cfg.get_group(-100555)
            self.assertIsNotNone(grp)
            self.assertEqual(grp.working_dir, ws.resolve())

    def test_state_storage_topic_isolation_and_migration(self) -> None:
        self.assertEqual(make_session_key(-100123, 55), "-100123:55")
        self.assertEqual(make_session_key(-100123, None), "-100123:0")
        self.assertEqual(parse_session_key("-100123:55"), (-100123, 55))
        self.assertEqual(parse_session_key("-100123:0"), (-100123, None))

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            s1 = StateStorage(state_path, backend="agy")
            k1 = make_session_key(-1001, 10)
            k2 = make_session_key(-1001, 20)
            k_other = make_session_key(-1002, 10)

            s1.update(k1, session_id="sid-a", topic_name="Topic A")
            s1.update(k2, session_id="sid-b", topic_name="Topic B")
            s1.update(k_other, session_id="sid-other", topic_name="Other")

            self.assertEqual(s1.find_session_owner("sid-a"), -1001)
            self.assertEqual(s1.find_session_owner("sid-other"), -1002)
            self.assertEqual(s1.group_session_ids(-1001), {"sid-a", "sid-b"})

            # Persistence & deletion of a topic
            s2 = StateStorage(state_path, backend="agy")
            self.assertEqual(len(s2.list_group_topics(-1001)), 2)
            self.assertEqual(len(s2.list_all_topics()), 3)
            removed = s2.delete_topic(k1)
            self.assertIsNotNone(removed)
            self.assertEqual(removed.session_id, "sid-a")
            self.assertIsNone(s2.get_if_exists(k1))
            self.assertEqual(s2.get(k2).session_id, "sid-b")
            self.assertEqual(s2.group_session_ids(-1001), {"sid-b"})

            # Legacy multi-session, per-topic config, and token fields are stripped automatically on load
            legacy_raw = json.loads(state_path.read_text(encoding="utf-8"))
            legacy_raw[k2]["known_session_ids"] = ["sid-old", "sid-b"]
            legacy_raw[k2]["model"] = "gemini-4-hydrogen"
            legacy_raw[k2]["effort"] = "low"
            legacy_raw[k2]["approval_mode"] = "plan"
            legacy_raw[k2]["session_total_tokens"] = 12345
            legacy_raw[k2]["total_tokens"] = 99999
            legacy_raw[k2]["total_requests"] = 7
            state_path.write_text(json.dumps(legacy_raw), encoding="utf-8")
            s3 = StateStorage(state_path, backend="agy")
            self.assertEqual(s3.get(k2).session_id, "sid-b")
            migrated_raw = json.loads(state_path.read_text(encoding="utf-8"))
            for removed_key in (
                "known_session_ids",
                "model",
                "effort",
                "approval_mode",
                "session_total_tokens",
                "total_tokens",
                "total_requests",
            ):
                self.assertNotIn(removed_key, migrated_raw[k2])


class TestFileBrowser(unittest.TestCase):
    def _all_buttons(self, markup):
        return [btn for row in markup.inline_keyboard for btn in row]

    def test_token_store_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            deep = root / "very_long_directory_name_for_testing_limits" / "nested_subfolder_level_2"
            deep.mkdir(parents=True)
            target_file = deep / "a_file_with_a_very_long_name_for_telegram_callback_limit.txt"
            target_file.write_text("hello", encoding="utf-8")

            store = PathTokenStore()
            self.assertEqual(store.register(root, root), ROOT_TOKEN)
            self.assertEqual(store.resolve(root, ROOT_TOKEN), root.resolve())

            token = store.register(root, target_file)
            self.assertLessEqual(len(token.encode("utf-8")), 16)
            self.assertEqual(store.resolve(root, token), target_file.resolve())
            self.assertIsNone(store.resolve(root, "nonexistent123"))

            self.assertIsNone(resolve_within_project(root, root, "../outside.txt"))
            self.assertIsNone(resolve_within_project(root, deep, "../../../outside.txt"))

            # New entry path validation
            ok_path, err = validate_new_entry_path(root, root, "docs/notes.md")
            self.assertIsNone(err)
            self.assertEqual(ok_path, (root / "docs" / "notes.md").resolve())

            for bad_name in ("", "  ", "../escape", "/abs/path", "C:\\win", "bad*name", "CON", "nul.txt", "trail."):
                bad_path, bad_err = validate_new_entry_path(root, root, bad_name)
                self.assertIsNone(bad_path, f"Expected rejection for {bad_name!r}")
                self.assertIsNotNone(bad_err)

            protected_cfg = root / "sub" / "groups.json"
            self.assertTrue(is_protected_path(protected_cfg, (protected_cfg,)))
            self.assertTrue(is_protected_path(root / "sub", (protected_cfg,)))
            self.assertFalse(is_protected_path(root / "other", (protected_cfg,)))

    def test_directory_and_file_menus_structure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            sub = root / "sub_folder"
            nested = sub / "nested_folder"
            nested.mkdir(parents=True)
            (root / "audio.txt").write_text("compressor basics", encoding="utf-8")
            f2 = nested / "notes.md"
            f2.write_text("hello world", encoding="utf-8")

            store = PathTokenStore()
            text_root, kb_root = render_directory_view(root, root, store)
            root_buttons = self._all_buttons(kb_root)
            self.assertIn("File Manager", text_root)
            self.assertFalse(any(".. (up)" in b.text for b in root_buttons))
            self.assertFalse(any("Delete Folder" in b.text for b in root_buttons))
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:mkdir:") for b in root_buttons))
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:mkfile:") for b in root_buttons))
            item_labels = [b.text for b in root_buttons if b.text.startswith(("📁", "📄")) and not b.text.startswith(("📁+", "📄+"))]
            self.assertEqual(len(item_labels), 2)
            self.assertTrue(item_labels[0].startswith("📁 sub_folder/"))
            self.assertTrue(item_labels[1].startswith("📄 audio.txt"))

            for btn in root_buttons:
                self.assertLessEqual(len((btn.callback_data or "").encode("utf-8")), 64)

            _, kb_nested = render_directory_view(root, nested, store)
            nested_buttons = self._all_buttons(kb_nested)
            nested_texts = [b.text for b in nested_buttons]
            self.assertIn("⬆️ .. (up)", nested_texts)
            self.assertIn("🏠 Root", nested_texts)
            self.assertIn("🗑 Delete Folder", nested_texts)
            for btn in nested_buttons:
                self.assertLessEqual(len((btn.callback_data or "").encode("utf-8")), 64)

            del_dir_text, kb_del_dir = render_delete_dir_confirm(root, nested, store)
            self.assertIn("Confirm Folder Deletion", del_dir_text)
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:deldirok:") for b in self._all_buttons(kb_del_dir)))

            choice_text, kb_choice = render_new_file_choice(root, nested, store)
            self.assertIn("Choose how to add a file", choice_text)
            choice_btns = self._all_buttons(kb_choice)
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:mkfile_new:") for b in choice_btns))
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:mkfile_up:") for b in choice_btns))
            for btn in choice_btns:
                self.assertLessEqual(len((btn.callback_data or "").encode("utf-8")), 64)

            mk_text, kb_mk = render_create_prompt(root, nested, store, kind="mkfile")
            self.assertIn("Create New File", mk_text)
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:cancelop:") for b in self._all_buttons(kb_mk)))

            file_text, kb_file = render_file_menu(root, f2, store, return_page=0)
            file_buttons = self._all_buttons(kb_file)
            self.assertIn("/sub_folder/nested_folder/notes.md", file_text)
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:send:") for b in file_buttons))
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:del:") for b in file_buttons))

            del_text, kb_del = render_delete_confirm(root, f2, store, return_page=0)
            del_buttons = self._all_buttons(kb_del)
            self.assertIn("Confirm Deletion", del_text)
            self.assertTrue(any(b.callback_data and b.callback_data.startswith("fs:delok:") for b in del_buttons))

    def test_directory_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            for i in range(15):
                (root / f"file_{i:02d}.txt").write_text("x", encoding="utf-8")

            store = PathTokenStore()
            text_p0, kb_p0 = render_directory_view(root, root, store, page=0, items_per_page=10)
            self.assertIn("Page 1/2", text_p0)
            p0_files = [b for b in self._all_buttons(kb_p0) if b.text.startswith("📄 ")]
            self.assertEqual(len(p0_files), 10)

            text_p1, kb_p1 = render_directory_view(root, root, store, page=1, items_per_page=10)
            self.assertIn("Page 2/2", text_p1)
            p1_files = [b for b in self._all_buttons(kb_p1) if b.text.startswith("📄 ")]
            self.assertEqual(len(p1_files), 5)

    def test_format_size(self) -> None:
        self.assertEqual(format_size(512), "512 B")
        self.assertEqual(format_size(2048), "2.0 KB")
        self.assertEqual(format_size(3 * 1024 * 1024), "3.0 MB")


class TestQuotaParsing(unittest.TestCase):
    def test_parse_agy_usage_json_and_tsv(self) -> None:
        sample_json = (
            '{"status":"SUCCESS","command":{"name":"usage","data":{"groups":['
            '{"name":"Gemini Models","buckets":['
            '{"window":"weekly","name":"Weekly Limit Remaining","remaining_fraction":0.96,"reset_time":"2026-12-09T09:27:52Z"},'
            '{"window":"5h","name":"Five Hour Limit Remaining","remaining_fraction":0.88,"reset_time":"2026-12-02T14:27:52Z"}'
            "]}]}}}"
        )
        groups = parse_agy_usage_output(sample_json)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].buckets[0].window, "5h")
        self.assertAlmostEqual(groups[0].buckets[0].remaining_percent, 88.0)
        self.assertEqual(groups[0].buckets[1].window, "weekly")
        self.assertAlmostEqual(groups[0].buckets[1].remaining_percent, 96.0)

        tsv = "Gemini Models\tFive Hour Limit Remaining\t89%\t2026-12-02T14:27:52Z\n"
        groups_tsv = parse_agy_usage_output(tsv)
        self.assertEqual(len(groups_tsv), 1)
        self.assertAlmostEqual(groups_tsv[0].buckets[0].remaining_percent, 89.0)


def _step_coro(coro):
    """Drives a pure-mock coroutine to completion without requiring an OS event loop socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestMiddlewareAndLockedSettings(unittest.TestCase):
    def test_middleware_enforces_supergroup_and_bot_admin(self) -> None:
        from aiogram.enums import ChatMemberStatus, ChatType
        from aiogram.types import Message
        from middlewares import GroupAuthMiddleware

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            grp = GroupConfig(
                chat_id=-100999,
                name="Work",
                allow_computer_access=True,
                working_dir=ws.resolve(),
            )
            priv_grp = GroupConfig(
                chat_id=55501,
                name="Alice DM",
                allow_computer_access=False,
            )
            cfg = _make_test_config(Path(tmp), {-100999: grp, 55501: priv_grp})
            mw = GroupAuthMiddleware(cfg, require_bot_admin=True)
            handler = AsyncMock(return_value="handled")

            # 1. Unauthorized DM is rejected with setup instructions & recorded
            dm = MagicMock(spec=Message)
            dm.from_user = MagicMock(id=1, is_bot=False, full_name="Stranger", username="stranger")
            dm.chat = MagicMock(id=1, type=ChatType.PRIVATE, title=None, full_name="Stranger", username="stranger")
            dm.text = "hello"
            dm.caption = None
            dm.document = None
            dm.photo = None
            dm.answer = AsyncMock()
            res_dm = _step_coro(mw(handler, dm, {}))
            self.assertIsNone(res_dm)
            handler.assert_not_awaited()
            self.assertIn("supergroup", dm.answer.call_args.args[0])
            self.assertIn(1, mw.recent_unauth_groups)

            # 1b. Authorized private chat passes through WITHOUT bot-admin check
            auth_dm = MagicMock(spec=Message)
            auth_dm.from_user = MagicMock(id=55501, is_bot=False)
            auth_dm.chat = MagicMock(id=55501, type=ChatType.PRIVATE, title=None)
            auth_dm.text = "hello"
            auth_dm.answer = AsyncMock()
            dm_bot = MagicMock(id=777)
            dm_bot.get_chat_member = AsyncMock()
            auth_dm.bot = dm_bot
            dm_data: dict = {"bot": dm_bot}
            res_auth_dm = _step_coro(mw(handler, auth_dm, dm_data))
            self.assertEqual(res_auth_dm, "handled")
            self.assertEqual(dm_data["group_config"], priv_grp)
            dm_bot.get_chat_member.assert_not_awaited()
            handler.reset_mock()

            # 2. Authorized supergroup where bot is NOT admin -> blocked with admin warning
            msg_no_admin = MagicMock(spec=Message)
            msg_no_admin.from_user = MagicMock(id=1, is_bot=False)
            msg_no_admin.chat = MagicMock(id=-100999, type=ChatType.SUPERGROUP, title="Work", is_forum=True)
            msg_no_admin.text = "hello"
            msg_no_admin.answer = AsyncMock()
            fake_bot_member = MagicMock(id=777)
            fake_bot_member.get_chat_member = AsyncMock(
                return_value=MagicMock(status=ChatMemberStatus.MEMBER)
            )
            msg_no_admin.bot = fake_bot_member

            res_no_admin = _step_coro(mw(handler, msg_no_admin, {"bot": fake_bot_member}))
            self.assertIsNone(res_no_admin)
            handler.assert_not_awaited()
            self.assertIn("administrator rights", msg_no_admin.answer.call_args.args[0])

            # 3. Authorized supergroup where bot IS admin -> passes through
            fake_bot_admin = MagicMock(id=777)
            fake_bot_admin.get_chat_member = AsyncMock(
                return_value=MagicMock(status=ChatMemberStatus.ADMINISTRATOR)
            )
            msg_ok = MagicMock(spec=Message)
            msg_ok.from_user = MagicMock(id=1, is_bot=False)
            msg_ok.chat = MagicMock(id=-100999, type=ChatType.SUPERGROUP, title="Work", is_forum=True)
            msg_ok.text = "hello"
            msg_ok.answer = AsyncMock()
            msg_ok.bot = fake_bot_admin

            data: dict = {"bot": fake_bot_admin}
            res_ok = _step_coro(mw(handler, msg_ok, data))
            self.assertEqual(res_ok, "handled")
            self.assertEqual(data["group_config"], grp)

            # 4. Unauthorized supergroup running /status receives chat_id, user_id and config snippet
            unauth_msg = MagicMock(spec=Message)
            unauth_msg.from_user = MagicMock(id=4242, is_bot=False)
            unauth_msg.chat = MagicMock(id=-100888, type=ChatType.SUPERGROUP, title="NewGroup", is_forum=True)
            unauth_msg.text = "/status"
            unauth_msg.caption = None
            unauth_msg.document = None
            unauth_msg.photo = None
            unauth_msg.answer = AsyncMock()
            unauth_msg.bot = fake_bot_admin

            res_unauth = _step_coro(mw(handler, unauth_msg, {"bot": fake_bot_admin}))
            self.assertIsNone(res_unauth)
            unauth_reply = unauth_msg.answer.call_args.args[0]
            self.assertIn("-100888", unauth_reply)
            self.assertIn("4242", unauth_reply)
            self.assertIn("groups.json", unauth_reply)

    def test_handlers_lock_settings_and_isolate_chat_only_group(self) -> None:
        from aiogram.types import Message
        from handlers import _effective_group_settings, create_router
        from main import ADMIN_DM_COMMANDS, BOT_COMMANDS

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            agent_grp = GroupConfig(
                chat_id=-100100,
                name="Agent",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                model="gemini-4-argon",
                effort="high",
                approval_mode="auto_edit",
            )
            chat_grp = GroupConfig(
                chat_id=-100200,
                name="ChatOnly",
                allow_computer_access=False,
                model="gemini-4-neon",
                effort="low",
            )
            priv_grp = GroupConfig(
                chat_id=33300,
                name="SoloUser",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                model="gemini-4-neon",
                effort="medium",
            )
            cfg = _make_test_config(Path(tmp), {-100100: agent_grp, -100200: chat_grp, 33300: priv_grp})
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")
            runner.check_cli = AsyncMock(return_value=(True, "agy 1.0.0"))
            runner.get_account_usage = AsyncMock(return_value=(False, [], ""))
            router = create_router(cfg, storage, runner)

            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            # Backend-only settings, help, and text file commands/callbacks must not exist
            for removed_cmd in (
                "cmd_mode",
                "cmd_model",
                "cmd_models",
                "cmd_effort",
                "cmd_id",
                "cmd_help",
                "cmd_pwd",
                "cmd_cd",
                "cmd_get",
                "cmd_git",
                "cmd_projects",
            ):
                self.assertNotIn(removed_cmd, msg_handlers)
            self.assertIn("cmd_chats", msg_handlers)
            for removed_cb in ("cb_mode", "cb_model", "cb_effort"):
                self.assertNotIn(removed_cb, cb_handlers)
            cmd_names = {c.command for c in BOT_COMMANDS}
            admin_cmd_names = {c.command for c in ADMIN_DM_COMMANDS}
            for removed_name in (
                "mode",
                "model",
                "models",
                "effort",
                "id",
                "help",
                "pwd",
                "cd",
                "get",
                "git",
                "fs",
                "ls",
            ):
                self.assertNotIn(removed_name, cmd_names)
            self.assertNotIn("git", admin_cmd_names)
            self.assertNotIn("projects", admin_cmd_names)
            self.assertIn("chats", admin_cmd_names)

            # Effective settings always come strictly from backend config
            eff_model, eff_effort, eff_mode, _ = _effective_group_settings(cfg, agent_grp)
            self.assertEqual(eff_model, "gemini-4-argon")
            self.assertEqual(eff_effort, "high")
            self.assertEqual(eff_mode, "auto_edit")

            # /status includes Chat ID, User ID, topic, backend settings, group sessions (no tokens)
            async def _seq_gather(*coros):
                return [await c for c in coros]

            agent_msg = MagicMock(spec=Message)
            agent_msg.chat = MagicMock(id=-100100)
            agent_msg.from_user = MagicMock(id=987654)
            agent_msg.is_topic_message = True
            agent_msg.message_thread_id = 5
            agent_msg.bot = None
            agent_msg.answer = AsyncMock()
            agent_msg.edit_text = AsyncMock()
            with patch("handlers.asyncio.gather", side_effect=_seq_gather):
                sub_dir = ws / "subdir"
                sub_dir.mkdir()
                storage.update(make_session_key(-100100, 5), session_id="sid-agent-5", cwd_rel="subdir")
                _step_coro(msg_handlers["cmd_status"](agent_msg))
                status_text = agent_msg.answer.call_args.args[0]
                self.assertTrue(status_text.startswith("• Status: "))
                self.assertIn("<code>-100100</code>", status_text)
                self.assertIn("<code>987654</code>", status_text)
                self.assertIn("gemini-4-argon", status_text)
                self.assertIn("high", status_text)
                self.assertIn("auto_edit", status_text)
                self.assertIn("Group Topics & Pinned Sessions", status_text)
                self.assertIn("├ <code>sid-agent-5</code>\n   └ 📂 <code>/subdir</code>", status_text)
                self.assertNotIn("Topic status", status_text)
                self.assertNotIn("• Topic:", status_text)
                self.assertNotIn("• Session:", status_text)
                self.assertNotIn("Current folder", status_text)
                self.assertNotIn("Token usage", status_text)

                cb_refresh = MagicMock()
                cb_refresh.message = agent_msg
                cb_refresh.from_user = MagicMock(id=555111)
                cb_refresh.data = "status:refresh"
                cb_refresh.answer = AsyncMock()
                _step_coro(cb_handlers["cb_status_refresh"](cb_refresh))
                refreshed_text = agent_msg.edit_text.call_args.args[0]
                self.assertIn("<code>-100100</code>", refreshed_text)
                self.assertIn("<code>555111</code>", refreshed_text)

            # Chat-only group blocks /files and /sh; /git is unknown in all chat types
            chat_msg = MagicMock(spec=Message)
            chat_msg.chat = MagicMock(id=-100200)
            chat_msg.is_topic_message = True
            chat_msg.message_thread_id = 7
            chat_msg.bot = None
            chat_msg.text = "/git"
            chat_msg.answer = AsyncMock()

            _step_coro(msg_handlers["cmd_files"](chat_msg))
            self.assertIn("chat-only mode", chat_msg.answer.call_args.args[0])

            _step_coro(msg_handlers["handle_text_prompt"](chat_msg))
            self.assertIn("Unknown command", chat_msg.answer.call_args.args[0])

            agent_msg.text = "/git"
            _step_coro(msg_handlers["handle_text_prompt"](agent_msg))
            self.assertIn("Unknown command", agent_msg.answer.call_args.args[0])

            # Authorized private chat /status shows single pinned session (no forum topics section)
            from aiogram.enums import ChatType

            priv_msg = MagicMock(spec=Message)
            priv_msg.chat = MagicMock(id=33300, type=ChatType.PRIVATE)
            priv_msg.from_user = MagicMock(id=33300)
            priv_msg.is_topic_message = False
            priv_msg.message_thread_id = None
            priv_msg.bot = None
            priv_msg.answer = AsyncMock()
            storage.update(make_session_key(33300, None), session_id="sid-priv-1")
            with patch("handlers.asyncio.gather", side_effect=_seq_gather):
                _step_coro(msg_handlers["cmd_status"](priv_msg))
            priv_status = priv_msg.answer.call_args.args[0]
            self.assertIn("Pinned Chat Session", priv_status)
            self.assertIn("sid-priv-1", priv_status)
            self.assertNotIn("Group Topics & Pinned Sessions", priv_status)

    def test_file_browser_handlers_work_in_authorized_supergroup(self) -> None:
        from aiogram.types import Message
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            sample = root / "sample.txt"
            sample.write_text("test content", encoding="utf-8")

            grp = GroupConfig(
                chat_id=-10042,
                name="TestProj",
                allow_computer_access=True,
                working_dir=root.resolve(),
            )
            cfg = _make_test_config(Path(tmp), {-10042: grp})
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")
            router = create_router(cfg, storage, runner)

            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            fake_msg = MagicMock(spec=Message)
            fake_msg.chat = MagicMock(id=-10042)
            fake_msg.is_topic_message = True
            fake_msg.message_thread_id = 12
            fake_msg.answer = AsyncMock()
            fake_msg.edit_text = AsyncMock()
            fake_msg.answer_document = AsyncMock()

            _step_coro(msg_handlers["cmd_files"](fake_msg))
            kb = fake_msg.answer.call_args.kwargs["reply_markup"]
            file_btn = next(
                b for row in kb.inline_keyboard for b in row if b.text.startswith("📄 sample.txt")
            )

            cb_open = MagicMock(message=fake_msg, data=file_btn.callback_data, answer=AsyncMock())
            _step_coro(cb_handlers["cb_fs_file"](cb_open))
            kb_file = fake_msg.edit_text.call_args.kwargs["reply_markup"]
            send_btn = next(
                b for row in kb_file.inline_keyboard for b in row if b.callback_data.startswith("fs:send:")
            )
            del_btn = next(
                b for row in kb_file.inline_keyboard for b in row if b.callback_data.startswith("fs:del:")
            )

            cb_send = MagicMock(message=fake_msg, data=send_btn.callback_data, answer=AsyncMock())
            _step_coro(cb_handlers["cb_fs_send"](cb_send))
            fake_msg.answer_document.assert_awaited_once()

            cb_del = MagicMock(message=fake_msg, data=del_btn.callback_data, answer=AsyncMock())
            _step_coro(cb_handlers["cb_fs_delete_confirm"](cb_del))
            kb_confirm = fake_msg.edit_text.call_args.kwargs["reply_markup"]
            delok_btn = next(
                b for row in kb_confirm.inline_keyboard for b in row if b.callback_data.startswith("fs:delok:")
            )
            self.assertTrue(sample.exists())

            cb_delok = MagicMock(message=fake_msg, data=delok_btn.callback_data, answer=AsyncMock())
            _step_coro(cb_handlers["cb_fs_delete_execute"](cb_delok))
            self.assertFalse(sample.exists())
            self.assertIn("folder is empty", fake_msg.edit_text.call_args.args[0])

    def test_file_browser_create_and_delete_folders_and_files(self) -> None:
        from aiogram.types import Message
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "proj"
            root.mkdir()
            grp = GroupConfig(
                chat_id=-10043,
                name="FsCrudProj",
                allow_computer_access=True,
                working_dir=root.resolve(),
            )
            cfg = _make_test_config(Path(tmp), {-10043: grp})
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")
            router = create_router(cfg, storage, runner)

            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            def _make_msg(text: str = "") -> MagicMock:
                m = MagicMock(spec=Message)
                m.chat = MagicMock(id=-10043)
                m.from_user = MagicMock(id=5001)
                m.is_topic_message = True
                m.message_thread_id = 15
                m.text = text
                m.bot = None
                m.answer = AsyncMock()
                m.edit_text = AsyncMock()
                m.delete = AsyncMock()
                return m

            menu_msg = _make_msg()
            _step_coro(msg_handlers["cmd_files"](menu_msg))
            kb_root = menu_msg.answer.call_args.kwargs["reply_markup"]
            mkdir_btn = next(
                b for row in kb_root.inline_keyboard for b in row if b.callback_data.startswith("fs:mkdir:")
            )
            mkfile_btn = next(
                b for row in kb_root.inline_keyboard for b in row if b.callback_data.startswith("fs:mkfile:")
            )

            # 1. Create nested folder via button + plain text reply
            cb_mkdir = MagicMock(
                message=menu_msg,
                from_user=MagicMock(id=5001),
                data=mkdir_btn.callback_data,
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_fs_mkdir"](cb_mkdir))
            self.assertIn("Create New Folder", menu_msg.edit_text.call_args.args[0])

            reply_mkdir = _make_msg("docs/notes")
            _step_coro(msg_handlers["handle_text_prompt"](reply_mkdir))
            self.assertTrue((root / "docs" / "notes").is_dir())
            self.assertIn("Folder created", reply_mkdir.answer.call_args.args[0])
            reply_mkdir.delete.assert_awaited_once()
            mkdir_kb = reply_mkdir.answer.call_args.kwargs["reply_markup"]
            self.assertEqual(mkdir_kb.inline_keyboard[0][0].text, "OK")
            self.assertEqual(mkdir_kb.inline_keyboard[0][0].callback_data, "fs:dismiss")

            # Dismiss confirmation message via OK button
            confirm_msg = _make_msg()
            _step_coro(
                cb_handlers["cb_fs_dismiss"](
                    MagicMock(message=confirm_msg, data="fs:dismiss", answer=AsyncMock())
                )
            )
            confirm_msg.delete.assert_awaited_once()

            # 2. Click "New File" -> choice menu -> pick "Name & create a new file"
            cb_mkfile = MagicMock(
                message=menu_msg,
                from_user=MagicMock(id=5001),
                data=mkfile_btn.callback_data,
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_fs_mkfile"](cb_mkfile))
            self.assertIn("Choose how to add a file", menu_msg.edit_text.call_args.args[0])
            kb_choice = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            mkfile_new_btn = next(
                b for row in kb_choice.inline_keyboard for b in row if b.callback_data.startswith("fs:mkfile_new:")
            )
            mkfile_up_btn = next(
                b for row in kb_choice.inline_keyboard for b in row if b.callback_data.startswith("fs:mkfile_up:")
            )

            cb_mkfile_new = MagicMock(
                message=menu_msg,
                from_user=MagicMock(id=5001),
                data=mkfile_new_btn.callback_data,
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_fs_mkfile_new"](cb_mkfile_new))
            self.assertIn("Create New File", menu_msg.edit_text.call_args.args[0])

            bad_file_msg = _make_msg("../escape.txt")
            _step_coro(msg_handlers["handle_text_prompt"](bad_file_msg))
            self.assertIn("Invalid file name", bad_file_msg.answer.call_args.args[0])

            ok_file_msg = _make_msg("docs/readme.txt\nFirst line\nSecond line")
            _step_coro(msg_handlers["handle_text_prompt"](ok_file_msg))
            created_file = root / "docs" / "readme.txt"
            self.assertTrue(created_file.is_file())
            self.assertEqual(created_file.read_text(encoding="utf-8"), "First line\nSecond line")
            self.assertIn("File created", ok_file_msg.answer.call_args.args[0])
            ok_file_msg.delete.assert_awaited_once()
            mkfile_kb = ok_file_msg.answer.call_args.kwargs["reply_markup"]
            self.assertEqual(mkfile_kb.inline_keyboard[0][0].text, "OK")
            self.assertEqual(mkfile_kb.inline_keyboard[0][0].callback_data, "fs:dismiss")

            # 2b. Pick "Upload file from chat" -> upload document directly into project folder
            cb_mkfile_up = MagicMock(
                message=menu_msg,
                from_user=MagicMock(id=5001),
                data=mkfile_up_btn.callback_data,
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_fs_mkfile_upload"](cb_mkfile_up))
            self.assertIn("Upload File to Project", menu_msg.edit_text.call_args.args[0])

            # Sending plain text while upload is pending reminds the user instead of running AI
            stray_text_msg = _make_msg("hello")
            _step_coro(msg_handlers["handle_text_prompt"](stray_text_msg))
            self.assertIn("Waiting for a", stray_text_msg.answer.call_args.args[0])

            async def _fake_download(_media, destination: Path) -> None:
                destination.write_bytes(b"uploaded-binary-data")

            upload_msg = _make_msg()
            upload_msg.document = MagicMock(file_name="preset.txt", file_unique_id="u123")
            upload_msg.caption = "docs/uploaded_preset.txt"
            upload_msg.bot = MagicMock(download=AsyncMock(side_effect=_fake_download))
            _step_coro(msg_handlers["handle_document"](upload_msg))

            uploaded_path = root / "docs" / "uploaded_preset.txt"
            self.assertTrue(uploaded_path.is_file())
            self.assertEqual(uploaded_path.read_bytes(), b"uploaded-binary-data")
            self.assertIn("File uploaded", upload_msg.answer.call_args.args[0])
            upload_msg.delete.assert_awaited_once()
            up_kb = upload_msg.answer.call_args.kwargs["reply_markup"]
            self.assertEqual(up_kb.inline_keyboard[0][0].text, "OK")
            self.assertEqual(up_kb.inline_keyboard[0][0].callback_data, "fs:dismiss")

            # 3. Cancel pending create operation via inline button
            _step_coro(cb_handlers["cb_fs_mkdir"](cb_mkdir))
            cancel_kb = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            cancel_btn = next(
                b for row in cancel_kb.inline_keyboard for b in row if b.callback_data.startswith("fs:cancelop:")
            )
            cb_cancelop = MagicMock(
                message=menu_msg,
                from_user=MagicMock(id=5001),
                data=cancel_btn.callback_data,
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_fs_cancel_op"](cb_cancelop))
            self.assertIn("File Manager", menu_msg.edit_text.call_args.args[0])

            # 4. Open docs/ folder, set it as cwd, then delete it -> removed & cwd resets cleanly
            kb_after_cancel = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            docs_btn = next(
                b for row in kb_after_cancel.inline_keyboard for b in row if b.text.startswith("📁 docs/")
            )
            cb_open_docs = MagicMock(message=menu_msg, data=docs_btn.callback_data, answer=AsyncMock())
            _step_coro(cb_handlers["cb_fs_dir"](cb_open_docs))
            kb_docs = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            cwd_btn = next(
                b for row in kb_docs.inline_keyboard for b in row if b.callback_data.startswith("fs:cwd:")
            )
            deldir_btn = next(
                b for row in kb_docs.inline_keyboard for b in row if b.callback_data.startswith("fs:deldir:")
            )
            _step_coro(cb_handlers["cb_fs_set_cwd"](MagicMock(message=menu_msg, data=cwd_btn.callback_data, answer=AsyncMock())))
            self.assertEqual(storage.get(make_session_key(-10043, 15)).cwd_rel, "docs")

            _step_coro(
                cb_handlers["cb_fs_delete_dir_confirm"](
                    MagicMock(message=menu_msg, data=deldir_btn.callback_data, answer=AsyncMock())
                )
            )
            self.assertIn("Confirm Folder Deletion", menu_msg.edit_text.call_args.args[0])
            kb_confirm = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            deldirok_btn = next(
                b for row in kb_confirm.inline_keyboard for b in row if b.callback_data.startswith("fs:deldirok:")
            )
            _step_coro(
                cb_handlers["cb_fs_delete_dir_execute"](
                    MagicMock(message=menu_msg, data=deldirok_btn.callback_data, answer=AsyncMock())
                )
            )
            self.assertFalse((root / "docs").exists())
            self.assertEqual(storage.get(make_session_key(-10043, 15)).cwd_rel, ".")
            self.assertIn("folder is empty", menu_msg.edit_text.call_args.args[0])

    def test_pinned_sessions_remove_multi_session_commands_and_cleanup_deleted_topics(self) -> None:
        from aiogram.exceptions import TelegramBadRequest
        from aiogram.methods import EditForumTopic, SendChatAction
        from aiogram.types import Message
        from handlers import create_router, probe_topic_exists, sync_deleted_topics
        from main import BOT_COMMANDS

        with tempfile.TemporaryDirectory() as tmp:
            grp = GroupConfig(
                chat_id=-100777,
                name="PinnedGroup",
                allow_computer_access=False,
            )
            cfg = _make_test_config(Path(tmp), {-100777: grp})
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")
            runner.delete_session = AsyncMock(return_value=(True, "Deleted"))
            runner.check_cli = AsyncMock(return_value=(True, "agy 1.0.0"))
            runner.get_account_usage = AsyncMock(return_value=(False, [], ""))
            router = create_router(cfg, storage, runner)

            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            self.assertNotIn("cmd_new", msg_handlers)
            self.assertNotIn("cmd_delete", msg_handlers)
            self.assertNotIn("cmd_resume", msg_handlers)
            self.assertNotIn("cmd_sessions", msg_handlers)

            cmd_names = {c.command for c in BOT_COMMANDS}
            self.assertNotIn("new", cmd_names)
            self.assertNotIn("delete", cmd_names)
            self.assertNotIn("resume", cmd_names)
            self.assertNotIn("sessions", cmd_names)

            k_general = make_session_key(-100777, None)
            k_alive = make_session_key(-100777, 10)
            k_deleted = make_session_key(-100777, 20)
            storage.update(k_general, session_id="sid-general")
            storage.update(k_alive, session_id="sid-alive", topic_name="Alive Topic")
            storage.update(k_deleted, session_id="sid-deleted", topic_name="Deleted Topic")

            # 1. Silent probe via edit_forum_topic
            fake_bot = MagicMock()

            async def _edit_topic(chat_id: int, message_thread_id: int, **_kwargs):
                method = EditForumTopic(chat_id=chat_id, message_thread_id=message_thread_id)
                if message_thread_id == 20:
                    raise TelegramBadRequest(method=method, message="Bad Request: message thread not found")
                raise TelegramBadRequest(method=method, message="Bad Request: TOPIC_NOT_MODIFIED")

            fake_bot.edit_forum_topic = AsyncMock(side_effect=_edit_topic)
            fake_bot.send_chat_action = AsyncMock(return_value=True)

            self.assertTrue(_step_coro(probe_topic_exists(fake_bot, -100777, 10)))
            self.assertFalse(_step_coro(probe_topic_exists(fake_bot, -100777, 20)))
            fake_bot.send_chat_action.assert_not_awaited()

            # 2. Fallback probe when edit_forum_topic lacks rights
            bot_no_rights = MagicMock()
            bot_no_rights.edit_forum_topic = AsyncMock(
                side_effect=TelegramBadRequest(
                    method=EditForumTopic(chat_id=-100777, message_thread_id=20),
                    message="Bad Request: not enough rights to manage topics",
                )
            )
            bot_no_rights.send_chat_action = AsyncMock(
                side_effect=TelegramBadRequest(
                    method=SendChatAction(chat_id=-100777, message_thread_id=20, action="typing"),
                    message="Bad Request: message thread not found",
                )
            )
            self.assertIsNone(
                _step_coro(probe_topic_exists(bot_no_rights, -100777, 20, allow_chat_action_fallback=False))
            )
            self.assertFalse(
                _step_coro(probe_topic_exists(bot_no_rights, -100777, 20, allow_chat_action_fallback=True))
            )

            # 3. sync_deleted_topics cleans up deleted topic & disk session, preserves General & alive
            cleaned = _step_coro(sync_deleted_topics(fake_bot, storage, runner, chat_id=-100777))
            self.assertEqual(cleaned, [k_deleted])
            runner.delete_session.assert_awaited_once_with("sid-deleted")
            self.assertIsNone(storage.get_if_exists(k_deleted))
            self.assertIsNotNone(storage.get_if_exists(k_alive))
            self.assertIsNotNone(storage.get_if_exists(k_general))

            # 4. /status syncs deleted topics and lists only active pinned topics (without token stats)
            k_deleted_2 = make_session_key(-100777, 30)
            storage.update(k_deleted_2, session_id="sid-deleted-2", topic_name="Gone Topic")

            async def _edit_topic_2(chat_id: int, message_thread_id: int, **_kwargs):
                method = EditForumTopic(chat_id=chat_id, message_thread_id=message_thread_id)
                if message_thread_id == 30:
                    raise TelegramBadRequest(method=method, message="Bad Request: TOPIC_DELETED")
                raise TelegramBadRequest(method=method, message="Bad Request: TOPIC_NOT_MODIFIED")

            async def _seq_gather(*coros):
                return [await c for c in coros]

            fake_bot.edit_forum_topic = AsyncMock(side_effect=_edit_topic_2)
            status_msg = MagicMock(spec=Message)
            status_msg.chat = MagicMock(id=-100777)
            status_msg.from_user = MagicMock(id=777111)
            status_msg.is_topic_message = True
            status_msg.message_thread_id = 10
            status_msg.bot = fake_bot
            status_msg.answer = AsyncMock()

            with patch("handlers.asyncio.gather", side_effect=_seq_gather):
                _step_coro(msg_handlers["cmd_status"](status_msg))
            reply_text = status_msg.answer.call_args.args[0]
            self.assertIn("Group Topics & Pinned Sessions", reply_text)
            self.assertIn("Alive Topic", reply_text)
            self.assertIn("sid-alive", reply_text)
            self.assertNotIn("Gone Topic", reply_text)
            self.assertIn("Cleaned up deleted topics", reply_text)
            self.assertNotIn("Token usage", reply_text)
            self.assertNotIn("/sessions", reply_text)
            self.assertIsNone(storage.get_if_exists(k_deleted_2))


class TestFloodControlHandling(unittest.TestCase):
    def setUp(self) -> None:
        from handlers import _reset_flood_control_state

        _reset_flood_control_state()

    def tearDown(self) -> None:
        from handlers import _reset_flood_control_state

        _reset_flood_control_state()

    def test_edit_and_send_html_safe_retry_after_flood_control(self) -> None:
        from aiogram.exceptions import TelegramRetryAfter
        from aiogram.methods import EditMessageText, SendMessage
        from aiogram.types import Message
        from handlers import FLOOD_RETRY_BUFFER_SECONDS, _edit_html_safe, _send_html_safe

        msg = MagicMock(spec=Message)
        msg.chat = MagicMock(id=-1006067440242)

        edit_method = EditMessageText(chat_id=-1006067440242, message_id=1, text="x")
        msg.edit_text = AsyncMock(
            side_effect=[
                TelegramRetryAfter(
                    method=edit_method,
                    message="Too Many Requests: retry after 29",
                    retry_after=29,
                ),
                None,
            ]
        )

        sleep_mock = AsyncMock()
        with patch("handlers.asyncio.sleep", new=sleep_mock):
            _step_coro(_edit_html_safe(msg, "<b>Done</b>"))

        self.assertEqual(msg.edit_text.await_count, 2)
        sleep_mock.assert_awaited_once_with(29 + FLOOD_RETRY_BUFFER_SECONDS)

        # Also verify _send_html_safe retries cleanly
        from handlers import _reset_flood_control_state

        _reset_flood_control_state()
        send_method = SendMessage(chat_id=-1006067440242, text="y")
        sent_result = MagicMock(spec=Message)
        msg.answer = AsyncMock(
            side_effect=[
                TelegramRetryAfter(
                    method=send_method,
                    message="Too Many Requests: retry after 7",
                    retry_after=7,
                ),
                sent_result,
            ]
        )
        sleep_mock_2 = AsyncMock()
        with patch("handlers.asyncio.sleep", new=sleep_mock_2):
            actual = _step_coro(_send_html_safe(msg, "<b>Chunk 2</b>"))

        self.assertIs(actual, sent_result)
        self.assertEqual(msg.answer.await_count, 2)
        sleep_mock_2.assert_awaited_once_with(7 + FLOOD_RETRY_BUFFER_SECONDS)

    def test_live_progress_pauses_on_flood_and_final_response_still_delivers(self) -> None:
        from aiogram.exceptions import TelegramRetryAfter
        from aiogram.methods import EditMessageText
        from aiogram.types import Message
        from acp_runner import GeminiResult, StreamProgress
        from handlers import LIVE_EDIT_INTERVAL_SECONDS, create_router

        self.assertGreaterEqual(LIVE_EDIT_INTERVAL_SECONDS, 3.5)

        with tempfile.TemporaryDirectory() as tmp:
            grp = GroupConfig(
                chat_id=-100999111,
                name="FloodTest",
                allow_computer_access=False,
            )
            cfg = _make_test_config(Path(tmp), {-100999111: grp})
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")

            status_msg = MagicMock(spec=Message)
            status_msg.chat = MagicMock(id=-100999111)
            edit_method = EditMessageText(chat_id=-100999111, message_id=42, text="x")
            # 1st live edit hits flood control; final edit succeeds after waiting out cooldown
            status_msg.edit_text = AsyncMock(
                side_effect=[
                    TelegramRetryAfter(
                        method=edit_method,
                        message="Too Many Requests: retry after 12",
                        retry_after=12,
                    ),
                    None,
                ]
            )

            user_msg = MagicMock(spec=Message)
            user_msg.chat = MagicMock(id=-100999111)
            user_msg.from_user = MagicMock(id=12345)
            user_msg.is_topic_message = True
            user_msg.message_thread_id = 3
            user_msg.text = "Run a long analysis"
            user_msg.bot = None
            user_msg.answer = AsyncMock(return_value=status_msg)

            fake_now = [100.0]

            async def _fake_run(**kwargs):
                on_progress = kwargs["on_progress"]
                # First live edit triggers after LIVE_EDIT_INTERVAL_SECONDS -> hits TelegramRetryAfter(12)
                fake_now[0] += LIVE_EDIT_INTERVAL_SECONDS + 1.0
                await on_progress(StreamProgress(text="Step 1..."))
                # Second live edit 5s later must be skipped because flood cooldown (12.5s) is active
                fake_now[0] += LIVE_EDIT_INTERVAL_SECONDS + 1.0
                await on_progress(StreamProgress(text="Step 2..."))
                return GeminiResult(
                    text="Final response delivered!",
                    session_id="sid-flood-ok",
                    model="gemini-4-neon",
                    exit_code=0,
                    duration_seconds=95.2,
                )

            runner.run = AsyncMock(side_effect=_fake_run)
            router = create_router(cfg, storage, runner)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}

            sleep_mock = AsyncMock()
            with (
                patch("handlers.time.monotonic", side_effect=lambda: fake_now[0]),
                patch("handlers.asyncio.sleep", new=sleep_mock),
            ):
                _step_coro(msg_handlers["handle_text_prompt"](user_msg))

            # Only 2 edits total: 1st failed live edit (no 2nd live edit during cooldown!) + final delivery
            self.assertEqual(status_msg.edit_text.await_count, 2)
            final_text = status_msg.edit_text.call_args.args[0]
            self.assertIn("Final response delivered!", final_text)
            # Final edit waited out the remaining flood cooldown instead of slamming Telegram again
            sleep_mock.assert_awaited_once()
            self.assertGreater(sleep_mock.call_args.args[0], 0.0)

    def test_sync_deleted_topics_skips_chat_after_flood_control(self) -> None:
        from aiogram.exceptions import TelegramRetryAfter
        from aiogram.methods import EditForumTopic
        from handlers import sync_deleted_topics

        with tempfile.TemporaryDirectory() as tmp:
            storage = StateStorage(Path(tmp) / "state.json", backend="agy")
            runner = AcpRunner(cli_path="agy")
            storage.update(make_session_key(-100888, 1), session_id="s1", topic_name="T1")
            storage.update(make_session_key(-100888, 2), session_id="s2", topic_name="T2")
            storage.update(make_session_key(-100888, 3), session_id="s3", topic_name="T3")

            fake_bot = MagicMock()
            fake_bot.edit_forum_topic = AsyncMock(
                side_effect=TelegramRetryAfter(
                    method=EditForumTopic(chat_id=-100888, message_thread_id=1),
                    message="Too Many Requests: retry after 15",
                    retry_after=15,
                )
            )
            cleaned = _step_coro(sync_deleted_topics(fake_bot, storage, runner, chat_id=-100888))
            self.assertEqual(cleaned, [])
            # Stopped after the very first flood error instead of probing topics 2 and 3
            self.assertEqual(fake_bot.edit_forum_topic.await_count, 1)


class TestAcpAndAdminFeatures(unittest.TestCase):
    def test_config_admin_ids_save_legacy_ignore_and_runtime_settings(self) -> None:
        from config import RuntimeSettingsStore, save_groups_config

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "proj_a"
            ws.mkdir()
            groups_path = tmp_path / "groups.json"
            env_path = tmp_path / ".env"

            # Legacy "engine" field in existing groups.json must be silently ignored
            groups_path.write_text(
                json.dumps(
                    {
                        "groups": [
                            {
                                "chat_id": -100321,
                                "name": "Proj A",
                                "allow_computer_access": True,
                                "working_dir": str(ws.resolve()),
                                "engine": "acp",
                                "model": "gemini-4-argon",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(
                os.environ,
                {
                    "TELEGRAM_BOT_TOKEN": "123:XYZ",
                    "GROUPS_CONFIG_PATH": str(groups_path),
                    "ADMIN_USER_IDS": "111222, 333444",
                    "AGY_ENGINE": "acp",
                    "CLI_BACKEND": "agy",
                },
                clear=True,
            ):
                cfg = Config.from_env(env_path=env_path)

            self.assertEqual(cfg.default_approval_mode, "default")
            self.assertTrue(cfg.is_admin(111222))
            self.assertTrue(cfg.is_admin(333444))
            self.assertFalse(cfg.is_admin(999999))
            loaded = cfg.get_group(-100321)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.name, "Proj A")
            self.assertEqual(loaded.model, "gemini-4-argon")

            # Re-saving groups.json omits legacy "engine" key cleanly
            save_groups_config(groups_path, {-100321: loaded})
            saved_raw = json.loads(groups_path.read_text(encoding="utf-8"))
            self.assertNotIn("engine", saved_raw["groups"][0])

            # Upsert & delete through Config registry
            chat_grp = GroupConfig(chat_id=-100654, name="Chat B", allow_computer_access=False)
            cfg.upsert_group(chat_grp)
            self.assertIsNotNone(cfg.get_group(-100654))
            self.assertTrue(cfg.delete_group(-100654))
            self.assertIsNone(cfg.get_group(-100654))

            # RuntimeSettingsStore silently ignores legacy engine keys and persists admin fields
            rt_path = tmp_path / "runtime_settings.json"
            rt_path.write_text(
                json.dumps(
                    {
                        "default_engine": "cli",
                        "admin_engine": "acp",
                        "admin_model": "gemini-4-argon",
                    }
                ),
                encoding="utf-8",
            )
            rt1 = RuntimeSettingsStore(rt_path)
            self.assertEqual(rt1.settings.admin_model, "gemini-4-argon")
            rt1.update(
                admin_model="gemini-4-neon",
                admin_effort="high",
                admin_cwd=str(ws),
                admin_approval_mode="auto_edit",
            )
            rt2 = RuntimeSettingsStore(rt_path)
            self.assertEqual(rt2.settings.admin_model, "gemini-4-neon")
            self.assertEqual(rt2.settings.admin_effort, "high")
            self.assertEqual(rt2.settings.admin_cwd, str(ws))
            self.assertEqual(rt2.settings.admin_approval_mode, "auto_edit")

    def test_acp_turn_accumulator_permission_plan_and_file_link_helpers(self) -> None:
        from acp_runner import (
            AcpTurnAccumulator,
            PermissionDecision,
            format_permission_response_result,
            parse_permission_request,
        )
        import admin_ui
        from admin_ui import (
            render_acp_permission_prompt,
            render_plan_approval_keyboard,
        )

        self.assertFalse(hasattr(admin_ui, "render_acp_paused_prompt"))

        acc = AcpTurnAccumulator(session_id="acp-sess-1", model="gemini-4-argon")
        self.assertTrue(
            acc.feed_update(
                {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc1",
                        "title": "Run pytest",
                        "kind": "execute",
                        "status": "in_progress",
                        "rawInput": {"command": "pytest -q"},
                    }
                }
            )
        )
        self.assertTrue(
            acc.feed_update(
                {
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc1",
                        "status": "completed",
                    }
                }
            )
        )
        self.assertTrue(
            acc.feed_update(
                {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "All tests passed!"},
                    }
                }
            )
        )
        self.assertEqual(len(acc.progress.tools), 1)
        self.assertEqual(acc.progress.tools[0].status, "success")
        self.assertEqual(acc.progress.tools[0].summary, "pytest -q")
        self.assertEqual(acc.final_text(), "All tests passed!")

        req = parse_permission_request(
            "-1001:0",
            {
                "sessionId": "acp-sess-1",
                "toolCall": {
                    "toolCallId": "tc2",
                    "title": "Edit handlers.py",
                    "kind": "edit",
                    "rawInput": {"Path": "handlers.py"},
                },
                "options": [
                    {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                    {"optionId": "allow_always", "name": "Always allow", "kind": "allow_always"},
                    {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
                ],
            },
        )
        text, kb = render_acp_permission_prompt("tok123", req)
        self.assertIn("Edit handlers.py", text)
        self.assertIn("handlers.py", text)
        buttons = [b for row in kb.inline_keyboard for b in row]
        # 3 ACP options + cancel = 4 buttons (no auto-approve, no pause)
        self.assertEqual(len(buttons), 4)
        cb_data = [b.callback_data for b in buttons]
        self.assertNotIn("acp:perm:tok123:auto", cb_data)
        self.assertNotIn("acp:perm:tok123:pause", cb_data)
        self.assertIn("acp:perm:tok123:cancel", cb_data)
        for btn in buttons:
            self.assertLessEqual(len((btn.callback_data or "").encode("utf-8")), 64)

        plan_kb = render_plan_approval_keyboard("ptok99")
        plan_cbs = [b.callback_data for row in plan_kb.inline_keyboard for b in row]
        self.assertEqual(plan_cbs, ["plan:approve:ptok99", "plan:reject:ptok99"])

        # Local file:// links render cleanly as <code>label</code> instead of broken hrefs
        rendered_link = markdown_to_telegram_html("See [implementation_plan.md](file:///C:/tmp/plan.md)")
        self.assertIn("<code>implementation_plan.md</code>", rendered_link)
        self.assertNotIn("file:///", rendered_link)

        self.assertEqual(
            format_permission_response_result(PermissionDecision(option_id="allow_once")),
            {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
        )
        self.assertEqual(
            format_permission_response_result(PermissionDecision(cancelled=True)),
            {"outcome": {"outcome": "cancelled"}},
        )

    def test_middleware_allows_admin_dm_and_records_unauth_supergroups(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from middlewares import GroupAuthMiddleware

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                bot_token="123:ABC",
                groups={},
                groups_config_path=Path(tmp) / "groups.json",
                agy_cli_path="agy",
                default_model=None,
                default_effort=None,
                default_approval_mode="yolo",
                command_timeout=600,
                enable_shell_command=False,
                state_file=Path(tmp) / "state.json",
                chat_sandbox_dir=Path(tmp) / "chat_sandbox",
                admin_user_ids=frozenset({777000}),
                runtime_settings_file=Path(tmp) / "runtime_settings.json",
            )
            recent_unauth: dict[int, str] = {}
            mw = GroupAuthMiddleware(cfg, recent_unauth_groups=recent_unauth)
            handler = AsyncMock(return_value="ok")

            # Admin DM passes through
            admin_dm = MagicMock(spec=Message)
            admin_dm.from_user = MagicMock(id=777000, is_bot=False)
            admin_dm.chat = MagicMock(id=777000, type=ChatType.PRIVATE, title=None)
            admin_dm.text = "/admin"
            data: dict = {}
            self.assertEqual(_step_coro(mw(handler, admin_dm, data)), "ok")
            self.assertTrue(data.get("is_admin_dm"))

            # Non-admin DM is blocked and recorded for Admin quick-add
            other_dm = MagicMock(spec=Message)
            other_dm.from_user = MagicMock(id=888999, is_bot=False, full_name="Bob", username="bob")
            other_dm.chat = MagicMock(id=888999, type=ChatType.PRIVATE, title=None, full_name="Bob", username="bob")
            other_dm.text = "/status"
            other_dm.caption = None
            other_dm.document = None
            other_dm.photo = None
            other_dm.answer = AsyncMock()
            self.assertIsNone(_step_coro(mw(handler, other_dm, {})))
            dm_reply = other_dm.answer.call_args.args[0]
            self.assertIn("888999", dm_reply)
            self.assertIn("private chat", dm_reply)
            self.assertIn("&quot;approval_mode&quot;: &quot;default&quot;", dm_reply)
            self.assertIn("Bob", recent_unauth.get(888999, ""))

            # Unauthorized supergroup is recorded for Admin quick-add
            unauth_sg = MagicMock(spec=Message)
            unauth_sg.from_user = MagicMock(id=777000, is_bot=False)
            unauth_sg.chat = MagicMock(id=-100555666, type=ChatType.SUPERGROUP, title="New Workspace", is_forum=True)
            unauth_sg.text = "/status"
            unauth_sg.caption = None
            unauth_sg.document = None
            unauth_sg.photo = None
            unauth_sg.bot = None
            unauth_sg.answer = AsyncMock()
            self.assertIsNone(_step_coro(mw(handler, unauth_sg, {})))
            self.assertEqual(recent_unauth.get(-100555666), "New Workspace")

    def test_admin_dm_unified_chats_acp_controls_and_disk_session_reset(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner, AcpWorkerInfo, GeminiResult
        import admin_ui
        from config import RuntimeSettingsStore
        from handlers import create_router

        self.assertFalse(hasattr(admin_ui, "render_resources_panel"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Config(
                bot_token="123:ABC",
                groups={},
                groups_config_path=tmp_path / "groups.json",
                agy_cli_path="agy",
                default_model="gemini-4-neon",
                default_effort="high",
                default_approval_mode="default",
                command_timeout=600,
                enable_shell_command=False,
                state_file=tmp_path / "state.json",
                chat_sandbox_dir=tmp_path / "chat_sandbox",
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=tmp_path / "runtime_settings.json",
            )
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            rt_store.update(admin_cwd=str(tmp_path))

            runner = AcpRunner(cli_path="agy")
            runner.run = AsyncMock(
                return_value=GeminiResult(
                    text="ACP OK",
                    session_id="acp-sid-1",
                    model="gemini-4-neon",
                    exit_code=0,
                    duration_seconds=0.8,
                )
            )
            runner.delete_session = AsyncMock(return_value=(True, "deleted"))
            runner.stop_worker = AsyncMock(return_value=True)
            runner.restart_worker = AsyncMock(
                return_value=AcpWorkerInfo(
                    worker_key="admin:4200",
                    pid=4321,
                    sandbox=False,
                    cwd=str(tmp_path),
                    active_turns=0,
                    loaded_sessions=0,
                    idle_seconds=0.0,
                )
            )

            recent_unauth = {-100777888: "Audio Studio", 900123: "Alice"}
            router = create_router(
                cfg,
                storage,
                runner,
                runtime_settings=rt_store,
                recent_unauth_groups=recent_unauth,
            )
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            def _make_dm(text: str = "") -> MagicMock:
                m = MagicMock(spec=Message)
                m.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
                m.from_user = MagicMock(id=4200)
                m.is_topic_message = False
                m.message_thread_id = None
                m.text = text
                m.bot = None
                m.answer = AsyncMock(return_value=m)
                m.edit_text = AsyncMock()
                return m

            # 1. Admin Home has NO duplicate DM settings and NO adm:res button
            menu_msg = _make_dm("/admin")
            _step_coro(msg_handlers["cmd_admin"](menu_msg))
            home_text = menu_msg.answer.call_args.args[0]
            home_kb = menu_msg.answer.call_args.kwargs["reply_markup"]
            home_cbs = [b.callback_data for row in home_kb.inline_keyboard for b in row]
            self.assertIn("Admin Panel", home_text)
            self.assertIn("adm:chats", home_cbs)
            self.assertNotIn("adm:res", home_cbs)
            self.assertNotIn("adm:dm_cwd", home_cbs)
            self.assertNotIn("adm:dm_new", home_cbs)

            # Prompt in Admin DM routes with unrestricted=True and default approval_mode="default"
            prompt_msg = _make_dm("Check disk")
            _step_coro(msg_handlers["handle_text_prompt"](prompt_msg))
            runner.run.assert_awaited_once()
            self.assertTrue(runner.run.call_args.kwargs["unrestricted"])
            self.assertEqual(runner.run.call_args.kwargs["approval_mode"], "default")

            # 2. Admin opens /chats -> sees Admin DM ("admin panel"), manages its ACP & resets session on disk
            chats_msg = _make_dm("/chats")
            _step_coro(msg_handlers["cmd_chats"](chats_msg))
            chats_text = chats_msg.answer.call_args.args[0]
            self.assertIn("admin panel", chats_text)

            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:dm", answer=AsyncMock())
                )
            )
            dm_detail_text = menu_msg.edit_text.call_args.args[0]
            self.assertIn("admin panel", dm_detail_text)
            self.assertIn("acp-sid-1", dm_detail_text)

            # Stop & restart Admin DM ACP worker directly from its detail screen
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:acp_stop:admin", answer=AsyncMock())
                )
            )
            runner.stop_worker.assert_awaited_with("admin:4200")
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:acp_restart:admin", answer=AsyncMock())
                )
            )
            runner.restart_worker.assert_awaited_once()

            # Reset Admin DM session -> asks confirmation first, then deletes session from disk and clears state
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:dm_new", answer=AsyncMock())
                )
            )
            runner.delete_session.assert_not_awaited()
            dm_confirm_kb = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            dm_confirm_cbs = [b.callback_data for row in dm_confirm_kb.inline_keyboard for b in row]
            self.assertEqual(dm_confirm_cbs, ["adm:dm_new_ok", "adm:dm"])

            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:dm_new_ok", answer=AsyncMock())
                )
            )
            runner.delete_session.assert_awaited_with("acp-sid-1")
            self.assertIsNone(storage.get_if_exists("4200:0").session_id)

            # 3. Admin adds a new supergroup via 3-step wizard + auto-creates folder
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:add", answer=AsyncMock())
                )
            )
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(
                        message=menu_msg,
                        from_user=MagicMock(id=4200),
                        data="adm:add_pick:-100777888",
                        answer=AsyncMock(),
                    )
                )
            )
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(
                        message=menu_msg,
                        from_user=MagicMock(id=4200),
                        data="adm:add_keep_name",
                        answer=AsyncMock(),
                    )
                )
            )
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(
                        message=menu_msg,
                        from_user=MagicMock(id=4200),
                        data="adm:add_mode:agent",
                        answer=AsyncMock(),
                    )
                )
            )
            new_proj_dir = tmp_path / "new_audio_proj"
            dir_msg = _make_dm(str(new_proj_dir))
            _step_coro(msg_handlers["handle_text_prompt"](dir_msg))
            self.assertFalse(new_proj_dir.exists())  # asks confirmation first

            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(
                        message=menu_msg,
                        from_user=MagicMock(id=4200),
                        data="adm:add_mkdir",
                        answer=AsyncMock(),
                    )
                )
            )
            self.assertTrue(new_proj_dir.is_dir())
            created = cfg.get_group(-100777888)
            self.assertIsNotNone(created)
            self.assertEqual(created.name, "Audio Studio")
            self.assertEqual(created.working_dir, new_proj_dir.resolve())
            self.assertTrue(cfg.groups_config_path.is_file())

            # 4. Admin adds a private chat (positive ID) via wizard + rejects adding Admin's own ID
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:add", answer=AsyncMock())
                )
            )
            admin_id_msg = _make_dm("4200")
            _step_coro(msg_handlers["handle_text_prompt"](admin_id_msg))
            self.assertIn("Admin DM", admin_id_msg.answer.call_args.args[0])

            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(
                        message=menu_msg,
                        from_user=MagicMock(id=4200),
                        data="adm:add_pick:900123",
                        answer=AsyncMock(),
                    )
                )
            )
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:add_keep_name", answer=AsyncMock())
                )
            )
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:add_mode:chat", answer=AsyncMock())
                )
            )
            priv_created = cfg.get_group(900123)
            self.assertIsNotNone(priv_created)
            self.assertTrue(priv_created.is_private)
            self.assertEqual(priv_created.name, "Alice")

            # 5. Unified /chats list displays all 3 chat types
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:chats", answer=AsyncMock())
                )
            )
            all_chats_text = menu_msg.edit_text.call_args.args[0]
            self.assertIn("admin panel", all_chats_text)
            self.assertIn("supergroup", all_chats_text)
            self.assertIn("private chat", all_chats_text)

            # 6. Admin opens private chat detail WITH active session, then resets it (deletes from disk) and stops ACP
            storage.update("900123:0", session_id="priv-sid-99")
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:p:900123", answer=AsyncMock())
                )
            )
            priv_detail_text = menu_msg.edit_text.call_args.args[0]
            self.assertIn("priv-sid-99", priv_detail_text)
            self.assertIn("private chat", priv_detail_text)

            runner.delete_session.reset_mock()
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:reset:900123", answer=AsyncMock())
                )
            )
            runner.delete_session.assert_not_awaited()
            priv_confirm_kb = menu_msg.edit_text.call_args.kwargs["reply_markup"]
            priv_confirm_cbs = [b.callback_data for row in priv_confirm_kb.inline_keyboard for b in row]
            self.assertEqual(priv_confirm_cbs, ["adm:resetok:900123", "adm:p:900123"])

            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:resetok:900123", answer=AsyncMock())
                )
            )
            runner.delete_session.assert_awaited_with("priv-sid-99")
            self.assertIsNone(storage.get_if_exists("900123:0").session_id)

            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=menu_msg, from_user=MagicMock(id=4200), data="adm:acp_stop:900123", answer=AsyncMock())
                )
            )
            runner.stop_worker.assert_awaited_with("chat:900123")

    def test_acp_permission_decision_deletes_message_cancel_and_busy_guard(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner, GeminiResult, PermissionOption, PermissionRequest
        from config import RuntimeSettingsStore
        from handlers import create_router

        class _FakeFuture:
            def __init__(self) -> None:
                self._done = False
                self._result = None

            def done(self) -> bool:
                return self._done

            def set_result(self, val) -> None:
                self._done = True
                self._result = val

            def __await__(self):
                if not self._done:
                    yield
                return self._result

        class _FakeLoop:
            def __init__(self) -> None:
                self.last_future: _FakeFuture | None = None

            def create_future(self) -> _FakeFuture:
                fut = _FakeFuture()
                self.last_future = fut
                return fut

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Config(
                bot_token="123:ABC",
                groups={},
                groups_config_path=tmp_path / "groups.json",
                agy_cli_path="agy",
                default_model="gemini-4-neon",
                default_effort=None,
                default_approval_mode="default",
                command_timeout=600,
                enable_shell_command=False,
                state_file=tmp_path / "state.json",
                chat_sandbox_dir=tmp_path / "chat_sandbox",
                admin_user_ids=frozenset({5500}),
                runtime_settings_file=tmp_path / "runtime_settings.json",
            )
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            rt_store.update(admin_cwd=str(tmp_path))

            runner = AcpRunner(cli_path="agy")
            runner.cancel = AsyncMock(return_value=True)
            decisions = []
            run_prompts: list[str] = []

            router = create_router(
                cfg,
                storage,
                runner,
                runtime_settings=rt_store,
            )
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            sent_messages: list[tuple[str, object]] = []
            perm_msgs: list[MagicMock] = []
            status_msg = MagicMock(spec=Message)
            status_msg.chat = MagicMock(id=5500, type=ChatType.PRIVATE)
            status_msg.edit_text = AsyncMock()
            status_msg.delete = AsyncMock()

            def _make_dm(text: str) -> MagicMock:
                m = MagicMock(spec=Message)
                m.chat = MagicMock(id=5500, type=ChatType.PRIVATE)
                m.from_user = MagicMock(id=5500)
                m.is_topic_message = False
                m.message_thread_id = None
                m.text = text
                m.bot = None
                m.answer = AsyncMock(side_effect=_fake_answer)
                m.edit_text = AsyncMock()
                return m

            async def _fake_answer(text, **kwargs):
                sent_messages.append((text, kwargs.get("reply_markup")))
                if "Permission Request" in text:
                    pm = MagicMock(spec=Message)
                    pm.chat = MagicMock(id=5500, type=ChatType.PRIVATE)
                    pm.edit_text = AsyncMock()
                    pm.delete = AsyncMock()
                    perm_msgs.append(pm)
                    return pm
                return status_msg

            # /git in Admin DM must be rejected as an unknown command
            git_dm = _make_dm("/git")
            _step_coro(msg_handlers["handle_text_prompt"](git_dm))
            self.assertIn("Unknown command", sent_messages[-1][0])

            fake_loop = _FakeLoop()

            async def _fake_acp_run(**kwargs):
                run_prompts.append(kwargs["prompt"])
                on_perm = kwargs["on_permission_request"]
                req = PermissionRequest(
                    session_key="5500:0",
                    session_id="s-1",
                    tool_call_id="t-1",
                    title="Run echo hi",
                    kind="execute",
                    summary="echo hi",
                    options=[
                        PermissionOption("allow_once", "Allow once", "allow_once"),
                        PermissionOption("reject_once", "Reject", "reject_once"),
                    ],
                )

                # 1. Confirm option ("Allow once") -> deletes permission message (does not edit it)
                coro1 = on_perm(req)
                coro1.send(None)
                _, kb1 = sent_messages[-1]
                pm1 = perm_msgs[-1]
                cb_data1 = [b.callback_data for row in kb1.inline_keyboard for b in row]
                self.assertEqual(len(cb_data1), 3)
                self.assertFalse(any(d.endswith(":auto") or d.endswith(":pause") for d in cb_data1))

                # Accidental text while running triggers busy guard (no pause/supplement)
                accidental_msg = _make_dm("accidental message")
                await msg_handlers["handle_text_prompt"](accidental_msg)
                self.assertIn("already running", sent_messages[-1][0])
                self.assertNotIn("Pause", sent_messages[-1][0])

                await cb_handlers["cb_acp_permission"](
                    MagicMock(
                        message=pm1,
                        from_user=MagicMock(id=5500),
                        data=cb_data1[0],
                        answer=AsyncMock(),
                    )
                )
                try:
                    coro1.send(None)
                except StopIteration as stop:
                    decisions.append(stop.value)
                self.assertEqual(decisions[-1].option_id, "allow_once")
                self.assertFalse(decisions[-1].cancelled)
                pm1.delete.assert_awaited_once()
                pm1.edit_text.assert_not_called()

                # 2. Reject option ("Reject") -> deletes permission message (does not edit it)
                coro2 = on_perm(req)
                coro2.send(None)
                _, kb2 = sent_messages[-1]
                pm2 = perm_msgs[-1]
                cb_data2 = [b.callback_data for row in kb2.inline_keyboard for b in row]
                await cb_handlers["cb_acp_permission"](
                    MagicMock(
                        message=pm2,
                        from_user=MagicMock(id=5500),
                        data=cb_data2[1],
                        answer=AsyncMock(),
                    )
                )
                try:
                    coro2.send(None)
                except StopIteration as stop:
                    decisions.append(stop.value)
                self.assertEqual(decisions[-1].option_id, "reject_once")
                self.assertFalse(decisions[-1].cancelled)
                pm2.delete.assert_awaited_once()
                pm2.edit_text.assert_not_called()

                # 3. Cancel button -> cancels session and deletes permission message
                coro3 = on_perm(req)
                coro3.send(None)
                _, kb3 = sent_messages[-1]
                pm3 = perm_msgs[-1]
                cancel_cb = next(
                    b.callback_data
                    for row in kb3.inline_keyboard
                    for b in row
                    if b.callback_data.endswith(":cancel")
                )
                await cb_handlers["cb_acp_permission"](
                    MagicMock(
                        message=pm3,
                        from_user=MagicMock(id=5500),
                        data=cancel_cb,
                        answer=AsyncMock(),
                    )
                )
                try:
                    coro3.send(None)
                except StopIteration as stop:
                    decisions.append(stop.value)
                self.assertTrue(decisions[-1].cancelled)
                pm3.delete.assert_awaited_once()
                pm3.edit_text.assert_not_called()

                # 4. External cancel (/cancel) while permission pending -> deletes permission message
                coro4 = on_perm(req)
                coro4.send(None)
                pm4 = perm_msgs[-1]
                cancel_msg = _make_dm("/cancel")
                await msg_handlers["cmd_cancel"](cancel_msg)
                try:
                    coro4.send(None)
                except StopIteration as stop:
                    decisions.append(stop.value)
                self.assertTrue(decisions[-1].cancelled)
                pm4.delete.assert_awaited_once()
                pm4.edit_text.assert_not_called()

                return GeminiResult(
                    text="",
                    session_id="s-1",
                    model="gemini-4-neon",
                    exit_code=130,
                    cancelled=True,
                    duration_seconds=0.5,
                )

            runner.run = AsyncMock(side_effect=_fake_acp_run)
            user_msg = _make_dm("Run command")
            with patch("handlers.asyncio.get_running_loop", return_value=fake_loop):
                _step_coro(msg_handlers["handle_text_prompt"](user_msg))

            self.assertEqual(run_prompts, ["Run command"])
            self.assertEqual(len(decisions), 4)
            self.assertEqual(decisions[0].option_id, "allow_once")
            self.assertEqual(decisions[1].option_id, "reject_once")
            self.assertTrue(decisions[2].cancelled)
            self.assertTrue(decisions[3].cancelled)

    def test_approval_mode_policy_enforcement_and_session_meta_sync(self) -> None:
        from acp_runner import (
            BRAIN_ARTIFACTS_DIR,
            PermissionOption,
            PermissionRequest,
            _AcpWorker,
            _map_approval_to_acp_mode,
            evaluate_permission_policy,
            pick_auto_allow_option,
        )

        opts = [
            PermissionOption("allow_once", "Allow once", "allow_once"),
            PermissionOption("reject_once", "Reject", "reject_once"),
        ]
        edit_req = PermissionRequest("1:0", "s1", "tc1", "Edit app.py", "edit", "app.py", opts)
        exec_req = PermissionRequest("1:0", "s1", "tc2", "Run rm -rf", "execute", "rm -rf /", opts)
        read_req = PermissionRequest("1:0", "s1", "tc3", "Read app.py", "read", "app.py", opts)
        plan_md_req = PermissionRequest(
            "1:0",
            "s1",
            "tc4",
            "Write plan",
            "edit",
            str(BRAIN_ARTIFACTS_DIR / "s1" / "plan.md"),
            opts,
        )

        # yolo -> auto-approves everything
        self.assertEqual(evaluate_permission_policy("yolo", exec_req).option_id, "allow_once")
        self.assertEqual(evaluate_permission_policy("yolo", edit_req).option_id, "allow_once")

        # auto_edit -> auto-approves edits & reads, prompts on execute
        self.assertEqual(evaluate_permission_policy("auto_edit", edit_req).option_id, "allow_once")
        self.assertEqual(evaluate_permission_policy("auto_edit", read_req).option_id, "allow_once")
        self.assertIsNone(evaluate_permission_policy("auto_edit", exec_req))

        # plan -> auto-approves reads & brain/*.md plans, rejects workspace edits & commands
        self.assertEqual(evaluate_permission_policy("plan", read_req).option_id, "allow_once")
        self.assertEqual(evaluate_permission_policy("plan", plan_md_req).option_id, "allow_once")
        self.assertEqual(evaluate_permission_policy("plan", edit_req).option_id, "reject_once")
        self.assertEqual(evaluate_permission_policy("plan", exec_req).option_id, "reject_once")

        # default -> always prompts interactively
        self.assertIsNone(evaluate_permission_policy("default", edit_req))
        self.assertIsNone(evaluate_permission_policy("default", exec_req))
        self.assertIsNone(evaluate_permission_policy("default", read_req))

        # pick_auto_allow_option must never pick a reject option
        only_reject = [PermissionOption("reject_once", "Reject", "reject_once")]
        self.assertIsNone(pick_auto_allow_option(only_reject))

        # _map_approval_to_acp_mode maps yolo too
        self.assertEqual(
            _map_approval_to_acp_mode("yolo", [{"id": "ask"}, {"id": "yolo"}, {"id": "plan"}]),
            "yolo",
        )

        # _apply_session_preferences updates cached meta so switching default -> plan -> default works
        worker = _AcpWorker(
            worker_key="chat:1",
            argv=["agy", "acp", "--stdio"],
            cwd=Path.cwd(),
            env={},
            sandbox=True,
        )
        calls: list[tuple[str, dict]] = []

        async def _fake_req(method: str, params: dict, *, timeout: float = 15.0):
            calls.append((method, params))
            return {}

        worker.request = AsyncMock(side_effect=_fake_req)
        meta = {
            "modes": {
                "currentModeId": "ask",
                "availableModes": [{"id": "ask"}, {"id": "plan"}, {"id": "yolo"}],
            }
        }
        _step_coro(worker._apply_session_preferences("s1", meta, model=None, effort=None, approval_mode="plan"))
        _step_coro(worker._apply_session_preferences("s1", meta, model=None, effort=None, approval_mode="default"))
        _step_coro(worker._apply_session_preferences("s1", meta, model=None, effort=None, approval_mode="yolo"))
        self.assertEqual(
            [c[1]["modeId"] for c in calls],
            ["plan", "ask", "yolo"],
        )
        self.assertEqual(meta["modes"]["currentModeId"], "yolo")

    def test_response_mode_file_delivery_and_admin_toggles(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import BufferedInputFile, Message
        from acp_runner import AcpRunner, GeminiResult
        from config import RuntimeSettingsStore, save_groups_config
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            grp = GroupConfig(
                chat_id=77701,
                name="TableChat",
                allow_computer_access=False,
                response_mode="message",
            )
            cfg = Config(
                bot_token="123:ABC",
                groups={77701: grp},
                groups_config_path=tmp_path / "groups.json",
                agy_cli_path="agy",
                default_model="gemini-4-neon",
                default_effort=None,
                default_approval_mode="default",
                command_timeout=600,
                enable_shell_command=False,
                state_file=tmp_path / "state.json",
                chat_sandbox_dir=tmp_path / "chat_sandbox",
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=tmp_path / "runtime_settings.json",
            )
            save_groups_config(cfg.groups_config_path, cfg.groups)
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            rt_store.update(admin_cwd=str(tmp_path))

            md_table = "| Cell | Value |\n|---|---|\n| A | 1 |"
            runner = AcpRunner(cli_path="agy")
            runner.run = AsyncMock(
                return_value=GeminiResult(
                    text=md_table,
                    session_id="sid-md-1",
                    model="gemini-4-neon",
                    exit_code=0,
                    duration_seconds=0.5,
                )
            )
            router = create_router(cfg, storage, runner, runtime_settings=rt_store)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            # 1. Toggle Admin DM response_mode -> "file" via adm:dm_resp
            admin_menu = MagicMock(spec=Message)
            admin_menu.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            admin_menu.edit_text = AsyncMock()
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=admin_menu, from_user=MagicMock(id=4200), data="adm:dm_resp", answer=AsyncMock())
                )
            )
            self.assertEqual(rt_store.settings.admin_response_mode, "file")
            self.assertEqual(RuntimeSettingsStore(cfg.runtime_settings_file).settings.admin_response_mode, "file")
            self.assertIn(".md File", admin_menu.edit_text.call_args.args[0])

            # 2. Toggle specific chat response_mode -> "file" via adm:pt:77701:resp & verify persistence
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(
                        message=admin_menu,
                        from_user=MagicMock(id=4200),
                        data="adm:pt:77701:resp",
                        answer=AsyncMock(),
                    )
                )
            )
            self.assertEqual(cfg.get_group(77701).response_mode, "file")
            reloaded = load_groups_config(cfg.groups_config_path)
            self.assertEqual(reloaded[77701].response_mode, "file")

            # 3. Sending a prompt in file-mode chat delivers response.md document and deletes status_msg
            status_msg = MagicMock(spec=Message)
            status_msg.chat = MagicMock(id=77701, type=ChatType.PRIVATE)
            status_msg.edit_text = AsyncMock()
            status_msg.delete = AsyncMock()

            user_msg = MagicMock(spec=Message)
            user_msg.chat = MagicMock(id=77701, type=ChatType.PRIVATE)
            user_msg.from_user = MagicMock(id=77701)
            user_msg.is_topic_message = False
            user_msg.message_thread_id = None
            user_msg.text = "Make a table"
            user_msg.bot = None
            user_msg.answer = AsyncMock(return_value=status_msg)
            user_msg.answer_document = AsyncMock()

            _step_coro(msg_handlers["handle_text_prompt"](user_msg))

            user_msg.answer_document.assert_awaited_once()
            sent_doc = user_msg.answer_document.call_args.args[0]
            self.assertIsInstance(sent_doc, BufferedInputFile)
            self.assertEqual(sent_doc.filename, "response.md")
            self.assertEqual(sent_doc.data.decode("utf-8"), md_table)
            status_msg.delete.assert_awaited_once()
            status_msg.edit_text.assert_not_called()

            # 4. Invalid response_mode in groups.json is rejected
            bad_path = tmp_path / "bad_resp.json"
            bad_path.write_text(
                json.dumps({"groups": [{"chat_id": 77701, "allow_computer_access": False, "response_mode": "pdf"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_groups_config(bad_path)

    def test_plan_artifact_autosend_approval_and_slash_forwarding(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner, GeminiResult
        import handlers
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "proj"
            ws.mkdir()
            brain_dir = tmp_path / "brain"
            brain_dir.mkdir()

            grp = GroupConfig(
                chat_id=-100900,
                name="Plan Proj",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                approval_mode="plan",
            )
            cfg = Config(
                bot_token="123:ABC",
                groups={-100900: grp},
                groups_config_path=tmp_path / "groups.json",
                agy_cli_path="agy",
                default_model="gemini-4-neon",
                default_effort=None,
                default_approval_mode="plan",
                command_timeout=600,
                enable_shell_command=False,
                state_file=tmp_path / "state.json",
                chat_sandbox_dir=tmp_path / "chat_sandbox",
                admin_user_ids=frozenset(),
                runtime_settings_file=tmp_path / "runtime_settings.json",
            )
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")
            router = create_router(cfg, storage, runner)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            def _make_group_msg(text: str) -> MagicMock:
                m = MagicMock(spec=Message)
                m.chat = MagicMock(id=-100900, type=ChatType.SUPERGROUP)
                m.from_user = MagicMock(id=999)
                m.is_topic_message = False
                m.message_thread_id = None
                m.text = text
                m.bot = None
                status = MagicMock(spec=Message)
                status.chat = m.chat
                status.edit_text = AsyncMock()
                m.answer = AsyncMock(return_value=status)
                doc_msg = MagicMock(spec=Message)
                doc_msg.chat = m.chat
                doc_msg.edit_reply_markup = AsyncMock()
                m.answer_document = AsyncMock(return_value=doc_msg)
                return m

            # 1. Unknown slash command still returns error without calling runner
            unknown_msg = _make_group_msg("/nonexistent_cmd")
            runner.run = AsyncMock()
            _step_coro(msg_handlers["handle_text_prompt"](unknown_msg))
            runner.run.assert_not_awaited()
            self.assertIn("Unknown command", unknown_msg.answer.call_args.args[0])

            # 2. Native /plan command is forwarded to runner and produces implementation_plan.md
            run_calls: list[dict] = []

            async def _fake_plan_run(**kwargs):
                run_calls.append(kwargs)
                sid = kwargs.get("session_id") or "plan-sess-1"
                if len(run_calls) == 1:
                    sess_dir = brain_dir / sid
                    sess_dir.mkdir(parents=True, exist_ok=True)
                    (sess_dir / "implementation_plan.md").write_text("# Plan\n1. Build feature\n", encoding="utf-8")
                    return GeminiResult(
                        text="Plan ready: [implementation_plan.md](file:///C:/tmp/implementation_plan.md)",
                        session_id=sid,
                        model="gemini-4-neon",
                        exit_code=0,
                        duration_seconds=1.0,
                    )
                return GeminiResult(
                    text="Plan executed successfully!",
                    session_id=sid,
                    model="gemini-4-neon",
                    exit_code=0,
                    duration_seconds=2.0,
                )

            runner.run = AsyncMock(side_effect=_fake_plan_run)
            plan_msg = _make_group_msg("/plan Build a new feature")
            with patch.object(handlers, "BRAIN_ARTIFACTS_DIR", brain_dir):
                _step_coro(msg_handlers["handle_text_prompt"](plan_msg))

            self.assertEqual(len(run_calls), 1)
            self.assertTrue(run_calls[0]["prompt"].startswith("/plan Build a new feature"))
            self.assertIn("System working directory restriction", run_calls[0]["prompt"])
            self.assertEqual(run_calls[0]["approval_mode"], "plan")

            # Bot automatically attached implementation_plan.md with Approve/Reject buttons
            plan_msg.answer_document.assert_awaited_once()
            doc_kwargs = plan_msg.answer_document.call_args.kwargs
            plan_kb = doc_kwargs["reply_markup"]
            self.assertIsNotNone(plan_kb)
            buttons = [b for row in plan_kb.inline_keyboard for b in row]
            approve_btn = next(b for b in buttons if b.callback_data.startswith("plan:approve:"))
            reject_btn = next(b for b in buttons if b.callback_data.startswith("plan:reject:"))
            self.assertIsNotNone(reject_btn)

            # 3. Clicking Approve removes buttons and auto-executes in same session with approval_mode="default"
            doc_msg = plan_msg.answer_document.return_value
            cb_approve = MagicMock(
                message=doc_msg,
                from_user=MagicMock(id=999),
                data=approve_btn.callback_data,
                answer=AsyncMock(),
            )
            with patch.object(handlers, "BRAIN_ARTIFACTS_DIR", brain_dir):
                _step_coro(cb_handlers["cb_plan_approval"](cb_approve))

            doc_msg.edit_reply_markup.assert_awaited_once_with(reply_markup=None)
            self.assertEqual(len(run_calls), 2)
            self.assertEqual(run_calls[1]["session_id"], "plan-sess-1")
            self.assertEqual(run_calls[1]["approval_mode"], "default")

            # 4. Verify Reject removes buttons and does NOT start a new turn
            plan_msg2 = _make_group_msg("/plan Another plan")
            run_calls_before = len(run_calls)

            async def _fake_plan_run_2(**kwargs):
                run_calls.append(kwargs)
                sess_dir = brain_dir / "plan-sess-1"
                sess_dir.mkdir(parents=True, exist_ok=True)
                (sess_dir / "plan_v2.md").write_text("# Plan v2\n", encoding="utf-8")
                return GeminiResult(
                    text="Plan v2 ready",
                    session_id="plan-sess-1",
                    model="gemini-4-neon",
                    exit_code=0,
                    duration_seconds=0.5,
                )

            runner.run = AsyncMock(side_effect=_fake_plan_run_2)
            with patch.object(handlers, "BRAIN_ARTIFACTS_DIR", brain_dir):
                _step_coro(msg_handlers["handle_text_prompt"](plan_msg2))
            self.assertEqual(len(run_calls), run_calls_before + 1)

            kb2 = plan_msg2.answer_document.call_args.kwargs["reply_markup"]
            reject_btn2 = next(
                b for row in kb2.inline_keyboard for b in row if b.callback_data.startswith("plan:reject:")
            )
            doc_msg2 = plan_msg2.answer_document.return_value
            cb_reject = MagicMock(
                message=doc_msg2,
                from_user=MagicMock(id=999),
                data=reject_btn2.callback_data,
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_plan_approval"](cb_reject))
            doc_msg2.edit_reply_markup.assert_awaited_once_with(reply_markup=None)
            self.assertEqual(len(run_calls), run_calls_before + 1)  # No new turn started!


class TestAuditBugFixes(unittest.TestCase):
    def test_chat_busy_locks_settings_and_idle_change_restarts_worker(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner, AcpWorkerInfo
        from config import RuntimeSettingsStore, save_groups_config
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "ws"
            ws.mkdir()
            grp = GroupConfig(
                chat_id=-100555,
                name="BusyProj",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                approval_mode="default",
            )
            cfg = _make_test_config(tmp_path, {-100555: grp})
            cfg = Config(
                bot_token=cfg.bot_token,
                groups=cfg.groups,
                groups_config_path=cfg.groups_config_path,
                agy_cli_path=cfg.agy_cli_path,
                default_model=cfg.default_model,
                default_effort=cfg.default_effort,
                default_approval_mode=cfg.default_approval_mode,
                command_timeout=cfg.command_timeout,
                enable_shell_command=cfg.enable_shell_command,
                state_file=cfg.state_file,
                chat_sandbox_dir=cfg.chat_sandbox_dir,
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=cfg.runtime_settings_file,
            )
            save_groups_config(cfg.groups_config_path, cfg.groups)
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            rt_store.update(admin_cwd=str(ws.resolve()))

            runner = AcpRunner(cli_path="agy")
            router = create_router(cfg, storage, runner, runtime_settings=rt_store)
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            admin_menu = MagicMock(spec=Message)
            admin_menu.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            admin_menu.edit_text = AsyncMock()

            # Simulate an active task running in chat -100555
            fake_worker = MagicMock()
            fake_worker._proc = MagicMock(returncode=None)
            fake_worker.active_turn_count = 1
            runner._active_keys["-100555:10"] = (fake_worker, "sid-active")

            # Attempt to change mode, model, effort, and reset while chat is busy -> all blocked!
            for cb_data in (
                "adm:pt:-100555:mode",
                "adm:pt:-100555:effort",
                "adm:pm:-100555",
                "adm:pe:-100555:dir",
                "adm:reset:-100555",
                "adm:pdel:-100555",
            ):
                cb = MagicMock(
                    message=admin_menu,
                    from_user=MagicMock(id=4200),
                    data=cb_data,
                    answer=AsyncMock(),
                )
                _step_coro(cb_handlers["cb_admin_panel"](cb))
                cb.answer.assert_awaited_once()
                self.assertTrue(cb.answer.call_args.kwargs.get("show_alert"))
                self.assertIn("locked", cb.answer.call_args.args[0])
            self.assertEqual(cfg.get_group(-100555).approval_mode, "default")

            # Also verify Admin DM settings lock while Admin DM is running
            runner._active_keys["4200:0"] = (fake_worker, "sid-adm")
            cb_dm = MagicMock(
                message=admin_menu,
                from_user=MagicMock(id=4200),
                data="adm:dm_mode",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_admin_panel"](cb_dm))
            self.assertIn("locked", cb_dm.answer.call_args.args[0])
            self.assertIsNone(rt_store.settings.admin_approval_mode)

            # Once idle, changing a setting succeeds AND restarts the alive ACP worker of that chat
            runner._active_keys.clear()
            fake_worker.active_turn_count = 0
            runner.get_worker_info = MagicMock(
                return_value=AcpWorkerInfo("chat:-100555", 9999, True, str(ws), 0, 1, 5.0)
            )
            runner.restart_worker = AsyncMock(
                return_value=AcpWorkerInfo("chat:-100555", 10000, True, str(ws), 0, 0, 0.0)
            )
            cb_ok = MagicMock(
                message=admin_menu,
                from_user=MagicMock(id=4200),
                data="adm:pt:-100555:effort",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_admin_panel"](cb_ok))
            self.assertIsNotNone(cfg.get_group(-100555).effort)
            runner.restart_worker.assert_awaited_once()
            self.assertEqual(runner.restart_worker.call_args.kwargs["chat_id"], -100555)

    def test_unix_path_in_pending_admin_input_not_blocked_as_unknown_command(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner
        from config import RuntimeSettingsStore
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = Config(
                bot_token="123:ABC",
                groups={},
                groups_config_path=tmp_path / "groups.json",
                agy_cli_path="agy",
                default_model=None,
                default_effort=None,
                default_approval_mode="default",
                command_timeout=600,
                enable_shell_command=False,
                state_file=tmp_path / "state.json",
                chat_sandbox_dir=tmp_path / "chat_sandbox",
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=tmp_path / "runtime_settings.json",
            )
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            runner = AcpRunner(cli_path="agy")
            router = create_router(cfg, storage, runner, runtime_settings=rt_store)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            admin_menu = MagicMock(spec=Message)
            admin_menu.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            admin_menu.edit_text = AsyncMock()

            # Click "Change Admin DM folder" -> puts admin into pending dm_cwd state
            _step_coro(
                cb_handlers["cb_admin_panel"](
                    MagicMock(message=admin_menu, from_user=MagicMock(id=4200), data="adm:dm_cwd", answer=AsyncMock())
                )
            )
            # Now send a Unix-style path starting with "/"
            path_msg = MagicMock(spec=Message)
            path_msg.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            path_msg.from_user = MagicMock(id=4200)
            path_msg.text = "/nonexistent/unix/project"
            path_msg.answer = AsyncMock()
            _step_coro(msg_handlers["handle_text_prompt"](path_msg))

            sent_text = path_msg.answer.call_args.args[0]
            self.assertNotIn("Unknown command", sent_text)
            self.assertIn("Folder not found", sent_text)

    def test_html_fallback_uses_plain_parse_mode_and_plan_preserves_auto_edit(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.exceptions import TelegramBadRequest
        from aiogram.methods import EditMessageText, SendMessage
        from aiogram.types import Message
        from acp_runner import (
            AcpRunner,
            GeminiResult,
            PermissionOption,
            PermissionRequest,
            evaluate_permission_policy,
        )
        import handlers
        from handlers import _edit_html_safe, _send_html_safe, create_router

        # 1. Plain fallback explicitly passes parse_mode=None
        msg = MagicMock(spec=Message)
        msg.chat = MagicMock(id=-1001)
        bad_send = TelegramBadRequest(
            method=SendMessage(chat_id=-1001, text="x"),
            message="Bad Request: can't parse entities",
        )
        msg.answer = AsyncMock(side_effect=[bad_send, MagicMock()])
        _step_coro(_send_html_safe(msg, "<b>broken", plain_fallback="plain <text>"))
        self.assertEqual(msg.answer.await_count, 2)
        self.assertIsNone(msg.answer.call_args_list[1].kwargs["parse_mode"])

        bad_edit = TelegramBadRequest(
            method=EditMessageText(chat_id=-1001, message_id=1, text="x"),
            message="Bad Request: can't parse entities",
        )
        msg.edit_text = AsyncMock(side_effect=[bad_edit, None])
        _step_coro(_edit_html_safe(msg, "<b>broken", plain_fallback="plain <text>"))
        self.assertEqual(msg.edit_text.await_count, 2)
        self.assertIsNone(msg.edit_text.call_args_list[1].kwargs["parse_mode"])

        # 2. Plan mode rejects fake repo paths containing "/brain/" and ".md"
        opts = [
            PermissionOption("allow_once", "Allow once", "allow_once"),
            PermissionOption("reject_once", "Reject", "reject_once"),
        ]
        sneaky_req = PermissionRequest(
            "1:0", "s1", "tc1", "Edit file", "edit", "C:\\Projects\\app\\brain\\evil.md.py", opts
        )
        sneaky_md = PermissionRequest(
            "1:0", "s1", "tc2", "Edit file", "edit", "C:\\Projects\\app\\brain\\README.md", opts
        )
        self.assertEqual(evaluate_permission_policy("plan", sneaky_req).option_id, "reject_once")
        self.assertEqual(evaluate_permission_policy("plan", sneaky_md).option_id, "reject_once")

        # 3. /plan in an auto_edit chat approves into auto_edit (not downgraded to default)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "proj"
            ws.mkdir()
            brain_dir = tmp_path / "brain"
            brain_dir.mkdir()
            grp = GroupConfig(
                chat_id=-100901,
                name="AutoEditProj",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                approval_mode="auto_edit",
            )
            cfg = _make_test_config(tmp_path, {-100901: grp})
            storage = StateStorage(cfg.state_file, backend="agy")
            runner = AcpRunner(cli_path="agy")
            router = create_router(cfg, storage, runner)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            calls: list[dict] = []

            async def _fake_run(**kwargs):
                calls.append(kwargs)
                sid = kwargs.get("session_id") or "ae-sess-1"
                if len(calls) == 1:
                    (brain_dir / sid).mkdir(parents=True, exist_ok=True)
                    (brain_dir / sid / "implementation_plan.md").write_text("# Plan\n", encoding="utf-8")
                return GeminiResult(text="Done", session_id=sid, model="m", exit_code=0, duration_seconds=0.2)

            runner.run = AsyncMock(side_effect=_fake_run)
            m = MagicMock(spec=Message)
            m.chat = MagicMock(id=-100901, type=ChatType.SUPERGROUP)
            m.from_user = MagicMock(id=999)
            m.is_topic_message = False
            m.message_thread_id = None
            m.text = "/plan Build feature"
            m.bot = None
            st = MagicMock(spec=Message)
            st.chat = m.chat
            st.edit_text = AsyncMock()
            m.answer = AsyncMock(return_value=st)
            doc_msg = MagicMock(spec=Message)
            doc_msg.chat = m.chat
            doc_msg.edit_reply_markup = AsyncMock()
            m.answer_document = AsyncMock(return_value=doc_msg)

            with patch.object(handlers, "BRAIN_ARTIFACTS_DIR", brain_dir):
                _step_coro(msg_handlers["handle_text_prompt"](m))
                kb = m.answer_document.call_args.kwargs["reply_markup"]
                approve_cb = next(
                    b.callback_data
                    for row in kb.inline_keyboard
                    for b in row
                    if b.callback_data.startswith("plan:approve:")
                )
                _step_coro(
                    cb_handlers["cb_plan_approval"](
                        MagicMock(message=doc_msg, from_user=MagicMock(id=999), data=approve_cb, answer=AsyncMock())
                    )
                )
            self.assertEqual(calls[0]["approval_mode"], "plan")
            self.assertEqual(calls[1]["approval_mode"], "auto_edit")

    def test_worker_cwd_refresh_storage_backup_formatting_and_middleware_fixes(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner, _AcpWorker
        from admin_ui import render_chats_list
        from config import save_groups_config
        from middlewares import GroupAuthMiddleware, MAX_RECENT_UNAUTH_GROUPS, _format_group_config_snippet

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            d1 = tmp_path / "d1"
            d2 = tmp_path / "d2"
            d1.mkdir()
            d2.mkdir()

            # 1. _AcpWorker._ensure_session re-resumes when cwd changes
            worker = _AcpWorker(worker_key="chat:1", argv=["agy"], cwd=d1, env={}, sandbox=True)
            req_calls: list[tuple[str, dict]] = []

            async def _fake_req(method: str, params: dict, *, timeout: float = 45.0):
                req_calls.append((method, params))
                return {"sessionId": params.get("sessionId") or "s1"}

            worker.request = AsyncMock(side_effect=_fake_req)
            _step_coro(worker._ensure_session(d1, "s1"))
            _step_coro(worker._ensure_session(d1, "s1"))  # cached
            _step_coro(worker._ensure_session(d2, "s1"))  # cwd changed -> must re-resume!
            self.assertEqual(len(req_calls), 2)
            self.assertEqual(req_calls[0][1]["cwd"], str(d1.resolve()))
            self.assertEqual(req_calls[1][1]["cwd"], str(d2.resolve()))

            # 2. AcpRunner._ensure_worker_for_profile restarts worker on profile change & chat-only disables customizations
            runner = AcpRunner(cli_path="agy")
            with patch("acp_runner.resolve_agy_executable", return_value=["agy"]):
                w1 = _step_coro(
                    runner._ensure_worker_for_profile(
                        chat_id=-1001, workspace_root=d1, unrestricted=False, allow_computer_access=False
                    )
                )
                self.assertIn("--include-default-customizations=false", w1._argv)
                w1.shutdown = AsyncMock()
                w2 = _step_coro(
                    runner._ensure_worker_for_profile(
                        chat_id=-1001, workspace_root=d2, unrestricted=False, allow_computer_access=True
                    )
                )
            w1.shutdown.assert_awaited_once()
            self.assertIsNot(w1, w2)
            self.assertEqual(w2.cwd, d2.resolve())
            self.assertNotIn("--include-default-customizations=false", w2._argv)

            # 3. Corrupted state.json is backed up instead of silently overwritten
            st_file = tmp_path / "state.json"
            st_file.write_text("{corrupt json", encoding="utf-8")
            StateStorage(st_file, backend="agy")
            backups = list(tmp_path.glob("state.json.corrupt.*"))
            self.assertEqual(len(backups), 1)

            # 4. save_groups_config does not fail when an unrelated group's folder was deleted
            gone = tmp_path / "gone"
            g_gone = GroupConfig(chat_id=-1001, name="Gone", allow_computer_access=True, working_dir=gone)
            g_ok = GroupConfig(chat_id=-1002, name="Ok", allow_computer_access=False)
            save_groups_config(tmp_path / "groups.json", {-1001: g_gone, -1002: g_ok})
            self.assertTrue((tmp_path / "groups.json").exists())

            # 5. split_markdown_chunks handles inline triple backticks & huge fence lang without hanging
            inline_md = "Text with ```inline``` span\n" + ("word " * 120)
            chunks = split_markdown_chunks(inline_md, max_len=120)
            self.assertGreater(len(chunks), 1)
            self.assertFalse(chunks[1].startswith("```"))

            # 6. Middleware escapes JSON snippet properly, ignores channels, and caps recent_unauth_groups
            weird_chat = MagicMock(id=-10099, type=ChatType.SUPERGROUP, title='Dev\\Ops "Team"\nLine2')
            snippet = _format_group_config_snippet(weird_chat)
            first_json = snippet.split("\n\n//")[0]
            self.assertEqual(json.loads(first_json)["name"], 'Dev\\Ops "Team"\nLine2')

            mw = GroupAuthMiddleware({})
            ch_msg = MagicMock(spec=Message)
            ch_msg.chat = MagicMock(id=-100888, type=ChatType.CHANNEL)
            ch_msg.from_user = None
            ch_msg.text = "Channel post"
            ch_msg.answer = AsyncMock()
            _step_coro(mw(AsyncMock(), ch_msg, {}))
            ch_msg.answer.assert_not_awaited()

            for i in range(MAX_RECENT_UNAUTH_GROUPS + 25):
                mw._record_unauth_chat(10000 + i, f"User {i}")
            self.assertEqual(len(mw.recent_unauth_groups), MAX_RECENT_UNAUTH_GROUPS)

            # 7. render_chats_list paginates when there are many groups
            many = {
                -1000 - i: GroupConfig(chat_id=-1000 - i, name=f"Group {i:02d}", allow_computer_access=False)
                for i in range(25)
            }
            txt_p0, kb_p0 = render_chats_list(many, admin_chat_id=1, page=0, per_page=10)
            self.assertIn("page 1/3", txt_p0)
            all_cbs = [b.callback_data for row in kb_p0.inline_keyboard for b in row]
            self.assertIn("adm:chats:1", all_cbs)


class TestBotRestart(unittest.TestCase):
    def test_parse_restart_delay_and_windows_command_builders(self) -> None:
        import base64
        from bot_restart import (
            build_windows_restart_script,
            build_windows_terminal_command,
            consume_restart_notice,
            parse_restart_delay,
            write_restart_notice,
        )

        self.assertEqual(parse_restart_delay(None), 10)
        self.assertEqual(parse_restart_delay(""), 10)
        self.assertEqual(parse_restart_delay("15"), 15)
        self.assertEqual(parse_restart_delay("7s"), 7)
        self.assertEqual(parse_restart_delay("12S"), 12)
        self.assertIsNone(parse_restart_delay("0"))
        self.assertIsNone(parse_restart_delay("301"))
        self.assertIsNone(parse_restart_delay("abc"))
        self.assertIsNone(parse_restart_delay("10 20"))

        proj = Path(r"C:\Users\O'Brien\My Bot")
        py = proj / ".venv" / "Scripts" / "python.exe"
        main_py = proj / "main.py"
        script = build_windows_restart_script(
            project_dir=proj,
            python_exe=py,
            main_py=main_py,
            old_pid=4321,
            delay_seconds=10,
        )
        self.assertIn("O''Brien", script)
        self.assertIn("$oldPid = 4321", script)
        self.assertIn("$delay = 10", script)
        self.assertIn("taskkill /PID $oldPid /T /F", script)

        wt_cmd, uses_wt = build_windows_terminal_command(
            project_dir=proj,
            script=script,
            wt_executable="wt.exe",
        )
        self.assertTrue(uses_wt)
        self.assertEqual(wt_cmd[:4], ["wt.exe", "-w", "0", "new-tab"])
        self.assertIn("-EncodedCommand", wt_cmd)
        decoded = base64.b64decode(wt_cmd[-1]).decode("utf-16-le")
        self.assertEqual(decoded, script)

        ps_cmd, uses_wt_fallback = build_windows_terminal_command(
            project_dir=proj,
            script=script,
            wt_executable=None,
        )
        self.assertFalse(uses_wt_fallback)
        self.assertEqual(ps_cmd[0], "powershell.exe")

        with tempfile.TemporaryDirectory() as tmp:
            notice = Path(tmp) / ".restart_notice.json"
            write_restart_notice(notice, chat_id=4200, old_pid=4321, delay_seconds=10)
            self.assertTrue(notice.exists())
            parsed = consume_restart_notice(notice)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["chat_id"], 4200)
            self.assertEqual(parsed["old_pid"], 4321)
            self.assertFalse(notice.exists())
            self.assertIsNone(consume_restart_notice(notice))

            # Stale notice is ignored and deleted
            notice.write_text(
                json.dumps({"chat_id": 4200, "old_pid": 1, "requested_at": 100.0}),
                encoding="utf-8",
            )
            self.assertIsNone(consume_restart_notice(notice, max_age_seconds=60.0))
            self.assertFalse(notice.exists())

    def test_restart_command_and_admin_panel_callbacks(self) -> None:
        import asyncio
        from aiogram.enums import ChatType
        from aiogram.filters import CommandObject
        from aiogram.types import Message
        from acp_runner import AcpRunner
        from bot_restart import RestartPlan
        from config import RuntimeSettingsStore
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_cfg = _make_test_config(tmp_path, {})
            cfg = Config(
                bot_token=base_cfg.bot_token,
                groups=base_cfg.groups,
                groups_config_path=base_cfg.groups_config_path,
                agy_cli_path=base_cfg.agy_cli_path,
                default_model=base_cfg.default_model,
                default_effort=base_cfg.default_effort,
                default_approval_mode=base_cfg.default_approval_mode,
                command_timeout=base_cfg.command_timeout,
                enable_shell_command=base_cfg.enable_shell_command,
                state_file=base_cfg.state_file,
                chat_sandbox_dir=base_cfg.chat_sandbox_dir,
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=base_cfg.runtime_settings_file,
            )
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            runner = AcpRunner(cli_path="agy")

            scheduled_calls: list[dict[str, object]] = []
            stop_called = AsyncMock()

            def _fake_scheduler(**kwargs):
                scheduled_calls.append(kwargs)
                return RestartPlan(
                    delay_seconds=int(kwargs["delay_seconds"]),
                    old_pid=int(kwargs["old_pid"]),
                    project_dir=Path(kwargs["project_dir"]),
                    launcher="windows_terminal",
                    command=("wt.exe",),
                )

            router = create_router(
                cfg,
                storage,
                runner,
                runtime_settings=rt_store,
                on_restart_requested=stop_called,
                restart_scheduler=_fake_scheduler,
            )
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}

            # Non-admin / group message is ignored
            non_admin_msg = MagicMock(spec=Message)
            non_admin_msg.chat = MagicMock(id=-1001, type=ChatType.SUPERGROUP)
            non_admin_msg.from_user = MagicMock(id=9999)
            non_admin_msg.answer = AsyncMock()
            _step_coro(msg_handlers["cmd_restart"](non_admin_msg, CommandObject(prefix="/", command="restart")))
            non_admin_msg.answer.assert_not_awaited()
            self.assertEqual(len(scheduled_calls), 0)

            # Invalid delay argument shows usage error
            admin_msg = MagicMock(spec=Message)
            admin_msg.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            admin_msg.from_user = MagicMock(id=4200)
            admin_msg.answer = AsyncMock()
            _step_coro(
                msg_handlers["cmd_restart"](
                    admin_msg,
                    CommandObject(prefix="/", command="restart", args="999"),
                )
            )
            self.assertEqual(len(scheduled_calls), 0)
            self.assertIn("Invalid delay value", admin_msg.answer.call_args.args[0])

            # Admin panel restart confirmation view renders properly
            menu_msg = MagicMock(spec=Message)
            menu_msg.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            menu_msg.edit_text = AsyncMock()
            cb_prompt = MagicMock(
                message=menu_msg,
                from_user=MagicMock(id=4200),
                data="adm:restart",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_admin_panel"](cb_prompt))
            menu_msg.edit_text.assert_awaited_once()
            self.assertIn("Restart Telegravity Bot", menu_msg.edit_text.call_args.args[0])

            # Valid /restart 10 schedules restart & triggers graceful stop callback
            async def _run_restart_and_wait() -> None:
                await msg_handlers["cmd_restart"](
                    admin_msg,
                    CommandObject(prefix="/", command="restart", args="1"),
                )
                # Second immediate call is guarded against duplicates
                await msg_handlers["cmd_restart"](
                    admin_msg,
                    CommandObject(prefix="/", command="restart", args="10"),
                )
                await asyncio.sleep(0.5)

            asyncio.run(_run_restart_and_wait())
            self.assertEqual(len(scheduled_calls), 1)
            self.assertEqual(scheduled_calls[0]["delay_seconds"], 1)
            self.assertEqual(scheduled_calls[0]["notify_chat_id"], 4200)
            stop_called.assert_awaited_once()
            self.assertIn("already scheduled", admin_msg.answer.call_args.args[0])


class TestVoiceAndAudioSupport(unittest.TestCase):
    def test_voice_and_audio_handlers_for_agent_admin_and_chat_only(self) -> None:
        import base64
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner, AudioAttachment, GeminiResult
        from config import RuntimeSettingsStore
        from handlers import create_router

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "ws"
            ws.mkdir()
            admin_dir = tmp_path / "admin_dir"
            admin_dir.mkdir()

            agent_grp = GroupConfig(
                chat_id=-100400,
                name="AgentGroup",
                allow_computer_access=True,
                working_dir=ws.resolve(),
            )
            chat_only_grp = GroupConfig(
                chat_id=555444,
                name="ChatOnlyDM",
                allow_computer_access=False,
            )
            cfg = _make_test_config(tmp_path, {-100400: agent_grp, 555444: chat_only_grp})
            cfg = Config(
                bot_token=cfg.bot_token,
                groups=cfg.groups,
                groups_config_path=cfg.groups_config_path,
                agy_cli_path=cfg.agy_cli_path,
                default_model=cfg.default_model,
                default_effort=cfg.default_effort,
                default_approval_mode=cfg.default_approval_mode,
                command_timeout=cfg.command_timeout,
                enable_shell_command=cfg.enable_shell_command,
                state_file=cfg.state_file,
                chat_sandbox_dir=cfg.chat_sandbox_dir,
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=cfg.runtime_settings_file,
            )
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            rt_store.update(admin_cwd=str(admin_dir.resolve()))

            run_calls: list[dict] = []

            async def _fake_run(**kwargs):
                run_calls.append(kwargs)
                return GeminiResult(
                    text="Heard you!",
                    session_id="sid-audio-1",
                    model="gemini-4-neon",
                    exit_code=0,
                    duration_seconds=0.4,
                )

            runner = AcpRunner(cli_path="agy")
            runner.run = AsyncMock(side_effect=_fake_run)
            router = create_router(cfg, storage, runner, runtime_settings=rt_store)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            self.assertIn("handle_voice", msg_handlers)
            self.assertIn("handle_audio", msg_handlers)

            async def _fake_download(media, destination):
                payload = b"OggS-fake-audio-bytes"
                if isinstance(destination, Path):
                    destination.write_bytes(payload)
                else:
                    destination.write(payload)

            fake_bot = MagicMock()
            fake_bot.download = AsyncMock(side_effect=_fake_download)
            fake_bot.send_chat_action = AsyncMock()

            # 1. Voice message in agent supergroup -> saved to .telegram_uploads/<thread_id>/ + AudioAttachment
            status_msg = MagicMock(spec=Message)
            status_msg.chat = MagicMock(id=-100400, type=ChatType.SUPERGROUP)
            status_msg.edit_text = AsyncMock()
            voice_msg = MagicMock(spec=Message)
            voice_msg.chat = MagicMock(id=-100400, type=ChatType.SUPERGROUP)
            voice_msg.from_user = MagicMock(id=9001)
            voice_msg.is_topic_message = True
            voice_msg.message_thread_id = 12
            voice_msg.caption = None
            voice_msg.voice = MagicMock(file_unique_id="v123", mime_type="audio/ogg", duration=7)
            voice_msg.bot = fake_bot
            voice_msg.answer = AsyncMock(return_value=status_msg)

            _step_coro(msg_handlers["handle_voice"](voice_msg))
            self.assertEqual(len(run_calls), 1)
            self.assertIn("voice message", run_calls[0]["prompt"])
            self.assertIn(".telegram_uploads/12/", run_calls[0]["prompt"].replace("\\", "/"))
            atts1 = run_calls[0]["audio_attachments"]
            self.assertEqual(len(atts1), 1)
            self.assertIsInstance(atts1[0], AudioAttachment)
            self.assertEqual(atts1[0].mime_type, "audio/ogg")
            self.assertEqual(base64.b64decode(atts1[0].data_b64), b"OggS-fake-audio-bytes")
            self.assertTrue(atts1[0].file_path.is_file())

            # 2. Audio file in Admin DM -> saved to <admin_dir>/.telegram_uploads/admin/ with metadata + caption
            admin_status = MagicMock(spec=Message)
            admin_status.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            admin_status.edit_text = AsyncMock()
            audio_msg = MagicMock(spec=Message)
            audio_msg.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            audio_msg.from_user = MagicMock(id=4200)
            audio_msg.is_topic_message = False
            audio_msg.message_thread_id = None
            audio_msg.caption = "Transcribe this track"
            audio_msg.audio = MagicMock(
                file_unique_id="a456",
                file_name="meeting.mp3",
                mime_type="audio/mpeg",
                duration=45,
                title="Standup",
                performer="Team",
            )
            audio_msg.bot = fake_bot
            audio_msg.answer = AsyncMock(return_value=admin_status)

            _step_coro(msg_handlers["handle_audio"](audio_msg))
            self.assertEqual(len(run_calls), 2)
            self.assertIn("Transcribe this track", run_calls[1]["prompt"])
            self.assertIn("Standup", run_calls[1]["prompt"])
            atts2 = run_calls[1]["audio_attachments"]
            self.assertEqual(atts2[0].mime_type, "audio/mpeg")
            self.assertIn(".telegram_uploads/admin/", str(atts2[0].file_path).replace("\\", "/"))
            self.assertTrue(atts2[0].file_path.is_file())

            # 3. Voice message in chat-only DM -> in-memory download only (file_path=None)
            co_status = MagicMock(spec=Message)
            co_status.chat = MagicMock(id=555444, type=ChatType.PRIVATE)
            co_status.edit_text = AsyncMock()
            co_voice = MagicMock(spec=Message)
            co_voice.chat = MagicMock(id=555444, type=ChatType.PRIVATE)
            co_voice.from_user = MagicMock(id=555444)
            co_voice.is_topic_message = False
            co_voice.message_thread_id = None
            co_voice.caption = None
            co_voice.voice = MagicMock(file_unique_id="v789", mime_type="audio/ogg", duration=4)
            co_voice.bot = fake_bot
            co_voice.answer = AsyncMock(return_value=co_status)

            _step_coro(msg_handlers["handle_voice"](co_voice))
            self.assertEqual(len(run_calls), 3)
            atts3 = run_calls[2]["audio_attachments"]
            self.assertIsNone(atts3[0].file_path)
            self.assertEqual(base64.b64decode(atts3[0].data_b64), b"OggS-fake-audio-bytes")

    def test_acp_worker_audio_prompt_capabilities_and_fallback(self) -> None:
        from acp_runner import AcpRpcError, AudioAttachment, _AcpWorker

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_audio_file = tmp_path / "voice.ogg"
            fake_audio_file.write_bytes(b"audio")

            # A. Backend advertises promptCapabilities.audio=True -> sends inline audio block
            worker = _AcpWorker(
                worker_key="chat:1",
                argv=["agy", "acp", "--stdio"],
                cwd=tmp_path,
                env={},
                sandbox=True,
            )
            worker.capabilities = {"promptCapabilities": {"audio": True}}
            worker.ensure_started = AsyncMock()
            worker._ensure_session = AsyncMock(return_value=("s1", {}))
            worker._apply_session_preferences = AsyncMock(return_value=None)
            sent_payloads: list[dict] = []

            async def _ok_request(method: str, params: dict, *, timeout: float = 15.0, register_future=None):
                sent_payloads.append(params)
                return {"stopReason": "end_turn"}

            worker.request = AsyncMock(side_effect=_ok_request)
            att_disk = AudioAttachment(data_b64="YXVkaW8=", mime_type="audio/ogg", file_path=fake_audio_file)
            res_ok = _step_coro(
                worker.run_prompt(
                    session_key="1:0",
                    prompt="Listen",
                    cwd=tmp_path,
                    session_id="s1",
                    model=None,
                    effort=None,
                    approval_mode="default",
                    timeout=60,
                    on_progress=None,
                    on_permission_request=None,
                    audio_attachments=(att_disk,),
                )
            )
            self.assertEqual(res_ok.exit_code, 0)
            self.assertEqual(len(sent_payloads[0]["prompt"]), 2)
            self.assertEqual(sent_payloads[0]["prompt"][1]["type"], "audio")
            self.assertEqual(sent_payloads[0]["prompt"][1]["mimeType"], "audio/ogg")

            # B. Backend rejects inline audio with AcpRpcError -> retries text-only when file_path exists
            retry_payloads: list[dict] = []

            async def _fail_then_ok(method: str, params: dict, *, timeout: float = 15.0, register_future=None):
                retry_payloads.append(params)
                if len(retry_payloads) == 1:
                    raise AcpRpcError(-32602, "Unsupported audio mimeType")
                return {"stopReason": "end_turn"}

            worker.request = AsyncMock(side_effect=_fail_then_ok)
            res_retry = _step_coro(
                worker.run_prompt(
                    session_key="1:0",
                    prompt="Listen from file",
                    cwd=tmp_path,
                    session_id="s1",
                    model=None,
                    effort=None,
                    approval_mode="default",
                    timeout=60,
                    on_progress=None,
                    on_permission_request=None,
                    audio_attachments=(att_disk,),
                )
            )
            self.assertEqual(res_retry.exit_code, 0)
            self.assertEqual(len(retry_payloads), 2)
            self.assertEqual(len(retry_payloads[1]["prompt"]), 1)
            self.assertEqual(retry_payloads[1]["prompt"][0]["type"], "text")

            # C. Backend does NOT advertise audio support + chat-only (no file_path) -> returns clear error
            worker.capabilities = {"promptCapabilities": {"audio": False}}
            worker.request = AsyncMock()
            att_mem = AudioAttachment(data_b64="YXVkaW8=", mime_type="audio/ogg", file_path=None)
            res_err = _step_coro(
                worker.run_prompt(
                    session_key="1:0",
                    prompt="Listen",
                    cwd=tmp_path,
                    session_id="s1",
                    model=None,
                    effort=None,
                    approval_mode="default",
                    timeout=60,
                    on_progress=None,
                    on_permission_request=None,
                    audio_attachments=(att_mem,),
                )
            )
            self.assertEqual(res_err.exit_code, 1)
            self.assertIn("chat-only", res_err.error_message)
            worker.request.assert_not_awaited()

    def test_middleware_recognizes_unauthorized_voice_message(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from middlewares import GroupAuthMiddleware

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_test_config(Path(tmp), {})
            recent_unauth: dict[int, str] = {}
            mw = GroupAuthMiddleware(cfg, recent_unauth_groups=recent_unauth)
            handler = AsyncMock()

            voice_dm = MagicMock(spec=Message)
            voice_dm.from_user = MagicMock(id=991122, is_bot=False, full_name="VoiceUser", username="voiceuser")
            voice_dm.chat = MagicMock(id=991122, type=ChatType.PRIVATE, title=None, full_name="VoiceUser", username="voiceuser")
            voice_dm.text = None
            voice_dm.caption = None
            voice_dm.document = None
            voice_dm.photo = None
            voice_dm.voice = MagicMock(file_unique_id="v1")
            voice_dm.audio = None
            voice_dm.answer = AsyncMock()

            res = _step_coro(mw(handler, voice_dm, {}))
            self.assertIsNone(res)
            handler.assert_not_awaited()
            voice_dm.answer.assert_awaited_once()
            self.assertIn(991122, recent_unauth)


class TestChatSettingsAndLock(unittest.TestCase):
    def test_chat_settings_command_callbacks_and_admin_lock(self) -> None:
        from aiogram.enums import ChatType
        from aiogram.types import Message
        from acp_runner import AcpRunner
        from config import RuntimeSettingsStore, save_groups_config
        from handlers import create_router
        from main import BOT_COMMANDS

        self.assertIn("settings", {c.command for c in BOT_COMMANDS})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws = tmp_path / "proj"
            ws.mkdir()

            agent_grp = GroupConfig(
                chat_id=-100801,
                name="TeamWorkspace",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                approval_mode="default",
                lock_settings=False,
            )
            other_grp = GroupConfig(
                chat_id=-100802,
                name="OtherWorkspace",
                allow_computer_access=True,
                working_dir=ws.resolve(),
                approval_mode="default",
            )
            chat_only_grp = GroupConfig(
                chat_id=555803,
                name="ChatOnlyUser",
                allow_computer_access=False,
            )

            cfg = _make_test_config(
                tmp_path,
                {-100801: agent_grp, -100802: other_grp, 555803: chat_only_grp},
            )
            cfg = Config(
                bot_token=cfg.bot_token,
                groups=cfg.groups,
                groups_config_path=cfg.groups_config_path,
                agy_cli_path=cfg.agy_cli_path,
                default_model=cfg.default_model,
                default_effort=cfg.default_effort,
                default_approval_mode=cfg.default_approval_mode,
                command_timeout=cfg.command_timeout,
                enable_shell_command=cfg.enable_shell_command,
                state_file=cfg.state_file,
                chat_sandbox_dir=cfg.chat_sandbox_dir,
                admin_user_ids=frozenset({4200}),
                runtime_settings_file=cfg.runtime_settings_file,
            )
            save_groups_config(cfg.groups_config_path, cfg.groups)
            storage = StateStorage(cfg.state_file, backend="agy")
            rt_store = RuntimeSettingsStore(cfg.runtime_settings_file)
            rt_store.update(admin_cwd=str(ws.resolve()))

            runner = AcpRunner(cli_path="agy")
            runner.delete_session = AsyncMock(return_value=(True, "deleted"))
            runner.stop_worker = AsyncMock(return_value=True)
            router = create_router(cfg, storage, runner, runtime_settings=rt_store)
            msg_handlers = {h.callback.__name__: h.callback for h in router.message.handlers}
            cb_handlers = {h.callback.__name__: h.callback for h in router.callback_query.handlers}
            self.assertIn("cmd_settings", msg_handlers)
            self.assertIn("cb_chat_settings", cb_handlers)

            # 1. Chat-only chat cannot open /settings
            co_msg = MagicMock(spec=Message)
            co_msg.chat = MagicMock(id=555803, type=ChatType.PRIVATE)
            co_msg.from_user = MagicMock(id=555803)
            co_msg.is_topic_message = False
            co_msg.message_thread_id = None
            co_msg.answer = AsyncMock()
            _step_coro(msg_handlers["cmd_settings"](co_msg))
            self.assertIn("chat-only", co_msg.answer.call_args.args[0])

            # 2. Full-agent chat opens /settings -> gets narrowed cfg:* keyboard (model & behavior only)
            grp_msg = MagicMock(spec=Message)
            grp_msg.chat = MagicMock(id=-100801, type=ChatType.SUPERGROUP)
            grp_msg.from_user = MagicMock(id=9001)
            grp_msg.is_topic_message = True
            grp_msg.message_thread_id = 3
            grp_msg.answer = AsyncMock(return_value=grp_msg)
            grp_msg.edit_text = AsyncMock()
            _step_coro(msg_handlers["cmd_settings"](grp_msg))
            settings_text = grp_msg.answer.call_args.args[0]
            self.assertNotIn("/sh commands", settings_text)
            kb = grp_msg.answer.call_args.kwargs["reply_markup"]
            cbs = [b.callback_data for row in kb.inline_keyboard for b in row]
            self.assertIn("cfg:pm:-100801", cbs)
            self.assertIn("cfg:pt:-100801:effort", cbs)
            self.assertIn("cfg:pt:-100801:mode", cbs)
            self.assertIn("cfg:pe:-100801:sysprompt", cbs)
            self.assertIn("cfg:pt:-100801:resp", cbs)
            self.assertIn("cfg:pt:-100801:timeout", cbs)
            self.assertIn("cfg:reset:-100801", cbs)
            self.assertFalse(any(c.startswith("adm:") for c in cbs))
            self.assertFalse(
                any(
                    tok in c
                    for c in cbs
                    for tok in (":dir", ":name", ":sh", ":lock", ":pdel", ":access", "acp_stop", "acp_restart")
                )
            )

            # 3. Chat user changes approval mode, response format, and system prompt via cfg:*
            cb_mode = MagicMock(
                message=grp_msg,
                from_user=MagicMock(id=9001),
                data="cfg:pt:-100801:mode",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_chat_settings"](cb_mode))
            self.assertIsNone(cfg.get_group(-100801).approval_mode)  # cycled default -> None

            cb_resp = MagicMock(
                message=grp_msg,
                from_user=MagicMock(id=9001),
                data="cfg:pt:-100801:resp",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_chat_settings"](cb_resp))
            self.assertEqual(cfg.get_group(-100801).response_mode, "file")

            # Foreign chat_id callback is strictly rejected
            cb_foreign = MagicMock(
                message=grp_msg,
                from_user=MagicMock(id=9001),
                data="cfg:pt:-100802:resp",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_chat_settings"](cb_foreign))
            self.assertTrue(cb_foreign.answer.call_args.kwargs.get("show_alert"))
            self.assertEqual(cfg.get_group(-100802).response_mode, "message")

            # Forged admin-only / restricted cfg:* callbacks are strictly rejected
            runner.stop_worker.reset_mock()
            for forged_data in (
                "cfg:pe:-100801:dir",
                "cfg:pe:-100801:name",
                "cfg:pt:-100801:sh",
                "cfg:acp_stop:-100801",
                "cfg:acp_restart:-100801",
                "cfg:add_mkdir",
            ):
                cb_forged = MagicMock(
                    message=grp_msg,
                    from_user=MagicMock(id=9001),
                    data=forged_data,
                    answer=AsyncMock(),
                )
                _step_coro(cb_handlers["cb_chat_settings"](cb_forged))
                self.assertTrue(
                    cb_forged.answer.call_args.kwargs.get("show_alert"),
                    f"Expected alert for restricted callback {forged_data}",
                )
            runner.stop_worker.assert_not_awaited()
            self.assertEqual(cfg.get_group(-100801).name, "TeamWorkspace")

            # System Prompt edit via text input in chat /settings works and persists
            cb_sysprompt = MagicMock(
                message=grp_msg,
                from_user=MagicMock(id=9001),
                data="cfg:pe:-100801:sysprompt",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_chat_settings"](cb_sysprompt))
            sp_reply = MagicMock(spec=Message)
            sp_reply.chat = MagicMock(id=-100801, type=ChatType.SUPERGROUP)
            sp_reply.from_user = MagicMock(id=9001)
            sp_reply.is_topic_message = True
            sp_reply.message_thread_id = 3
            sp_reply.text = "Be concise and precise."
            sp_reply.answer = AsyncMock()
            _step_coro(msg_handlers["handle_text_prompt"](sp_reply))
            self.assertEqual(cfg.get_group(-100801).system_prompt, "Be concise and precise.")
            self.assertEqual(
                load_groups_config(cfg.groups_config_path)[-100801].system_prompt,
                "Be concise and precise.",
            )

            # /sh is strictly blocked in full-agent non-admin chats, and allowed in Admin DM
            from aiogram.filters import CommandObject

            grp_msg.answer.reset_mock()
            _step_coro(
                msg_handlers["cmd_sh"](
                    grp_msg,
                    CommandObject(prefix="/", command="sh", args="echo hi"),
                )
            )
            self.assertIn("only in Admin DM", grp_msg.answer.call_args.args[0])

            adm_sh_msg = MagicMock(spec=Message)
            adm_sh_msg.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            adm_sh_msg.from_user = MagicMock(id=4200)
            adm_sh_msg.answer = AsyncMock()
            _step_coro(
                msg_handlers["cmd_sh"](
                    adm_sh_msg,
                    CommandObject(prefix="/", command="sh", args=""),
                )
            )
            self.assertIn("Usage:", adm_sh_msg.answer.call_args.args[0])

            # 4. Admin locks settings via adm:pt:-100801:lock -> persists & blocks /settings + cfg:*
            admin_menu = MagicMock(spec=Message)
            admin_menu.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            admin_menu.edit_text = AsyncMock()
            cb_lock = MagicMock(
                message=admin_menu,
                from_user=MagicMock(id=4200),
                data="adm:pt:-100801:lock",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_admin_panel"](cb_lock))
            self.assertTrue(cfg.get_group(-100801).lock_settings)
            self.assertTrue(load_groups_config(cfg.groups_config_path)[-100801].lock_settings)

            # /settings command is now refused
            grp_msg.answer.reset_mock()
            _step_coro(msg_handlers["cmd_settings"](grp_msg))
            self.assertIn("locked by the administrator", grp_msg.answer.call_args.args[0])

            # Stale cfg:* button click is also refused!
            cb_stale = MagicMock(
                message=grp_msg,
                from_user=MagicMock(id=9001),
                data="cfg:pt:-100801:resp",
                answer=AsyncMock(),
            )
            _step_coro(cb_handlers["cb_chat_settings"](cb_stale))
            self.assertTrue(cb_stale.answer.call_args.kwargs.get("show_alert"))
            self.assertIn("locked by the administrator", cb_stale.answer.call_args.args[0])
            self.assertEqual(cfg.get_group(-100801).response_mode, "file")  # unchanged!

            # 5. Admin unlocks via adm:pt:-100801:lock -> /settings works again
            _step_coro(cb_handlers["cb_admin_panel"](cb_lock))
            self.assertFalse(cfg.get_group(-100801).lock_settings)
            grp_msg.answer.reset_mock()
            _step_coro(msg_handlers["cmd_settings"](grp_msg))
            self.assertNotIn("locked by the administrator", grp_msg.answer.call_args.args[0])

            # 6. Admin DM /settings opens Admin DM detail view
            adm_msg = MagicMock(spec=Message)
            adm_msg.chat = MagicMock(id=4200, type=ChatType.PRIVATE)
            adm_msg.from_user = MagicMock(id=4200)
            adm_msg.answer = AsyncMock()
            _step_coro(msg_handlers["cmd_settings"](adm_msg))
            self.assertIn("Admin DM", adm_msg.answer.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
