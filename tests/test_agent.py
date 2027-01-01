"""Unit tests for local-agent tools and conversation loop."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock, patch

from local_agent.agent import CodingAgent, handle_slash_command, trim_history
from local_agent.cli import parse_args
from local_agent.client import strip_thinking_tags
from local_agent.config import AgentConfig
from local_agent.modes import build_system_prompt
from local_agent.tools import TOOL_SCHEMAS, ToolRunner
from local_agent.web_tools import extract_readable_text, parse_ddg_html_results


class ToolRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "app.py").write_text(
            "def greet(name):\n    return f'Hello, {name}'\n",
            encoding="utf-8",
        )
        self.runner = ToolRunner(self.root, auto_approve=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_list_and_search(self) -> None:
        listed = self.runner.list_files()
        self.assertIn("src/", listed)
        self.assertIn("src/app.py", listed)

        found = self.runner.search_text("greet")
        self.assertIn("src/app.py:1:", found)

    def test_search_text_rg_git_grep_and_python_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            target = root / "src" / "mod.py"
            target.write_text("def needle():\n    return 42\n", encoding="utf-8")
            runner = ToolRunner(root, auto_approve=True)

            # 1. rg 우선 경로
            rg_proc = mock.Mock(
                returncode=0, stdout="src/mod.py:1:def needle():\n", stderr=""
            )
            with (
                mock.patch(
                    "local_agent.tools.shutil.which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch(
                    "local_agent.tools.subprocess.run", return_value=rg_proc
                ) as run_mock,
            ):
                out = runner.search_text("needle")
                self.assertIn("needle", out)
                self.assertIn("/usr/bin/rg", run_mock.call_args[0][0][0])

            # 2. rg 실패 -> git grep 폴백
            (root / ".git").mkdir()
            git_proc = mock.Mock(
                returncode=0, stdout="src/mod.py:1:def needle():\n", stderr=""
            )

            def _side_effect(cmd, **_kwargs):
                if cmd[0].endswith("rg"):
                    return mock.Mock(returncode=2, stdout="", stderr="rg error")
                return git_proc

            with (
                mock.patch(
                    "local_agent.tools.shutil.which",
                    side_effect=lambda name: f"/usr/bin/{name}",
                ),
                mock.patch(
                    "local_agent.tools.subprocess.run", side_effect=_side_effect
                ),
            ):
                out = runner.search_text("needle")
                self.assertIn("needle", out)

            # 3. 둘 다 불가 -> Python 순회 안전망
            with (
                mock.patch("local_agent.tools.shutil.which", return_value=None),
                mock.patch(
                    "local_agent.tools.subprocess.run",
                    side_effect=AssertionError("should not run"),
                ),
            ):
                out = runner.search_text("needle")
                self.assertIn("src/mod.py:1:", out)

    def test_ruff_check_read_only_and_missing_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = ToolRunner(root, auto_approve=True)

            self.assertIn("Error: Path not found:", runner.ruff_check("does_not_exist"))

            proc = mock.Mock(returncode=0, stdout="All checks passed!\n", stderr="")
            with (
                mock.patch(
                    "local_agent.tools.shutil.which", return_value="/usr/bin/ruff"
                ),
                mock.patch(
                    "local_agent.tools.subprocess.run", return_value=proc
                ) as run_mock,
            ):
                out = runner.ruff_check(".")
                self.assertEqual(out, "All checks passed!")
                dispatched = runner.dispatch("ruff_check", {"path": "."})
                self.assertEqual(dispatched, "All checks passed!")
                cmd = run_mock.call_args[0][0]
                self.assertEqual(cmd[:2], ["/usr/bin/ruff", "check"])
                self.assertNotIn("--fix", cmd)

    def test_ruff_check_truncation_and_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = ToolRunner(Path(tmp), auto_approve=True)

            long_out = "E501 line too long\n" * 400
            proc_trunc = mock.Mock(returncode=1, stdout=long_out, stderr="")
            with (
                mock.patch(
                    "local_agent.tools.shutil.which", return_value="/usr/bin/ruff"
                ),
                mock.patch("local_agent.tools.subprocess.run", return_value=proc_trunc),
            ):
                out = runner.ruff_check(".")
                self.assertIn("ruff check exit 1:", out)
                self.assertIn("... (truncated)", out)
                self.assertLessEqual(len(out), 4100)

            proc_err = mock.Mock(returncode=2, stdout="", stderr="bad config")
            with (
                mock.patch(
                    "local_agent.tools.shutil.which", return_value="/usr/bin/ruff"
                ),
                mock.patch("local_agent.tools.subprocess.run", return_value=proc_err),
            ):
                out = runner.ruff_check(".")
                self.assertEqual(out, "ruff check exit 2:\nbad config")

    def test_read_edit_and_write(self) -> None:
        read_res = self.runner.read_file("src/app.py", start_line=1, end_line=2)
        self.assertIn("L1: def greet(name):", read_res)

        edit_res = self.runner.edit_file("src/app.py", "Hello", "Hi")
        self.assertIn("Successfully edited", edit_res)
        self.assertIn(
            "Hi, {name}", (self.root / "src" / "app.py").read_text(encoding="utf-8")
        )

        write_res = self.runner.write_file("notes/todo.txt", "line1\nline2\n")
        self.assertIn("Successfully wrote", write_res)
        self.assertTrue((self.root / "notes" / "todo.txt").exists())

    def test_read_file_line_limits_and_invalid_ranges(self) -> None:
        target = self.root / "large.txt"
        target.write_text(
            "".join(f"line-{i}\n" for i in range(1, 201)),
            encoding="utf-8",
        )

        result = self.runner.read_file(
            "large.txt",
            start_line=10,
            end_line=200,
        )

        self.assertIn("lines 10-159 of 200", result)
        self.assertIn("L10: line-10", result)
        self.assertIn("L159: line-159", result)
        self.assertNotIn("L160:", result)
        self.assertEqual(
            sum(1 for line in result.splitlines() if line.startswith("L")),
            150,
        )

        reversed_range = self.runner.read_file(
            "large.txt",
            start_line=20,
            end_line=10,
        )
        self.assertIn("cannot be less than start_line", reversed_range)

        invalid_start = self.runner.read_file(
            "large.txt",
            start_line="invalid",
        )
        self.assertIn("must be integers", invalid_start)

        invalid_end = self.runner.read_file(
            "large.txt",
            start_line=1,
            end_line="invalid",
        )
        self.assertIn("must be integers", invalid_end)

    def test_path_traversal_blocked(self) -> None:
        res = self.runner.dispatch("read_file", {"path": "../secret.txt"})
        self.assertIn("접근 거부", res)

    def test_apply_patch_and_state_helpers(self) -> None:
        import tempfile

        from local_agent.agent import (
            CodingAgent,
            handle_slash_command,
            load_agent_state,
            record_agent_state_change,
        )

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            target = base_dir / "sample.py"
            target.write_text("def calc(x):\n    return x + 1\n", encoding="utf-8")

            runner = ToolRunner(base_dir, auto_approve=True)
            out = runner.dispatch(
                "apply_patch",
                {
                    "path": "sample.py",
                    "old_text": "return x + 1",
                    "new_text": "return x * 2",
                },
            )
            self.assertIn("완료", out)
            self.assertIn("x * 2", target.read_text(encoding="utf-8"))

            record_agent_state_change(
                base_dir, "apply_patch", {"path": "sample.py"}, out
            )
            state_text = load_agent_state(base_dir)
            self.assertIn("sample.py", state_text)

            agent = CodingAgent(workspace_root=base_dir, mode="code")
            self.assertTrue(handle_slash_command(agent, "/rounds 75"))
            self.assertEqual(agent.max_rounds, 75)

    def test_high_risk_command_is_blocked_even_with_auto_approval(self) -> None:
        self.runner.auto_approve_commands = True
        with mock.patch("local_agent.tools.subprocess.Popen") as popen:
            result = self.runner.run_command("rm -rf /")
        self.assertIn("Blocked run_command: HIGH risk", result)
        popen.assert_not_called()

    def test_dangerous_command_after_separator_is_blocked(self) -> None:
        self.runner.auto_approve_commands = True
        commands = (
            "echo ok; rm -rf /",
            "echo ok && sudo rm -rf /",
            "echo ok | cat; rm -rf /",
        )
        with mock.patch("local_agent.tools.subprocess.Popen") as popen:
            for command in commands:
                result = self.runner.run_command(command)
                self.assertIn("Blocked run_command: HIGH risk", result)
        popen.assert_not_called()

    def test_medium_risk_command_requires_confirmation_each_time(self) -> None:
        self.runner.auto_approve_commands = True
        proc = MagicMock()
        proc.pid = 1234
        proc.returncode = 0
        proc.communicate.return_value = ("", "")
        with (
            mock.patch("local_agent.tools.confirm_action", return_value="y") as confirm,
            mock.patch(
                "local_agent.tools.subprocess.Popen", return_value=proc
            ) as popen,
        ):
            result = self.runner.run_command("rm -f notes.txt")
        self.assertIn("Exit code: 0", result)
        confirm.assert_called_once()
        popen.assert_called_once()
        self.assertTrue(self.runner.auto_approve_commands)

    def test_shell_chaining_requires_confirmation(self) -> None:
        self.runner.auto_approve_commands = True
        proc = MagicMock()
        proc.pid = 1234
        proc.returncode = 0
        proc.communicate.return_value = ("ok", "")
        with (
            mock.patch("local_agent.tools.confirm_action", return_value="y") as confirm,
            mock.patch("local_agent.tools.subprocess.Popen", return_value=proc),
        ):
            result = self.runner.run_command("echo ok && echo second")
        self.assertIn("Exit code: 0", result)
        confirm.assert_called_once()

    def test_run_command(self) -> None:
        proc = MagicMock()
        proc.pid = 1234
        proc.returncode = 0
        proc.communicate.return_value = ("ok\\n", "")

        with (
            mock.patch("local_agent.tools.confirm_action", return_value="y"),
            mock.patch(
                "local_agent.tools.subprocess.Popen", return_value=proc
            ) as popen,
        ):
            result = self.runner.run_command("echo ok")

        self.assertIn("Exit code: 0", result)
        self.assertIn("ok", result)
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_run_command_requires_separate_approval(self) -> None:
        with (
            mock.patch("local_agent.tools.confirm_action", return_value="n") as confirm,
            mock.patch("local_agent.tools.subprocess.Popen") as popen,
        ):
            result = self.runner.run_command("echo blocked")

        self.assertEqual(result, "User declined run_command.")
        confirm.assert_called_once()
        popen.assert_not_called()

    def test_run_command_y_approves_once(self) -> None:
        proc = MagicMock()
        proc.pid = 1234
        proc.returncode = 0
        proc.communicate.return_value = ("ok\\n", "")

        with (
            mock.patch(
                "local_agent.tools.confirm_action", side_effect=["y", "n"]
            ) as confirm,
            mock.patch(
                "local_agent.tools.subprocess.Popen", return_value=proc
            ) as popen,
        ):
            first = self.runner.run_command("echo first")
            second = self.runner.run_command("echo second")

        self.assertIn("Exit code: 0", first)
        self.assertEqual(second, "User declined run_command.")
        self.assertEqual(confirm.call_count, 2)
        self.assertEqual(popen.call_count, 1)
        self.assertFalse(self.runner.auto_approve_commands)

    def test_run_command_a_approves_commands_for_session(self) -> None:
        proc = MagicMock()
        proc.pid = 1234
        proc.returncode = 0
        proc.communicate.return_value = ("ok\\n", "")

        with (
            mock.patch("local_agent.tools.confirm_action", return_value="a") as confirm,
            mock.patch(
                "local_agent.tools.subprocess.Popen", return_value=proc
            ) as popen,
        ):
            first = self.runner.run_command("echo first")
            second = self.runner.run_command("echo second")

        self.assertIn("Exit code: 0", first)
        self.assertIn("Exit code: 0", second)
        confirm.assert_called_once()
        self.assertEqual(popen.call_count, 2)
        self.assertTrue(self.runner.auto_approve_commands)
        self.assertTrue(self.runner.auto_approve)

    def test_run_command_timeout_terminates_process_group(self) -> None:
        proc = MagicMock()
        proc.pid = 4321
        proc.communicate.side_effect = [
            subprocess.TimeoutExpired("sleep", 1),
            ("", ""),
        ]

        with (
            mock.patch("local_agent.tools.confirm_action", return_value="y"),
            mock.patch("local_agent.tools.subprocess.Popen", return_value=proc),
            mock.patch("local_agent.tools.os.killpg") as killpg,
        ):
            result = self.runner.run_command("sleep 10", timeout=1)

        self.assertIn("timed out after 1s", result)
        killpg.assert_called_once_with(4321, __import__("signal").SIGTERM)
        self.assertEqual(proc.communicate.call_count, 2)

    def test_run_command_timeout_escalates_to_sigkill(self) -> None:
        proc = MagicMock()
        proc.pid = 4321
        proc.communicate.side_effect = [
            subprocess.TimeoutExpired("sleep", 1),
            subprocess.TimeoutExpired("sleep", 2),
            ("", ""),
        ]

        with (
            mock.patch("local_agent.tools.confirm_action", return_value="y"),
            mock.patch("local_agent.tools.subprocess.Popen", return_value=proc),
            mock.patch("local_agent.tools.os.killpg") as killpg,
        ):
            result = self.runner.run_command("sleep 10", timeout=1)

        self.assertIn("timed out after 1s", result)
        self.assertEqual(killpg.call_count, 2)
        self.assertEqual(
            killpg.call_args_list[0].args, (4321, __import__("signal").SIGTERM)
        )
        self.assertEqual(
            killpg.call_args_list[1].args, (4321, __import__("signal").SIGKILL)
        )
        self.assertEqual(proc.communicate.call_count, 3)


class AgentLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "hello.txt").write_text("world\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_trim_history_compacts_old_tools(self) -> None:
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(12):
            msgs.append({"role": "user", "content": f"u{i}"})
            msgs.append(
                {"role": "tool", "tool_name": "read_file", "content": "x" * 1000}
            )
        trimmed = trim_history(msgs, max_messages=10)
        self.assertEqual(trimmed[0]["role"], "system")
        self.assertLessEqual(len(trimmed), 11)
        self.assertIn("compacted", trimmed[2]["content"])

    def test_trim_history_preserves_state_summary_and_handles_corrupt_json(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / ".local_agent"
            state_dir.mkdir(parents=True)
            (state_dir / "state.json").write_text(
                json.dumps({"files": ["local_agent/agent.py", "local_agent/tools.py"]}),
                encoding="utf-8",
            )
            msgs = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "a1"},
            ]
            trimmed = trim_history(msgs, workspace_root=root)
            self.assertIn("[상태 요약 · 최근 수정 파일]", trimmed[0]["content"])
            self.assertIn("local_agent/agent.py", trimmed[0]["content"])

            (state_dir / "state.json").write_text("{broken-json", encoding="utf-8")
            fallback = trim_history(msgs, workspace_root=root)
            self.assertEqual(fallback[0]["content"], "sys")

    def test_trim_history_40_rounds_respects_char_budget(self) -> None:
        from local_agent import agent as agent_mod

        msgs = [{"role": "system", "content": "sys"}]
        for i in range(40):
            msgs.append({"role": "user", "content": f"u{i} " + ("x" * 120)})
            msgs.append({"role": "assistant", "content": f"a{i}"})
            msgs.append({"role": "tool", "content": f"t{i} " + ("z" * 1500)})
        original_first_tool = msgs[3]["content"]

        trimmed = agent_mod.trim_history(msgs, max_messages=36, max_total_chars=6000)
        self.assertLessEqual(len(trimmed), 38)
        total_chars = sum(len(str(m.get("content", ""))) for m in trimmed)
        self.assertLessEqual(total_chars, 6200)
        self.assertEqual(msgs[3]["content"], original_first_tool)

    def test_trim_history_max_total_chars_keeps_state_summary(self) -> None:
        from local_agent import agent as agent_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / ".local_agent"
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "state.json").write_text(
                '{"files": ["local_agent/agent.py", "local_agent/tools.py"]}',
                encoding="utf-8",
            )

            msgs = [{"role": "system", "content": "sys"}]
            for i in range(40):
                msgs.append({"role": "user", "content": f"u{i} " + ("x" * 120)})
                msgs.append({"role": "assistant", "content": f"a{i}"})
                msgs.append({"role": "tool", "content": f"t{i} " + ("z" * 1500)})

            trimmed = agent_mod.trim_history(
                msgs,
                max_messages=36,
                workspace_root=root,
                max_total_chars=6000,
            )
            joined = "\n".join(str(m.get("content", "")) for m in trimmed)
            self.assertIn("[상태 요약 · 최근 수정 파일]", joined)
            self.assertIn("local_agent/agent.py", joined)
            total_chars = sum(len(str(m.get("content", ""))) for m in trimmed)
            self.assertLessEqual(total_chars, 6500)

    def test_agent_records_successful_write_file_automatically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agent = CodingAgent(
                workspace_root=root,
                auto_approve=True,
            )

            fake_responses = [
                {
                    "role": "assistant",
                    "content": "",
                    "thinking": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "write_file",
                                "arguments": {
                                    "path": "notes/integration.txt",
                                    "content": "automatic state recording",
                                },
                            }
                        }
                    ],
                    "stats": {},
                },
                {
                    "role": "assistant",
                    "content": "파일 저장 완료",
                    "thinking": "",
                    "tool_calls": [],
                    "stats": {},
                },
            ]

            with (
                patch.object(agent.client, "supports_think_off", return_value=True),
                patch.object(agent.client, "chat", side_effect=fake_responses),
            ):
                agent.run_turn("notes/integration.txt 파일을 작성해")

            target = root / "notes" / "integration.txt"
            self.assertTrue(target.is_file())
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "automatic state recording",
            )

            state_file = root / ".local_agent" / "state.json"
            self.assertTrue(state_file.is_file())

            state = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertIn("notes/integration.txt", state["files"])
            self.assertIn("write_file:notes/integration.txt", state["done"])

    def test_state_recording_handles_malformed_field_types(self) -> None:
        from local_agent.agent import record_agent_state_change

        malformed_values = [None, "invalid", {"unexpected": "value"}, 123]

        for field in ("files", "done"):
            for malformed in malformed_values:
                with (
                    self.subTest(field=field, malformed=malformed),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    state_dir = root / ".local_agent"
                    state_dir.mkdir()
                    state_file = state_dir / "state.json"

                    data = {"files": [], "done": []}
                    data[field] = malformed
                    state_file.write_text(json.dumps(data), encoding="utf-8")

                    record_agent_state_change(
                        root, "write_file", {"path": "recovered.txt"}, "success"
                    )

                    result = json.loads(state_file.read_text(encoding="utf-8"))
                    self.assertEqual(result["files"], ["recovered.txt"])
                    self.assertEqual(result["done"], ["write_file:recovered.txt"])
                    self.assertFalse(list(state_dir.glob("state.*.tmp")))

    def test_agent_does_not_record_failed_or_declined_changes(self) -> None:
        from local_agent.agent import record_agent_state_change

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rejected_results = [
                "Error: File not found",
                "User declined write_file.",
                "[오류] 수정 실패",
                "[취소됨] 작업 취소",
                "[루프 방지] 반복 호출",
            ]

            for result in rejected_results:
                record_agent_state_change(
                    root,
                    "write_file",
                    {"path": "notes/failed.txt"},
                    result,
                )

            state_file = root / ".local_agent" / "state.json"
            self.assertFalse(state_file.exists())

    def test_agent_stops_after_max_tool_rounds(self) -> None:
        import local_agent.agent as agent_mod

        agent = CodingAgent(workspace_root=self.root, auto_approve=True)
        agent.max_rounds = 1

        fake_response = {
            "role": "assistant",
            "content": "",
            "thinking": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": "hello.txt"},
                    }
                }
            ],
            "stats": {},
        }

        with (
            patch.object(agent.client, "supports_think_off", return_value=True),
            patch.object(agent.client, "chat", return_value=fake_response) as chat_mock,
            patch.object(
                agent.tools, "dispatch", return_value="world\\n"
            ) as dispatch_mock,
            patch.object(agent_mod, "warn") as warn_mock,
        ):
            out = agent.run_turn("hello.txt 읽어줘")

        chat_mock.assert_called_once()
        dispatch_mock.assert_called_once_with("read_file", {"path": "hello.txt"})
        warn_mock.assert_called_once()
        self.assertIn("최대 횟수(1회)", warn_mock.call_args.args[0])
        self.assertEqual(out, "")
        self.assertTrue(
            any(
                message.get("role") == "tool" and message.get("content") == "world\\n"
                for message in agent.messages
            )
        )

    def test_agent_executes_tool_call_then_answers(self) -> None:
        agent = CodingAgent(workspace_root=self.root, auto_approve=True)
        fake_responses = [
            {
                "role": "assistant",
                "content": "",
                "thinking": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "hello.txt"},
                        }
                    }
                ],
                "stats": {},
            },
            {
                "role": "assistant",
                "content": "hello.txt 파일 내용은 world 입니다.",
                "thinking": "",
                "tool_calls": [],
                "stats": {
                    "eval_count": 10,
                    "prompt_eval_count": 20,
                    "eval_duration": 1_000_000_000,
                },
            },
        ]
        with (
            patch.object(agent.client, "supports_think_off", return_value=True),
            patch.object(agent.client, "chat", side_effect=fake_responses),
        ):
            out = agent.run_turn("hello.txt 읽어줘")
        self.assertIn("world", out)

    def test_slash_commands(self) -> None:
        agent = CodingAgent(workspace_root=self.root)
        self.assertFalse(agent.think)
        with patch.object(agent.client, "supports_think_off", return_value=True):
            self.assertTrue(handle_slash_command(agent, "/think"))
            self.assertTrue(agent.think)
            self.assertTrue(handle_slash_command(agent, "/think"))
            self.assertFalse(agent.think)
        self.assertTrue(handle_slash_command(agent, "/ctx 4096"))
        self.assertEqual(agent.num_ctx, 4096)
        self.assertFalse(handle_slash_command(agent, "/exit"))

    def test_cli_defaults_and_think_flag(self) -> None:
        default_args = parse_args([])
        self.assertEqual(default_args.model, "qwen3.5:4b")
        self.assertFalse(default_args.think)

        think_args = parse_args(["--think"])
        self.assertTrue(think_args.think)

    def test_forced_thinking_model_hides_thinking_when_off(self) -> None:
        agent = CodingAgent(workspace_root=self.root, model="qwen3:4b", think=False)
        captured: dict[str, object] = {}

        def fake_chat(**kwargs):
            captured.update(kwargs)
            return {
                "role": "assistant",
                "content": "안녕하세요!",
                "thinking": "internal thought",
                "tool_calls": [],
                "stats": {},
            }

        with (
            patch.object(agent.client, "supports_think_off", return_value=False),
            patch.object(agent.client, "chat", side_effect=fake_chat),
        ):
            out = agent.run_turn("안녕")
        self.assertEqual(out, "안녕하세요!")
        self.assertTrue(captured["think"])
        self.assertIsNone(captured["on_thinking"])

    def test_strip_thinking_tags(self) -> None:
        self.assertEqual(
            strip_thinking_tags("<think>abc</think>\n최종 답변"), "최종 답변"
        )
        self.assertEqual(
            strip_thinking_tags("thought...\n</think>\n결과입니다"), "결과입니다"
        )
        self.assertEqual(strip_thinking_tags("일반 응답"), "일반 응답")


class ExtendedToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.vault = self.root / "vault"
        self.vault.mkdir()
        self.anki_dir = self.root / "anki_staging"
        self.cfg = AgentConfig(
            obsidian_vault=self.vault,
            anki_staging_dir=self.anki_dir,
            anki_connect_url="http://127.0.0.1:19999",
            image_api_url="http://127.0.0.1:19998",
        )
        self.runner = ToolRunner(self.root, auto_approve=True, config=self.cfg)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_all_15_tool_schemas_registered(self) -> None:
        names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        expected = {
            "list_files",
            "search_text",
            "read_file",
            "write_file",
            "edit_file",
            "run_command",
            "read_document",
            "web_search",
            "fetch_url",
            "search_obsidian_notes",
            "save_obsidian_note",
            "create_anki_cards",
            "generate_image",
            "apply_patch",
            "ruff_check",
        }
        self.assertEqual(names, expected)

    def test_explicit_tool_selection_rules(self) -> None:
        prompt = build_system_prompt(self.root, mode="code")

        self.assertIn("explicitly names a tool", prompt)
        self.assertIn("Do not call unrelated tools", prompt)
        self.assertIn("exact file path", prompt)
        self.assertIn("Respect explicit instructions not to call other tools", prompt)

        schemas = {
            item["function"]["name"]: item["function"]["description"]
            for item in TOOL_SCHEMAS
        }
        self.assertIn("without first calling list_files", schemas["read_file"])
        self.assertIn("exact file path", schemas["list_files"])
        self.assertIn("exact path is already known", schemas["search_text"])

    def test_mode_switching_and_cli_flags(self) -> None:
        agent = CodingAgent(workspace_root=self.root, mode="code", config=self.cfg)
        self.assertIn("coding", agent.messages[0]["content"].lower())
        self.assertTrue(handle_slash_command(agent, "/mode med"))
        self.assertEqual(agent.mode, "med")
        self.assertIn("CUBA MED", agent.messages[0]["content"])

        args = parse_args(["--mode", "study", "--check-image"])
        self.assertEqual(args.mode, "study")
        self.assertTrue(args.check_image)

    def test_obsidian_save_and_search(self) -> None:
        saved = self.runner.dispatch(
            "save_obsidian_note",
            {
                "title": "심장 해부학 요약",
                "content": "좌심실은 전신 순환을 담당한다.",
                "folder": "01_Courses/ANAT",
                "tags": ["anat", "heart"],
                "course": "ANAT",
            },
        )
        self.assertIn("Saved Obsidian note", saved)
        found = self.runner.dispatch("search_obsidian_notes", {"query": "좌심실"})
        self.assertIn("심장_해부학_요약.md", found)

        blocked = self.runner.dispatch(
            "search_obsidian_notes", {"query": "x", "folder": "../../etc"}
        )
        self.assertIn("접근 거부", blocked)

    def test_anki_tsv_fallback(self) -> None:
        res = self.runner.dispatch(
            "create_anki_cards",
            {
                "cards": [{"front": "Corazón", "back": "심장 / Heart"}],
                "filename_stem": "cardio_test",
            },
        )
        self.assertIn("saved 1 cards as TSV", res)
        tsv_path = self.anki_dir / "cardio_test_anki.tsv"
        self.assertTrue(tsv_path.is_file())
        self.assertIn("Corazón\t심장 / Heart", tsv_path.read_text(encoding="utf-8"))

    def test_web_parsers_and_url_validation(self) -> None:
        title, body = extract_readable_text(
            "<html><head><title>Med Page</title><script>var x=1;</script></head>"
            "<body><h1>Title</h1><p>Hello world</p></body></html>"
        )
        self.assertEqual(title, "Med Page")
        self.assertIn("Hello world", body)
        self.assertNotIn("var x=1", body)

        sample_ddg = (
            '<div class="result results_links">'
            '<a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fa">Example Title</a>'
            '<a class="result__snippet">Snippet text here</a>'
            "</div>"
        )
        parsed = parse_ddg_html_results(sample_ddg)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["url"], "https://example.org/a")
        self.assertEqual(parsed[0]["title"], "Example Title")

        bad_url = self.runner.dispatch("fetch_url", {"url": "file:///etc/passwd"})
        self.assertIn("http:// or https://", bad_url)

    def test_read_document_pdf_and_image_ocr(self) -> None:
        pdf_file = self.root / "sample.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 dummy")
        img_file = self.root / "slide.png"
        img_file.write_bytes(b"png")

        with (
            patch("local_agent.doc_tools.shutil.which", return_value="/usr/bin/tool"),
            patch(
                "local_agent.doc_tools.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout="Extracted medical lecture text " * 3,
                    stderr="",
                ),
            ),
        ):
            pdf_res = self.runner.dispatch("read_document", {"path": "sample.pdf"})
            self.assertIn("pdftotext", pdf_res)
            self.assertIn("Extracted medical lecture text", pdf_res)

            img_res = self.runner.dispatch("read_document", {"path": "slide.png"})
            self.assertIn("tesseract", img_res)

    def test_generate_image_missing_backend_and_mocked_http_api(self) -> None:
        missing = self.runner.dispatch(
            "generate_image", {"prompt": "anatomical heart diagram"}
        )
        self.assertIn("실행 중인 오프라인 이미지 생성 백엔드가 없습니다", missing)

        fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.read.return_value = json.dumps({"images": [fake_png]}).encode("utf-8")

        media_dir = self.root / "out"
        with (
            patch.dict(os.environ, {"LOCAL_AGENT_MEDIA_DIR": str(media_dir)}),
            patch("local_agent.image_tools._probe_http_api", return_value=True),
            patch("local_agent.image_tools._unload_ollama_model") as mock_unload,
            patch(
                "local_agent.image_tools.urllib.request.urlopen", return_value=mock_resp
            ),
        ):
            res = self.runner.dispatch(
                "generate_image",
                {"prompt": "heart diagram", "output_path": "out/heart.png"},
            )
            self.assertIn("Generated offline image", res)
            self.assertTrue((media_dir / "heart.png").is_file())
            mock_unload.assert_called_once()

    def test_probe_http_api_supports_draw_things_options_endpoint(self) -> None:
        from local_agent.image_tools import _probe_http_api

        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.status = 200
        with patch(
            "local_agent.image_tools.urllib.request.urlopen", return_value=mock_resp
        ) as mock_open:
            self.assertTrue(_probe_http_api("http://127.0.0.1:7860"))
            called_url = mock_open.call_args[0][0].full_url
            self.assertTrue(called_url.endswith("/sdapi/v1/options"))


if __name__ == "__main__":
    unittest.main()
