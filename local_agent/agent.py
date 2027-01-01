"""Agent conversation loop, context trimming, and interactive REPL."""

from __future__ import annotations

import fcntl
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from .client import OllamaClient, OllamaError
from .config import DEFAULT_CONFIG_PATH, AgentConfig
from .image_tools import describe_image_backends
from .modes import IDENTITY_GUARD, VALID_MODES, build_system_prompt, normalize_mode
from .tools import TOOL_SCHEMAS, ToolRunner
from .ui import BOLD, CYAN, DIM, GREEN, error, info, style, success, warn

MAX_TOOL_ROUNDS = int(
    os.getenv("LOCAL_AGENT_MAX_TOOL_ROUNDS", "40")
)  # <= 0 means unlimited
MAX_HISTORY_MESSAGES = int(os.getenv("LOCAL_AGENT_MAX_HISTORY", "36"))
MAX_OLD_TOOL_RESULT_CHARS = 500
MAX_HISTORY_CHARS = int(os.getenv("LOCAL_AGENT_MAX_HISTORY_CHARS", "6000"))


def load_agent_state(work_dir: Path | None = None) -> str:
    """Read compact working state from .local_agent/state.json if present."""
    state_file = (work_dir or Path.cwd()) / ".local_agent" / "state.json"
    if not state_file.exists():
        return ""
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    parts = ["[작업 상태(.local_agent/state.json)]"]
    if data.get("goal"):
        parts.append(f"목표: {data['goal']}")
    if data.get("files"):
        parts.append("파일: " + ", ".join(str(x) for x in data["files"][-10:]))
    if data.get("done"):
        parts.append("완료: " + " | ".join(str(x) for x in data["done"][-6:]))
    if data.get("next"):
        parts.append("다음: " + " | ".join(str(x) for x in data["next"][-5:]))
    return "\n".join(parts)


def record_agent_state_change(
    work_dir: Path | None,
    tool_name: str,
    args: dict[str, Any],
    result: str,
) -> None:
    """Serialize state updates across processes using an exclusive file lock."""
    if tool_name not in {"apply_patch", "edit_file", "write_file"}:
        return
    if result.startswith(
        ("[오류]", "[취소됨]", "[루프 방지]", "Error:", "User declined")
    ):
        return
    if not str(args.get("path", "")).strip():
        return

    base = work_dir or Path.cwd()
    state_dir = base / ".local_agent"
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_file = state_dir / "state.lock"

    with lock_file.open("a", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            _record_agent_state_change_unlocked(work_dir, tool_name, args, result)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _record_agent_state_change_unlocked(
    work_dir: Path | None,
    tool_name: str,
    args: dict[str, Any],
    result: str,
) -> None:
    """Append touched files and compact progress to .local_agent/state.json after mutations."""
    if tool_name not in {"apply_patch", "edit_file", "write_file"}:
        return
    if result.startswith(
        ("[오류]", "[취소됨]", "[루프 방지]", "Error:", "User declined")
    ):
        return
    path = str(args.get("path", "")).strip()
    if not path:
        return
    base = work_dir or Path.cwd()
    state_dir = base / ".local_agent"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / "state.json"
    try:
        data = (
            json.loads(state_file.read_text(encoding="utf-8"))
            if state_file.exists()
            else {}
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        if state_file.exists():
            warn(f"상태 파일이 손상되어 기존 파일을 보존합니다: {state_file}")
            return
        data = {}
    if not isinstance(data, dict):
        warn(f"상태 파일 형식이 올바르지 않아 보존합니다: {state_file}")
        return

    raw_files = data.get("files", [])
    files = (
        [x for x in raw_files if isinstance(x, str)]
        if isinstance(raw_files, list)
        else []
    )
    if path not in files:
        files.append(path)
    data["files"] = files[-20:]

    raw_done = data.get("done", [])
    done = (
        [x for x in raw_done if isinstance(x, str)]
        if isinstance(raw_done, list)
        else []
    )
    entry = f"{tool_name}:{path}"
    if entry not in done:
        done.append(entry)
    data["done"] = done[-15:]

    payload = json.dumps(data, ensure_ascii=False, indent=2) + chr(10)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=state_dir,
            prefix="state.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(payload)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, state_file)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _build_state_summary(workspace_root: Path | None) -> str:
    """Summarize recent file edits from .local_agent/state.json for long sessions."""
    if workspace_root is None:
        return ""
    state_file = workspace_root / ".local_agent" / "state.json"
    if not state_file.is_file():
        return ""
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    raw_entries = data.get("files") or data.get("changes") or data.get("history") or []
    paths: list[str] = []
    if isinstance(raw_entries, dict):
        paths = [str(k) for k in raw_entries][-8:]
    elif isinstance(raw_entries, list):
        for item in reversed(raw_entries):
            if isinstance(item, str) and item not in paths:
                paths.append(item)
            elif isinstance(item, dict):
                path_val = item.get("path") or item.get("file")
                if path_val and str(path_val) not in paths:
                    paths.append(str(path_val))
            if len(paths) >= 8:
                break
        paths.reverse()
    if not paths:
        return ""
    return "[상태 요약 · 최근 수정 파일] " + ", ".join(paths)


def trim_history(
    messages: list[dict[str, Any]],
    max_messages: int = MAX_HISTORY_MESSAGES,
    workspace_root: Path | None = None,
    keep_recent_tools: int = 6,
    max_total_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, Any]]:
    """Keep system prompt + recent messages, and compact older tool outputs to save 8GB RAM."""
    if not messages:
        return messages

    system = messages[0]
    rest = messages[1:]
    if len(rest) > max_messages:
        rest = rest[-max_messages:]
        # Avoid starting trimmed history with an orphan tool response.
        while rest and rest[0].get("role") == "tool":
            rest = rest[1:]

    compacted: list[dict[str, Any]] = [system]
    keep_verbatim_from = max(0, len(rest) - keep_recent_tools)
    for idx, msg in enumerate(rest):
        if idx < keep_verbatim_from and msg.get("role") == "tool":
            content = msg.get("content", "")
            if len(content) > MAX_OLD_TOOL_RESULT_CHARS:
                msg = {
                    **msg,
                    "content": content[:MAX_OLD_TOOL_RESULT_CHARS]
                    + "\n... [earlier tool output compacted]",
                }
        compacted.append(msg)

    summary = _build_state_summary(workspace_root)
    if summary and compacted:
        head = dict(compacted[0])
        if head.get("role") == "system" and "[상태 요약 · 최근 수정 파일]" not in str(
            head.get("content", "")
        ):
            head["content"] = f"{head.get('content', '')}\n{summary}".strip()
            compacted = [head, *compacted[1:]]
    total_chars = sum(len(str(m.get("content", ""))) for m in compacted)
    if max_total_chars > 0 and total_chars > max_total_chars:
        for i, msg in enumerate(compacted):
            if total_chars <= max_total_chars:
                break
            if i == 0 or msg.get("role") != "tool":
                continue
            content = str(msg.get("content", ""))
            if len(content) > 160:
                reduced = (
                    content[:160] + "\n... [tool output trimmed for context budget]"
                )
                copied = dict(msg)
                copied["content"] = reduced
                compacted[i] = copied
                total_chars -= len(content) - len(reduced)
    return compacted


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class CodingAgent:
    """Stateful coding agent coordinating Ollama chat and local tools."""

    def __init__(
        self,
        workspace_root: Path,
        model: str = "qwen3.5:4b",
        num_ctx: int = 8192,
        think: bool = False,
        auto_approve: bool = False,
        base_url: str = "http://127.0.0.1:11434",
        mode: str = "code",
        config: AgentConfig | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.model = model
        self.num_ctx = num_ctx
        self.think = think
        self.mode = normalize_mode(mode)
        self.config = config or AgentConfig.load()
        self.client = OllamaClient(base_url=base_url)
        self.tools = ToolRunner(
            self.workspace_root,
            auto_approve=auto_approve,
            config=self.config,
            ollama_base_url=base_url,
            ollama_model=model,
        )
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"{IDENTITY_GUARD}\n"
                + build_system_prompt(
                    self.workspace_root,
                    mode=self.mode,
                    vault_dir=self.config.obsidian_vault,
                ),
            }
        ]

    def set_mode(self, mode: str) -> str:
        self.mode = normalize_mode(mode)
        prompt = f"{IDENTITY_GUARD}\n" + build_system_prompt(
            self.workspace_root,
            mode=self.mode,
            vault_dir=self.config.obsidian_vault,
        )
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = {"role": "system", "content": prompt}
        else:
            self.messages.insert(0, {"role": "system", "content": prompt})
        return self.mode

    def reset(self) -> None:
        self.messages = [
            {
                "role": "system",
                "content": f"{IDENTITY_GUARD}\n"
                + build_system_prompt(
                    self.workspace_root,
                    mode=self.mode,
                    vault_dir=self.config.obsidian_vault,
                ),
            }
        ]

    def run_turn(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        self.messages = trim_history(self.messages, workspace_root=self.workspace_root)

        final_text = ""
        api_think = self.think
        if not self.think and not self.client.supports_think_off(self.model):
            # Models like qwen3:4b force thinking on; keep api_think=True so thinking
            # stays separated in `message.thinking` instead of leaking into `content`.
            api_think = True

        state_ctx = load_agent_state(getattr(self.tools, "work_dir", None))
        if state_ctx:
            self.messages.append({"role": "system", "content": state_ctx})
        eff_rounds = getattr(self, "max_rounds", MAX_TOOL_ROUNDS)
        round_iter = itertools.count() if eff_rounds <= 0 else range(eff_rounds)
        last_sig: tuple[str, str] | None = None
        repeat_count = 0
        for round_idx in round_iter:
            thinking_started = False
            content_started = False

            def on_thinking(chunk: str) -> None:
                nonlocal thinking_started
                if not thinking_started:
                    sys.stdout.write(style("\n[생각 중] ", DIM))
                    thinking_started = True
                sys.stdout.write(style(chunk, DIM))
                sys.stdout.flush()

            def on_token(chunk: str) -> None:
                nonlocal content_started
                if thinking_started and not content_started:  # noqa: B023
                    sys.stdout.write("\n\n")
                elif not content_started:
                    sys.stdout.write("\n")
                content_started = True
                sys.stdout.write(chunk)
                sys.stdout.flush()

            response = self.client.chat(
                model=self.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                num_ctx=self.num_ctx,
                think=api_think,
                on_token=on_token,
                on_thinking=on_thinking if self.think else None,
            )

            if thinking_started or content_started:
                sys.stdout.write("\n")
                sys.stdout.flush()

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response["content"],
            }
            tool_calls = response.get("tool_calls") or []
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            self.messages.append(assistant_msg)

            if not tool_calls:
                final_text = response["content"]
                stats = response.get("stats") or {}
                if stats.get("eval_count") and stats.get("eval_duration"):
                    tok_s = stats["eval_count"] / (stats["eval_duration"] / 1e9)
                    print(
                        style(
                            f"[완료 · prompt={stats.get('prompt_eval_count', 0)} tok, "
                            f"output={stats['eval_count']} tok, {tok_s:.1f} tok/s]",
                            DIM,
                        )
                    )
                break

            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name", "")
                args = _parse_tool_args(fn.get("arguments"))
                arg_preview = ", ".join(f"{k}={repr(v)[:40]}" for k, v in args.items())
                print(style(f"\n-> 도구 실행: {name}({arg_preview})", CYAN))
                sig = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                if sig == last_sig:
                    repeat_count += 1
                else:
                    last_sig = sig
                    repeat_count = 1

                if repeat_count >= 3:
                    result = (
                        f"[루프 방지] '{name}'을(를) 동일 인자로 3회 연속 호출했습니다. "
                        "인자를 바꾸거나 이미 확보한 결과로 다음 단계를 진행하세요."
                    )
                else:
                    result = self.tools.dispatch(name, args)
                    record_agent_state_change(self.workspace_root, name, args, result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": result,
                    }
                )
            self.messages = trim_history(
                self.messages, workspace_root=self.workspace_root
            )

            if eff_rounds > 0 and round_idx == eff_rounds - 1:
                warn(
                    f"\n도구 호출 최대 횟수({eff_rounds}회)에 도달해 현재 턴을 마칩니다."
                )

        return final_text


def print_help() -> None:
    print(
        style(
            "\n사용 가능한 명령어:\n"
            "  /help           도움말 보기\n"
            "  /mode [이름]    모드 확인/변경 (code, general, med, study)\n"
            "  /tools          사용 가능한 내장 도구 목록\n"
            "  /image-setup    오프라인 이미지 생성 백엔드 상태 및 설정 안내\n"
            "  /config [init]  현재 경로/설정 보기 (init: 기본 설정 파일 생성)\n"
            "  /models         설치된 로컬 Ollama 모델 목록\n"
            "  /model <이름>   모델 변경 (예: /model qwen3.5:4b)\n"
            "  /think          생각 모드(Thinking) 켜기/끄기\n"
            "  /ctx <숫자>     컨텍스트 길이 변경 (기본 8192)\n"
            "  /auto           명령/수정 자동 승인 켜기/끄기\n  /rounds [숫자]  최대 도구 라운드 확인/변경 (0=무제한)\n"
            "  /clear          대화 기록 초기화\n"
            "  /exit           종료\n",
            CYAN,
        )
    )


def handle_slash_command(agent: CodingAgent, line: str) -> bool:
    """Handle slash commands. Returns False if REPL should exit."""
    parts = line.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q"):
        return False
    if cmd == "/help":
        print_help()
    elif cmd == "/clear":
        agent.reset()
        success("대화 기록을 초기화했습니다.")
    elif cmd == "/think":
        agent.think = not agent.think
        success(f"Thinking 모드: {'ON' if agent.think else 'OFF'}")
        if not agent.think and not agent.client.supports_think_off(agent.model):
            warn(
                f"참고: '{agent.model}' 모델은 생각 끄기를 지원하지 않아 화면 출력만 숨깁니다. "
                "완전 해제는 '/model qwen3.5:4b' 를 사용해 주세요."
            )
    elif cmd == "/rounds":
        if len(parts) < 2:
            info(f"현재 최대 도구 라운드: {agent.max_rounds} (0=무제한)")
        else:
            try:
                agent.max_rounds = int(parts[1].strip())
                success(f"최대 도구 라운드 변경됨: {agent.max_rounds}")
            except ValueError:
                warn("사용법: /rounds 40 (0이면 무제한)")
    elif cmd == "/auto":
        agent.tools.auto_approve = not agent.tools.auto_approve
        success(f"자동 승인 모드: {'ON' if agent.tools.auto_approve else 'OFF'}")
    elif cmd == "/ctx":
        if not arg.isdigit():
            warn("사용법: /ctx 8192")
        else:
            agent.num_ctx = max(2048, int(arg))
            success(f"컨텍스트 길이(num_ctx): {agent.num_ctx}")
    elif cmd == "/models":
        try:
            models = agent.client.list_models()
            info("\n설치된 로컬 모델:")
            for m in models:
                size_gb = m.get("size", 0) / (1024**3)
                marker = " *" if m.get("name") == agent.model else ""
                print(f"  - {m.get('name')} ({size_gb:.1f} GB){marker}")
        except OllamaError as exc:
            error(str(exc))
    elif cmd == "/model":
        if not arg:
            info(f"현재 모델: {agent.model}")
        else:
            agent.model = arg
            agent.tools.ollama_model = arg
            success(f"모델 변경됨: {agent.model}")
    elif cmd == "/mode":
        if not arg:
            info(f"\n현재 모드: {agent.mode}")
            for name, desc in VALID_MODES.items():
                marker = " *" if name == agent.mode else ""
                print(f"  - {name}: {desc}{marker}")
        else:
            try:
                new_mode = agent.set_mode(arg)
                success(f"모드 변경됨: {new_mode} ({VALID_MODES[new_mode]})")
            except ValueError as exc:
                warn(str(exc))
    elif cmd == "/tools":
        info(f"\n사용 가능한 도구 ({len(TOOL_SCHEMAS)}개):")
        for schema in TOOL_SCHEMAS:
            fn = schema.get("function") or {}
            print(f"  - {fn.get('name')}: {fn.get('description')}")
    elif cmd == "/image-setup":
        info("\n" + describe_image_backends(agent.config))
    elif cmd == "/config":
        if arg.lower() == "init":
            saved = agent.config.save()
            success(f"설정 파일 생성됨: {saved}")
        else:
            info(
                f"\n현재 설정 (파일: {DEFAULT_CONFIG_PATH}):\n"
                f"  - Obsidian Vault: {agent.config.obsidian_vault}\n"
                f"  - Anki Staging:   {agent.config.anki_staging_dir}\n"
                f"  - AnkiConnect:    {agent.config.anki_connect_url} (deck={agent.config.anki_default_deck})\n"
                f"  - Image API URL:  {agent.config.image_api_url}\n"
                f"  - SD CLI / Model: {agent.config.sd_bin or '(미지정)'} / {agent.config.sd_model or '(미지정)'}\n"
                "  ('/config init' 입력 시 위 기본값으로 config.json 생성)"
            )
    else:
        warn(f"알 수 없는 명령어입니다: {cmd} (/help 로 확인하세요)")
    return True


LocalAgent = CodingAgent


def run_repl(agent: CodingAgent) -> int:
    try:
        import readline  # noqa: F401
    except ImportError:
        pass

    print(
        style("\n=== Local AI Agent (Offline Ollama + Modular Tools) ===", BOLD, GREEN)
    )
    print(
        style(
            f"작업 폴더: {agent.workspace_root}\n"
            f"모드: {agent.mode} | 모델: {agent.model} | num_ctx={agent.num_ctx} | think={'ON' if agent.think else 'OFF'}\n"
            "도움말: /help | 도구: /tools | 종료: /exit",
            DIM,
        )
    )

    try:
        models = agent.client.list_models()
        names = {m.get("name") for m in models}
        if agent.model not in names and f"{agent.model}:latest" not in names:
            warn(
                f"주의: '{agent.model}' 모델이 로컬 목록에 없습니다. (/models 로 확인)"
            )
    except OllamaError as exc:
        warn(str(exc))

    while True:
        try:
            user_input = input(style("\nYou> ", BOLD, GREEN)).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            return 0

        if not user_input:
            continue
        if user_input.startswith("/"):
            if not handle_slash_command(agent, user_input):
                print("종료합니다.")
                return 0
            continue

        try:
            agent.run_turn(user_input)
        except OllamaError as exc:
            error(f"\n[오류] {exc}")
        except KeyboardInterrupt:
            warn("\n응답 생성을 중단했습니다.")
