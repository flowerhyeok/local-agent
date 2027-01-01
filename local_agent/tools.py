"""Workspace-scoped coding tools designed for small local models and 8GB RAM."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .doc_tools import read_document_file
from .image_tools import generate_offline_image
from .study_tools import collect_anki_evidences as collect_anki_evidences_impl
from .study_tools import create_anki_cards as create_anki_cards_impl
from .study_tools import save_obsidian_note as save_obsidian_note_impl
from .study_tools import search_obsidian_notes as search_obsidian_notes_impl
from .ui import DIM, confirm_action, error, info, print_diff, style
from .web_tools import fetch_url_text, search_web_ddg


def _coerce_int_arg(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
}

MAX_READ_LINES = 150
MAX_LIST_ENTRIES = 120
MAX_SEARCH_MATCHES = 40
MAX_CMD_OUTPUT_CHARS = 4000


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "파일 내 정확한 old_text 앵커 블록만 new_text로 부분 수정합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "작업 폴더 기준 상대 경로",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "기존 파일에서 고유하게 매칭되는 원본 블록",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "대체할 새 코드 블록",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories only when the user asks to discover or list files, or when the target path is unknown. Do not call this before read_file when the user provides an exact file path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path (default '.').",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum directory depth (default 3).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search file contents for a text or regex pattern when the user requests a content search or when searching is necessary to identify a target. Do not use for reading a file whose exact path is already known.",
            "parameters": {
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Text or regex pattern to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative file or directory path (default '.').",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the specified file directly. When the user provides an exact file path, call this tool without first calling list_files or search_text. Reads at most 150 lines per call and reports the total file line count.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (default 1).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based inclusive end line (default start_line + 119).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a new file or overwrite an existing file with full content.",
            "parameters": {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet in an existing file with replacement text.",
            "parameters": {
                "type": "object",
                "required": ["path", "target", "replacement"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Exact existing text to replace (must match uniquely).",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "New text to replace target with.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace directory (tests, builds, git, etc.).",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (default 30).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "Read text from a PDF (with OCR fallback) or image file via offline OCR.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to a .pdf or image file.",
                    },
                    "start_page": {
                        "type": "integer",
                        "description": "1-based start page for PDFs (default 1).",
                    },
                    "end_page": {
                        "type": "integer",
                        "description": "1-based inclusive end page for PDFs (max 10 pages/call).",
                    },
                    "lang": {
                        "type": "string",
                        "description": "OCR languages, e.g. 'ko,en,es'.",
                    },
                    "force_ocr": {
                        "type": "boolean",
                        "description": "Force OCR even if PDF has embedded text.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web when online and return titles, URLs, and snippets.",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results (1-8, default 5).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch an http/https webpage and extract readable text when online.",
            "parameters": {
                "type": "object",
                "required": ["url"],
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full http:// or https:// URL.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Max characters to return (default 6000).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_obsidian_notes",
            "description": "Search markdown notes inside the configured Obsidian vault.",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keyword or regex to search inside Obsidian notes.",
                    },
                    "folder": {
                        "type": "string",
                        "description": "Optional subfolder inside the vault (e.g. '01_Courses').",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_obsidian_note",
            "description": "Save a structured markdown note into the configured Obsidian vault.",
            "parameters": {
                "type": "object",
                "required": ["title", "content"],
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Note title (used as heading and filename).",
                    },
                    "content": {
                        "type": "string",
                        "description": "Markdown body content.",
                    },
                    "folder": {
                        "type": "string",
                        "description": "Vault subfolder (default '00_Inbox').",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional YAML tags.",
                    },
                    "course": {
                        "type": "string",
                        "description": "Optional course code (e.g. 'ANAT').",
                    },
                    "lang": {
                        "type": "string",
                        "description": "Language tag (default 'ko').",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_anki_cards",
            "description": "Add Basic Q/A flashcards to AnkiConnect or save a TSV fallback file.",
            "parameters": {
                "type": "object",
                "required": ["cards"],
                "properties": {
                    "cards": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["front", "back"],
                            "properties": {
                                "front": {"type": "string"},
                                "back": {"type": "string"},
                            },
                        },
                        "description": "List of {front, back} flashcard objects.",
                    },
                    "deck": {
                        "type": "string",
                        "description": "Target Anki deck (default 'Staging::미검수').",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional Anki tags.",
                    },
                    "filename_stem": {
                        "type": "string",
                        "description": "Filename stem if saved as TSV fallback.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image offline using local sd-cli or Draw Things / A1111 API.",
            "parameters": {
                "type": "object",
                "required": ["prompt"],
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Image generation prompt (English usually works best).",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "Optional negative prompt.",
                    },
                    "output_path": {
                        "type": "string",
                        "description": "Optional relative PNG path inside workspace.",
                    },
                    "width": {
                        "type": "integer",
                        "description": "Image width in pixels (256-1024, default 512).",
                    },
                    "height": {
                        "type": "integer",
                        "description": "Image height in pixels (256-1024, default 512).",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Sampling steps (1-50, default 20).",
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Random seed (-1 for random).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ruff_check",
            "description": "Run read-only ruff lint check on a workspace path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative workspace path to check (default: '.').",
                    }
                },
                "required": [],
            },
        },
    },
]


def _truncate_text(text: str, max_chars: int = MAX_CMD_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{text[-tail:]}"


def _format_search_matches(lines: list[str], limit: int = 80) -> str:
    if not lines:
        return "(일치 항목 없음)"
    clipped = lines[:limit]
    out = "\n".join(clipped)
    if len(lines) > limit:
        out += f"\n... ({len(lines) - limit}줄 생략)"
    return out


def _run_rg_search(pattern: str, root: Path, target: Path) -> str | None:
    rg = shutil.which("rg")
    if not rg:
        return None
    rel_target = "." if target == root else str(target.relative_to(root))
    try:
        proc = subprocess.run(
            [
                rg,
                "-n",
                "--no-heading",
                "--smart-case",
                "--max-count",
                "200",
                pattern,
                rel_target,
            ],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return _format_search_matches(lines)
    if proc.returncode == 1:
        return "(일치 항목 없음)"
    return None


def _run_git_grep_search(pattern: str, root: Path, target: Path) -> str | None:
    git = shutil.which("git")
    if not git or not (root / ".git").exists():
        return None
    rel_target = "." if target == root else str(target.relative_to(root))
    try:
        proc = subprocess.run(
            [git, "grep", "-n", "-I", "--", pattern, rel_target],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode == 0:
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return _format_search_matches(lines)
    if proc.returncode == 1:
        return "(일치 항목 없음)"
    return None


def _classify_shell_command(command: str) -> tuple[str, str]:
    """Conservative shell-command risk classification; not a sandbox."""
    text = command.strip()
    if not text:
        return "HIGH", "빈 명령"

    # Search the entire command string, including commands after ;, && and pipes.
    critical_patterns = (
        r"\b(?:mkfs(?:\.\w+)?|newfs(?:_\w+)?)\b",
        r"\bdiskutil\s+(?:eraseDisk|partitionDisk)\b",
        r"\bdd\b(?=[\s\S]*?\bof\s*=\s*/dev/)",
        (
            r"\brm\b(?=[^\n]*?(?:-[a-zA-Z]*r[a-zA-Z]*|--recursive))"
            r"(?=[^\n]*?(?:\s/|\s~(?:/|\s|$)|\s\$HOME(?:/|\s|$)))"
        ),
        (
            r"\b(?:rm|mv|cp|chmod|chown|install|tee)\b"
            r"[\s\S]*?/(?:System|etc|bin|sbin|usr/(?:bin|sbin|lib))(?:/|\b)"
        ),
    )
    for pattern in critical_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return "HIGH", "디스크 초기화·루트 삭제·시스템 경로 변경 가능성"

    medium_patterns = (
        (r"\bsudo\b", "관리자 권한 사용"),
        (r"\b(?:rm|mv|chmod|chown)\b", "파일 삭제·이동·권한 변경"),
        (r"\b(?:launchctl|defaults\s+write)\b", "시스템 또는 사용자 설정 변경"),
        (r"\b(?:eval|exec)\b", "동적 셸 실행"),
        (r"\b(?:bash|sh|zsh)\s+-c\b", "중첩 셸 실행"),
        (r"\b(?:base64|osascript)\b", "인코딩 또는 스크립트 실행"),
        (r"\bcurl\b[\s\S]*?\|\s*(?:sh|bash|zsh)\b", "다운로드한 스크립트 실행"),
        (r"[;&|<>]", "셸 연결·파이프·리다이렉션"),
        (r"`|\$\(", "명령 치환"),
        (r"\n", "여러 줄 명령"),
    )
    reasons = [
        reason
        for pattern, reason in medium_patterns
        if re.search(pattern, text, re.IGNORECASE)
    ]
    if reasons:
        return "MEDIUM", ", ".join(dict.fromkeys(reasons))

    return "LOW", "일반 명령"


class ToolRunner:
    """Executes tool calls safely inside a workspace root."""

    def __init__(
        self,
        workspace_root: Path,
        auto_approve: bool = False,
        config: AgentConfig | None = None,
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_model: str = "",
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.auto_approve = auto_approve
        # Shell commands require their own explicit approval, even with --yes.
        self.auto_approve_commands = False
        self.config = config or AgentConfig.load()
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model

    def _resolve_path(self, rel_path: str) -> Path:
        raw = Path(rel_path or ".")
        candidate = (raw if raw.is_absolute() else self.workspace_root / raw).resolve()
        try:
            candidate.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError(
                f"접근 거부: '{rel_path}' 는 작업 폴더({self.workspace_root}) 바깥에 있습니다."
            ) from exc
        return candidate

    def _rel_str(self, path: Path) -> str:
        rel = path.relative_to(self.workspace_root)
        return "." if str(rel) == "" else str(rel)

    def _approve(self, description: str) -> bool:
        if self.auto_approve:
            return True
        choice = confirm_action(description)
        if choice == "a":
            self.auto_approve = True
            return True
        return choice == "y"

    def _approve_command(self, description: str, force_prompt: bool = False) -> bool:
        """Approve commands; elevated-risk commands always require confirmation."""
        if self.auto_approve_commands and not force_prompt:
            return True
        choice = confirm_action(description)
        if choice == "a":
            if not force_prompt:
                self.auto_approve_commands = True
            return True
        return choice == "y"

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "apply_patch":
            return self.apply_patch(
                str(arguments.get("path", "")),
                str(arguments.get("old_text", "")),
                str(arguments.get("new_text", "")),
            )
        handlers = {
            "list_files": self.list_files,
            "search_text": self.search_text,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "run_command": self.run_command,
            "read_document": self.read_document,
            "web_search": self.web_search,
            "fetch_url": self.fetch_url,
            "search_obsidian_notes": self.search_obsidian_notes,
            "save_obsidian_note": self.save_obsidian_note,
            "create_anki_cards": self.create_anki_cards,
            "generate_image": self.generate_image,
            "ruff_check": self.ruff_check,
        }
        handler = handlers.get(name)
        if handler is None:
            return f"Error: Unknown tool '{name}'."
        try:
            return handler(**arguments)
        except TypeError as exc:
            return f"Error: Invalid arguments for '{name}': {exc}"
        except Exception as exc:  # noqa: BLE001
            return f"Error: {exc}"

    def list_files(self, path: str = ".", max_depth: int = 3) -> str:
        target = self._resolve_path(path)
        if not target.exists():
            return f"Error: Path not found: {path}"
        if target.is_file():
            return self._rel_str(target)

        entries: list[str] = []
        base_depth = len(target.parts)
        for root, dirs, files in os.walk(target):
            root_path = Path(root)
            depth = len(root_path.parts) - base_depth
            dirs[:] = sorted(
                d for d in dirs if d not in IGNORE_DIRS and not d.startswith(".")
            )
            if depth >= max_depth:
                dirs[:] = []

            for d in dirs:
                entries.append(self._rel_str(root_path / d) + "/")
                if len(entries) >= MAX_LIST_ENTRIES:
                    break
            if len(entries) >= MAX_LIST_ENTRIES:
                break

            for f in sorted(files):
                if f == ".DS_Store":
                    continue
                entries.append(self._rel_str(root_path / f))
                if len(entries) >= MAX_LIST_ENTRIES:
                    break
            if len(entries) >= MAX_LIST_ENTRIES:
                break

        if not entries:
            return "(empty directory)"
        suffix = (
            f"\n... (capped at {MAX_LIST_ENTRIES} entries)"
            if len(entries) >= MAX_LIST_ENTRIES
            else ""
        )
        return "\n".join(entries) + suffix

    def search_text(self, pattern: str, path: str = ".") -> str:
        target = self._resolve_path(path)
        if not target.exists():
            return f"오류: 경로가 존재하지 않습니다: {path}"
        rg_out = _run_rg_search(pattern, self.workspace_root, target)
        if rg_out is not None:
            return rg_out
        git_out = _run_git_grep_search(pattern, self.workspace_root, target)
        if git_out is not None:
            return git_out
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return f"오류: 잘못된 정규식: {exc}"
        matches: list[str] = []
        files = (
            [target]
            if target.is_file()
            else sorted(p for p in target.rglob("*") if p.is_file())
        )
        for file_path in files:
            rel = str(file_path.relative_to(self.workspace_root))
            if rel.startswith((".git/", ".local_agent/", "__pycache__/")):
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for lineno, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}:{line.strip()}")
                    if len(matches) >= 80:
                        return _format_search_matches(matches)
        return _format_search_matches(matches)

    def read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None
    ) -> str:
        target = self._resolve_path(path)
        if not target.exists() or not target.is_file():
            return f"Error: File not found: {path}"

        try:
            start = max(1, int(start_line))
            requested_end = start + 119 if end_line is None else int(end_line)
        except (TypeError, ValueError):
            return "Error: start_line and end_line must be integers."

        if requested_end < start:
            return (
                f"Error: end_line ({requested_end}) "
                f"cannot be less than start_line ({start})."
            )

        end = min(requested_end, start + MAX_READ_LINES - 1)

        selected: list[str] = []
        total = 0

        try:
            with target.open("r", encoding="utf-8") as stream:
                for total, line in enumerate(stream, start=1):
                    if start <= total <= end:
                        selected.append(line.rstrip("\r\n"))
        except UnicodeDecodeError:
            return f"Error: '{path}' is a binary file and cannot be read as UTF-8 text."
        except OSError as exc:
            return f"Error reading '{path}': {exc}"

        if total == 0:
            return f"{self._rel_str(target)} (empty file)"

        if start > total:
            return f"Error: start_line {start} exceeds total lines ({total})."

        actual_end = min(end, total)
        body = "\n".join(
            f"L{idx}: {line}" for idx, line in enumerate(selected, start=start)
        )
        header = (
            f"File: {self._rel_str(target)} (lines {start}-{actual_end} of {total})"
        )
        return f"{header}\n{body}"

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve_path(path)
        rel = self._rel_str(target) if target.exists() else path
        old_text = ""
        if target.exists():
            if target.is_dir():
                return f"Error: '{path}' is a directory."
            old_text = target.read_text(encoding="utf-8", errors="replace")

        info(f"\n[파일 쓰기 제안] {rel}")
        print_diff(old_text, content, rel)
        if not self._approve(f"'{rel}' 파일을 저장할까요?"):
            return "User declined write_file."

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {rel} ({len(content.splitlines())} lines)."

    def apply_patch(self, path: str, old_text: str, new_text: str) -> str:
        """Replace an exact anchor block inside work_dir (safer than full rewrite)."""
        root = getattr(
            self,
            "workspace_root",
            getattr(self, "work_dir", getattr(self, "root", Path("."))),
        )
        target = (Path(root) / path).resolve()
        root_resolved = Path(root).resolve()
        if root_resolved not in target.parents and target != root_resolved:
            return f"[오류] 작업 폴더 밖 경로는 수정할 수 없습니다: {path}"
        if not target.exists() or not target.is_file():
            return f"[오류] 파일이 존재하지 않습니다: {path}"
        if not old_text:
            return "[오류] old_text는 비워둘 수 없습니다."

        content = target.read_text(encoding="utf-8", errors="replace")
        count = content.count(old_text)
        if count == 0:
            return f"[오류] {path}에서 old_text 앵커를 찾지 못했습니다."
        if count > 1:
            return f"[오류] {path}에서 old_text가 {count}곳에 중복 매칭됩니다. 주변 줄을 더 포함하세요."

        if not self._approve(f"apply_patch {path} (1곳 교체)"):
            return f"[취소됨] {path} 패치가 승인되지 않았습니다."

        target.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
        return f"[apply_patch 완료] {path} 수정됨"

    def edit_file(self, path: str, target: str, replacement: str) -> str:
        file_path = self._resolve_path(path)
        if not file_path.exists() or not file_path.is_file():
            return f"Error: File not found: {path}"

        rel = self._rel_str(file_path)
        old_text = file_path.read_text(encoding="utf-8")
        count = old_text.count(target)
        if count == 0:
            return (
                f"Error: Target snippet not found in '{rel}'. "
                "Call read_file first to inspect the exact lines before editing."
            )
        if count > 1:
            return (
                f"Error: Target snippet matched {count} times in '{rel}'. "
                "Include a few surrounding lines so the target is unique."
            )

        new_text = old_text.replace(target, replacement, 1)
        info(f"\n[파일 수정 제안] {rel}")
        print_diff(old_text, new_text, rel)
        if not self._approve(f"'{rel}' 수정을 적용할까요?"):
            return "User declined edit_file."

        file_path.write_text(new_text, encoding="utf-8")
        return f"Successfully edited {rel}."

    def ruff_check(self, path: str = ".") -> str:
        target = self._resolve_path(path)
        if not target.exists():
            return f"Error: Path not found: {path}"
        rel_target = "." if target == self.workspace_root else self._rel_str(target)

        ruff_bin = shutil.which("ruff")
        cmd = (
            [ruff_bin, "check", rel_target]
            if ruff_bin
            else [sys.executable, "-m", "ruff", "check", rel_target]
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.workspace_root,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return f"Error: ruff check failed to start: {exc}"

        output = (proc.stdout or proc.stderr or "").strip()
        if len(output) > 4000:
            output = output[:4000] + "\n... (truncated)"
        if proc.returncode == 0:
            return output or "All checks passed!"
        return f"ruff check exit {proc.returncode}:\n{output}"

    def run_command(self, command: str, timeout: int = 30) -> str:
        risk, reason = _classify_shell_command(command)
        info(f"\\n[명령 실행 제안] [{risk}] {reason}")
        info(f"$ {command}")

        if risk == "HIGH":
            return f"Blocked run_command: HIGH risk ({reason})."

        force_prompt = risk == "MEDIUM"
        prompt = (
            f"[{risk}] {reason}. 이 명령을 이번 한 번 실행할까요?"
            if force_prompt
            else "이 터미널 명령을 실행할까요?"
        )
        if not self._approve_command(prompt, force_prompt=force_prompt):
            return "User declined run_command."

        effective_timeout = max(1, min(int(timeout), 300))

        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                cwd=self.workspace_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=(os.name == "posix"),
            )
            stdout, stderr = proc.communicate(timeout=effective_timeout)

        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

                try:
                    proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.communicate()
            else:
                proc.kill()
                proc.communicate()

            return f"Error: Command timed out after {effective_timeout}s."

        output_parts: list[str] = [f"Exit code: {proc.returncode}"]
        if stdout and stdout.strip():
            output_parts.append(f"STDOUT:\\n{_truncate_text(stdout.strip())}")
        if stderr and stderr.strip():
            output_parts.append(f"STDERR:\\n{_truncate_text(stderr.strip())}")

        rendered = "\\n".join(output_parts)
        if proc.returncode == 0:
            print(style("  -> 완료 (exit 0)", DIM))
        else:
            error(f"  -> 실패 (exit {proc.returncode})")
        return rendered

    def read_document(
        self,
        path: str,
        start_page: int = 1,
        end_page: int | None = None,
        lang: str = "ko,en,es",
        force_ocr: bool = False,
    ) -> str:
        return read_document_file(
            self._resolve_path,
            self._rel_str,
            path=path,
            start_page=start_page,
            end_page=end_page,
            lang=lang,
            force_ocr=force_ocr,
        )

    def web_search(self, query: str, max_results: int = 5) -> str:
        return search_web_ddg(query=query, max_results=max_results)

    def fetch_url(self, url: str, max_chars: int = 6000) -> str:
        return fetch_url_text(url=url, max_chars=max_chars)

    def search_obsidian_notes(self, query: str, folder: str = "") -> str:
        vault = getattr(self.config, "obsidian_vault", None)
        if vault:
            try:
                from local_agent.offline_search import (
                    OfflineNoteIndex,
                    index_db_path_for_vault,
                )

                vault_path = Path(vault)
                db_path = index_db_path_for_vault(vault_path)
                index = OfflineNoteIndex(db_path)
                index.sync_vault(vault_path)
                hits = index.search(query, limit=8)
                prefix = folder.strip().strip("/")
                if prefix:
                    hits = [
                        h
                        for h in hits
                        if h.source == prefix or h.source.startswith(f"{prefix}/")
                    ]
                if hits:
                    lines = [f"[FTS5] '{query}' 검색 결과 ({len(hits)}건):"]
                    for h in hits:
                        lines.append(f"- {h.source} ({h.locator}): {h.excerpt}")
                    return "\n".join(lines)
            except Exception:  # noqa: BLE001
                pass
        return search_obsidian_notes_impl(self.config, query=query, folder=folder)

    def save_obsidian_note(
        self,
        title: str,
        content: str,
        folder: str = "00_Inbox",
        tags: list[str] | None = None,
        course: str = "",
        lang: str = "ko",
        status: str = "needs_review",
    ) -> str:
        return save_obsidian_note_impl(
            self.config,
            self._approve,
            title=title,
            content=content,
            folder=folder,
            tags=tags,
            course=course,
            lang=lang,
            status=status,
        )

    def create_anki_cards(
        self,
        cards: list[dict[str, Any]],
        deck: str = "",
        tags: list[str] | None = None,
        filename_stem: str = "",
    ) -> str:
        evidences = collect_anki_evidences_impl(self.config, cards)
        return create_anki_cards_impl(
            self.config,
            self._approve,
            cards=cards,
            deck=deck,
            tags=tags,
            filename_stem=filename_stem,
            evidences=evidences or None,
        )

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        output_path: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 20,
        seed: int = -1,
    ) -> str:
        return generate_offline_image(
            self.config,
            self._resolve_path,
            self._rel_str,
            self._approve,
            prompt=prompt,
            negative_prompt=negative_prompt,
            output_path=output_path,
            width=_coerce_int_arg(width, 512),
            height=_coerce_int_arg(height, 512),
            steps=_coerce_int_arg(steps, 20),
            seed=_coerce_int_arg(seed, -1),
            ollama_base_url=self.ollama_base_url,
            ollama_model=self.ollama_model,
        )
