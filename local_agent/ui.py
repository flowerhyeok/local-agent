"""Terminal UI helpers with ANSI styling and diff rendering."""

from __future__ import annotations

import difflib
import sys

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
CYAN = "\033[36m"


def supports_color() -> bool:
    return sys.stdout.isatty()


def style(text: str, *codes: str) -> str:
    if not supports_color() or not codes:
        return text
    return "".join(codes) + text + RESET


def info(msg: str) -> None:
    print(style(msg, CYAN))


def warn(msg: str) -> None:
    print(style(msg, YELLOW))


def error(msg: str) -> None:
    print(style(msg, RED), file=sys.stderr)


def success(msg: str) -> None:
    print(style(msg, GREEN))


def print_diff(
    old_text: str, new_text: str, filename: str, max_lines: int = 80
) -> None:
    diff = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            lineterm="",
        )
    )
    if not diff:
        print(style("(변경 사항 없음)", DIM))
        return

    for idx, line in enumerate(diff):
        if idx >= max_lines:
            print(style(f"... ({len(diff) - max_lines}줄 더 있음)", DIM))
            break
        if line.startswith("+") and not line.startswith("+++"):
            print(style(line, GREEN))
        elif line.startswith("-") and not line.startswith("---"):
            print(style(line, RED))
        elif line.startswith("@@"):
            print(style(line, CYAN))
        else:
            print(style(line, DIM))


def confirm_action(prompt_text: str) -> str:
    """Ask user to approve an action: 'y' (once), 'a' (always this session), 'n' (deny)."""
    while True:
        try:
            ans = (
                input(style(f"{prompt_text} [y/n/a(항상 허용)]: ", YELLOW, BOLD))
                .strip()
                .lower()
            )
        except (EOFError, KeyboardInterrupt):
            print()
            return "n"
        if ans in ("y", "yes", ""):
            return "y"
        if ans in ("a", "always"):
            return "a"
        if ans in ("n", "no"):
            return "n"
        print("y, n 또는 a 를 입력해 주세요.")
