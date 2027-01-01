"""CLI entrypoint for local-agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from .agent import CodingAgent, run_repl
from .client import OllamaError
from .config import AgentConfig
from .image_tools import describe_image_backends
from .modes import VALID_MODES
from .ui import error, info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="local-agent",
        description="M1 8GB 환경에 최적화된 오프라인 Ollama 로컬 AI 에이전트",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="바로 실행할 질문 또는 작업 (생략하면 대화형 모드 시작)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="qwen3.5:4b",
        help="사용할 Ollama 모델 (기본값: qwen3.5:4b)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=8192,
        help="컨텍스트 길이 num_ctx (기본값: 8192)",
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--think",
        action="store_true",
        help="Thinking 모드를 켜고 깊은 추론 과정 보기",
    )
    think_group.add_argument(
        "--no-think",
        action="store_true",
        help="Thinking 모드를 끄고 빠르게 응답받기 (기본값)",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="파일 수정 등 승인 대상 작업을 자동 승인 (셸 명령은 별도 승인)",
    )
    parser.add_argument(
        "-d",
        "--dir",
        default=".",
        help="작업 디렉터리 경로 (기본값: 현재 폴더)",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:11434",
        help="Ollama 서버 URL (기본값: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--mode",
        choices=list(VALID_MODES),
        default="code",
        help="에이전트 역할 모드 (code, general, med, study)",
    )
    parser.add_argument(
        "--vault",
        default=None,
        help="Obsidian 볼트 경로 재정의",
    )
    parser.add_argument(
        "--check-image",
        action="store_true",
        help="오프라인 이미지 생성 백엔드 상태 및 설정 안내만 출력하고 종료",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    vault_override = Path(args.vault) if args.vault else None
    config = AgentConfig.load(vault_override=vault_override)

    if args.check_image:
        info(describe_image_backends(config))
        return 0

    workspace = Path(args.dir).expanduser().resolve()
    if not workspace.is_dir():
        error(f"작업 디렉터리가 존재하지 않습니다: {workspace}")
        return 1

    agent = CodingAgent(
        workspace_root=workspace,
        model=args.model,
        num_ctx=args.ctx,
        think=bool(args.think) and not args.no_think,
        auto_approve=args.yes,
        base_url=args.url,
        mode=args.mode,
        config=config,
    )

    if args.prompt:
        try:
            agent.run_turn(" ".join(args.prompt))
            return 0
        except OllamaError as exc:
            error(f"[오류] {exc}")
            return 1

    return run_repl(agent)


if __name__ == "__main__":
    raise SystemExit(main())
