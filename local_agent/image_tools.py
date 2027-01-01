"""100% offline local image generation adapter (sd-cli / Draw Things / A1111 API)."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .ui import info


def _find_sd_binary(config: AgentConfig) -> str | None:
    if config.sd_bin:
        candidate = Path(config.sd_bin).expanduser()
        if candidate.is_file():
            return str(candidate)
    return shutil.which("sd-cli") or shutil.which("sd")


def _probe_http_api(url: str) -> bool:
    base = url.rstrip("/")
    for endpoint in ("/sdapi/v1/options", "/sdapi/v1/sd-models"):
        req = urllib.request.Request(f"{base}{endpoint}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=2) as resp:
                if 200 <= resp.status < 400:
                    return True
        except urllib.error.HTTPError as exc:
            exc.close()
        except (urllib.error.URLError, OSError):
            return False
    return False


def describe_image_backends(config: AgentConfig) -> str:
    """Return human-readable status and M1 8GB setup instructions for offline image backends."""
    sd_bin = _find_sd_binary(config)
    sd_model_ok = bool(config.sd_model and Path(config.sd_model).expanduser().is_file())
    api_up = _probe_http_api(config.image_api_url)

    lines = [
        "오프라인 이미지 생성 백엔드 상태:",
        f"  0) Draw Things MCP ({_mcp_endpoint_url(config)}): {'연결됨' if _probe_mcp_endpoint(_mcp_endpoint_url(config)) else '미연결'}",
        f"  1) Draw Things / A1111 로컬 API ({config.image_api_url}): {'연결됨' if api_up else '미연결'}",
        (
            f"  2) stable-diffusion.cpp CLI ({sd_bin or '미설치'}) / 모델 ({config.sd_model or '미지정'}): "
            f"{'준비됨' if (sd_bin and sd_model_ok) else '미설정'}"
        ),
        "",
        "M1 8GB 권장 오프라인 세팅 방법 (택 1):",
        "  방법 A [가장 쉬움 - Draw Things 앱]:",
        "    1. Mac App Store에서 무료 'Draw Things' 설치 후 경량 모델(SD 1.5 / SDXL Turbo 등) 1개 다운로드",
        "    2. Draw Things 설정에서 'HTTP API Server' 켜기 (기본 포트 7860)",
        "  방법 B [가장 가벼움 - stable-diffusion.cpp CLI]:",
        "    1. sd-cli 설치 및 경량 GGUF/safetensors 모델 파일 준비",
        '    2. ~/.config/local-agent/config.json 에 "sd_bin" 과 "sd_model" 경로 저장',
    ]
    return "\n".join(lines)


def _unload_ollama_model(ollama_base_url: str, model: str) -> None:
    """Ask Ollama to release RAM before running local diffusion on M1 8GB."""
    if not model:
        return
    body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_base_url.rstrip('/')}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        exc.close()
    except (urllib.error.URLError, OSError):
        pass


import os
import sys


def _mcp_endpoint_url(config: AgentConfig | None = None) -> str:
    if config is not None and config.drawthings_mcp_url:
        return config.drawthings_mcp_url
    return os.getenv("DRAW_THINGS_MCP_URL", "http://127.0.0.1:7861/mcp")


def _probe_mcp_endpoint(url: str | None = None) -> bool:
    target = (url or _mcp_endpoint_url()).strip()
    if not target:
        return False
    req = urllib.request.Request(
        target,
        data=json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": os.getenv(
                        "DRAW_THINGS_MCP_PROTOCOL_VERSION", "2025-11-25"
                    ),
                    "capabilities": {},
                    "clientInfo": {"name": "local-agent", "version": "0.1.0"},
                },
            }
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            status = getattr(resp, "status", None)
            return (
                isinstance(status, int)
                and not isinstance(status, bool)
                and 200 <= status < 400
            )
    except urllib.error.HTTPError as exc:
        exc.close()
        return False
    except (urllib.error.URLError, OSError):
        return False


def _try_drawthings_mcp(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    output_file: Path,
) -> str | None:
    bridge_dir = str(Path.home())
    if bridge_dir not in sys.path:
        sys.path.insert(0, bridge_dir)
    try:
        from drawthings_mcp_bridge import DrawThingsMCPBridge
    except (ImportError, OSError, RuntimeError, ValueError):
        return None

    try:
        bridge = DrawThingsMCPBridge()
        bridge.initialize()
        args: dict[str, Any] = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "steps": steps,
        }
        if negative_prompt.strip():
            args["negative_prompt"] = negative_prompt
        if seed >= 0:
            args["seed"] = seed

        raw = bridge.call_tool("generate_image", args)
        for line in raw.splitlines():
            if line.startswith("saved_image: "):
                src_path = Path(line.split("saved_image: ", 1)[1].strip())
                if src_path.is_file():
                    output_file.parent.mkdir(parents=True, exist_ok=True)
                    output_file.write_bytes(src_path.read_bytes())
                    return f"Draw Things MCP 이미지 생성 완료: {output_file} (원본: {src_path})"
        return raw if raw else None
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def _default_output_path(prompt: str) -> str:
    slug = (
        re.sub(r"[^a-zA-Z0-9_-]+", "_", prompt.strip().lower()).strip("_")[:32]
        or "image"
    )
    return f"generated_images/{int(time.time())}_{slug}.png"


def _run_sd_cli(
    sd_bin: str,
    sd_model: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    output_file: Path,
) -> str:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sd_bin,
        "-m",
        sd_model,
        "-p",
        prompt,
        "-W",
        str(width),
        "-H",
        str(height),
        "--steps",
        str(steps),
        "-s",
        str(seed),
        "-o",
        str(output_file),
    ]
    if negative_prompt.strip():
        cmd.extend(["-n", negative_prompt.strip()])
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not output_file.is_file():
        detail = (proc.stderr or proc.stdout).strip()
        return f"Error: sd-cli failed (exit {proc.returncode}): {detail}"
    return f"Generated offline image (sd-cli): {output_file}"


def _run_http_txt2img(
    api_url: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    seed: int,
    output_file: Path,
) -> str:
    payload: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/sdapi/v1/txt2img",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return f"Error: Image API HTTP {exc.code}: {detail}"
    except (urllib.error.URLError, json.JSONDecodeError, OSError) as exc:
        return f"Error: Failed to reach local image API ({api_url}): {exc}"

    images = data.get("images") or []
    if not images:
        return "Error: Image API returned no image data."

    raw_b64 = str(images[0]).split(",", 1)[-1]
    img_bytes = base64.b64decode(raw_b64)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_bytes(img_bytes)
    return f"Generated offline image (local API): {output_file}"


def generate_offline_image(
    config: AgentConfig,
    resolve_path: Callable[[str], Path],
    rel_str: Callable[[Path], str],
    approve_fn: Callable[[str], bool],
    prompt: str,
    negative_prompt: str = "",
    output_path: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 20,
    seed: int = -1,
    ollama_base_url: str = "http://127.0.0.1:11434",
    ollama_model: str = "",
) -> str:
    """Generate an image strictly offline using sd-cli or local Draw Things / A1111 API."""

    media_dir = Path(
        os.getenv("LOCAL_AGENT_MEDIA_DIR", str(Path.home() / "local-agent-outputs"))
    ).expanduser()
    media_dir.mkdir(parents=True, exist_ok=True)
    if output_path:
        output_path = str(media_dir / Path(output_path).name)
    else:
        output_path = str(media_dir / "output.png")
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        return "Error: prompt must not be empty."

    mcp_up = _probe_mcp_endpoint()
    sd_bin = _find_sd_binary(config)
    sd_model_ok = bool(config.sd_model and Path(config.sd_model).expanduser().is_file())
    api_up = _probe_http_api(config.image_api_url)

    if not mcp_up and not (sd_bin and sd_model_ok) and not api_up:
        return (
            "Error: 실행 중인 오프라인 이미지 생성 백엔드가 없습니다.\n"
            + describe_image_backends(config)
        )

    rel_target = output_path.strip() or _default_output_path(cleaned_prompt)
    media_resolved = media_dir.resolve()
    candidate = Path(rel_target).expanduser().resolve()
    if candidate == media_resolved or media_resolved in candidate.parents:
        target_file = candidate
    else:
        target_file = resolve_path(rel_target)
    if target_file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        target_file = target_file.with_suffix(".png")

    w = max(256, min(int(width), 1024))
    h = max(256, min(int(height), 1024))
    st = max(1, min(int(steps), 50))
    sd_seed = int(seed)

    rel_disp = rel_str(target_file) if target_file.exists() else rel_target
    info(
        f"\n[오프라인 이미지 생성 제안] {rel_disp} ({w}x{h}, steps={st})\n  prompt: {cleaned_prompt}"
    )
    if not approve_fn(f"'{rel_disp}' 이미지를 로컬에서 생성할까요?"):
        return "User declined generate_image."

    if config.unload_ollama_for_image:
        _unload_ollama_model(ollama_base_url, ollama_model)

    if mcp_up:
        media_dir = Path(
            os.getenv("LOCAL_AGENT_MEDIA_DIR", str(Path.home() / "local-agent-outputs"))
        ).expanduser()
        media_dir.mkdir(parents=True, exist_ok=True)
        target_file = media_dir / target_file.name
        mcp_result = _try_drawthings_mcp(
            cleaned_prompt,
            negative_prompt,
            w,
            h,
            st,
            sd_seed,
            target_file,
        )
        if mcp_result:
            return mcp_result

    if sd_bin and sd_model_ok:
        return _run_sd_cli(
            sd_bin,
            str(Path(config.sd_model).expanduser()),
            cleaned_prompt,
            negative_prompt,
            w,
            h,
            st,
            sd_seed,
            target_file,
        )

    return _run_http_txt2img(
        config.image_api_url,
        cleaned_prompt,
        negative_prompt,
        w,
        h,
        st,
        sd_seed,
        target_file,
    )
