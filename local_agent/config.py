"""User configuration loader for local-agent (paths, modes, offline image backends)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "local-agent" / "config.json"


@dataclass
class AgentConfig:
    """Resolved settings from config file, environment variables, and defaults."""

    obsidian_vault: Path = field(
        default_factory=lambda: Path.home() / "CubaMedStudy" / "03_Obsidian_Vault"
    )
    anki_staging_dir: Path = field(
        default_factory=lambda: Path.home() / "CubaMedStudy" / "04_Anki_Staging"
    )
    anki_connect_url: str = "http://127.0.0.1:8765"
    anki_default_deck: str = "Staging::미검수"
    image_api_url: str = "http://127.0.0.1:7860"
    drawthings_mcp_url: str = "http://127.0.0.1:7861/mcp"
    prefer_drawthings_mcp: bool = True
    comfy_url: str = "http://127.0.0.1:8188"
    sd_bin: str = ""
    sd_model: str = ""
    unload_ollama_for_image: bool = True

    @classmethod
    def load(
        cls,
        config_path: Path = DEFAULT_CONFIG_PATH,
        vault_override: Path | None = None,
    ) -> AgentConfig:
        raw: dict[str, Any] = {}
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
            except (json.JSONDecodeError, OSError):
                raw = {}

        cfg = cls()
        if raw.get("obsidian_vault"):
            cfg.obsidian_vault = Path(str(raw["obsidian_vault"])).expanduser()
        if raw.get("anki_staging_dir"):
            cfg.anki_staging_dir = Path(str(raw["anki_staging_dir"])).expanduser()
        if raw.get("anki_connect_url"):
            cfg.anki_connect_url = str(raw["anki_connect_url"])
        if raw.get("anki_default_deck"):
            cfg.anki_default_deck = str(raw["anki_default_deck"])
        if raw.get("image_api_url"):
            cfg.image_api_url = str(raw["image_api_url"])
        if raw.get("drawthings_mcp_url"):
            cfg.drawthings_mcp_url = str(raw["drawthings_mcp_url"])
        if "prefer_drawthings_mcp" in raw:
            cfg.prefer_drawthings_mcp = bool(raw["prefer_drawthings_mcp"])
        if raw.get("comfy_url"):
            cfg.comfy_url = str(raw["comfy_url"])
        if raw.get("sd_bin"):
            cfg.sd_bin = str(Path(str(raw["sd_bin"])).expanduser())
        if raw.get("sd_model"):
            cfg.sd_model = str(Path(str(raw["sd_model"])).expanduser())
        if "unload_ollama_for_image" in raw:
            cfg.unload_ollama_for_image = bool(raw["unload_ollama_for_image"])

        # Environment variables take precedence over config file.
        if env_vault := os.environ.get("OBSIDIAN_VAULT_DIR"):
            cfg.obsidian_vault = Path(env_vault).expanduser()
        if env_anki_dir := os.environ.get("ANKI_STAGING_DIR"):
            cfg.anki_staging_dir = Path(env_anki_dir).expanduser()
        if env_anki_url := os.environ.get("ANKI_CONNECT_URL"):
            cfg.anki_connect_url = env_anki_url
        if env_img_url := os.environ.get("LOCAL_IMAGE_API_URL"):
            cfg.image_api_url = env_img_url
        if env_mcp := os.environ.get("DRAW_THINGS_MCP_URL"):
            cfg.drawthings_mcp_url = env_mcp
        if env_comfy := os.environ.get("LOCAL_COMFY_URL"):
            cfg.comfy_url = env_comfy
        if env_sd_bin := os.environ.get("LOCAL_SD_BIN"):
            cfg.sd_bin = str(Path(env_sd_bin).expanduser())
        if env_sd_model := os.environ.get("LOCAL_SD_MODEL"):
            cfg.sd_model = str(Path(env_sd_model).expanduser())

        if vault_override is not None:
            cfg.obsidian_vault = vault_override.expanduser().resolve()

        return cfg

    def save(self, config_path: Path = DEFAULT_CONFIG_PATH) -> Path:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obsidian_vault": str(self.obsidian_vault),
            "anki_staging_dir": str(self.anki_staging_dir),
            "anki_connect_url": self.anki_connect_url,
            "anki_default_deck": self.anki_default_deck,
            "image_api_url": self.image_api_url,
            "drawthings_mcp_url": self.drawthings_mcp_url,
            "prefer_drawthings_mcp": self.prefer_drawthings_mcp,
            "comfy_url": self.comfy_url,
            "sd_bin": self.sd_bin,
            "sd_model": self.sd_model,
            "unload_ollama_for_image": self.unload_ollama_for_image,
        }
        config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return config_path
