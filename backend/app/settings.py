from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(
            # fallback for this repo: template file
            Path(__file__).resolve().parents[2] / "backend" / "env.example",
            # primary: user-provided file (must override example)
            Path(__file__).resolve().parents[2] / "backend" / ".env",
        ),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    model_profile: Literal["test", "prod"] = "test"

    log_dir: str = "logs"
    models_config_path: str = "backend/config/models.json"
    personas_config_path: str = "backend/config/personas.json"

    @property
    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def logs_path(self) -> Path:
        return (self.repo_root / self.log_dir).resolve()

    @property
    def models_config_file(self) -> Path:
        return (self.repo_root / self.models_config_path).resolve()

    @property
    def personas_config_file(self) -> Path:
        return (self.repo_root / self.personas_config_path).resolve()

    @property
    def openrouter_api_key_clean(self) -> str:
        """
        Normalize key loaded from .env:
        - strip whitespace
        - remove surrounding single/double quotes if present
        """
        k = (self.openrouter_api_key or "").strip()
        if len(k) >= 2 and ((k[0] == k[-1] == '"') or (k[0] == k[-1] == "'")):
            k = k[1:-1].strip()
        return k


settings = Settings()

