from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/ragdoc/config.py -> repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str | None = None
    # Absolute by default so the index location doesn't depend on the CWD.
    vector_index_path: Path = PROJECT_ROOT / "data" / "vector_index.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
