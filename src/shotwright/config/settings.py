"""ShotwrightAI settings: the shared agentkit fields plus the app's own."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from agentkit.config import Settings as BaseSettings
from pydantic_settings import SettingsConfigDict

ProfileName = Literal["default", "budget"]


class Settings(BaseSettings):
    """Runtime configuration from the environment and `.env`.

    Blank values (as in a freshly copied `.env.example`) fall back to the defaults.
    """

    model_config = SettingsConfigDict(env_ignore_empty=True)

    shotwright_profile: ProfileName = "budget"
    shotwright_output_dir: Path = Path("outputs")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
