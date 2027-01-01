"""Runtime configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FBMCP_ML_", extra="ignore")

    # It does not ask who calls. Whoever may reach it from outside its container is for the server in front of it to decide.
    host: str = "127.0.0.1"
    port: int = 5250
    models_dir: str = "./data/models"
    max_points: int = 50_000
    max_slices: int = 50_000
    max_training_rows: int = 100_000
    max_scoring_rows: int = 25_000
    max_matching_records: int = 50_000
    max_matching_pairs: int = 5_000_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
