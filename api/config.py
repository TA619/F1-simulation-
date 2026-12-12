"""Configuration settings for the FastAPI service and Redis cache."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ingestion.db import get_database_url
from ml.train import DEFAULT_ARTIFACTS_DIR

DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_CACHE_TTL_SECONDS = 86_400
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
_REPO_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _read_dotenv_value(key_name: str, env_path: Path | None = None) -> str | None:
    """Read a single key from a local .env file if present."""
    target = env_path or _REPO_ENV_PATH
    if not target.exists():
        return None
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == key_name:
            parsed = value.strip().strip('"').strip("'")
            return parsed or None
    return None


def _get_config_value(key_name: str, env_path: Path | None = None) -> str | None:
    """Resolve a setting from process environment variables or the repository .env file."""
    return os.getenv(key_name) or _read_dotenv_value(key_name, env_path=env_path)


def get_redis_url() -> str:
    """Resolve the Redis URL from environment variables, .env fallback, or local default."""
    return _get_config_value("REDIS_URL") or DEFAULT_REDIS_URL


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_CORS_ORIGINS
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or DEFAULT_CORS_ORIGINS


def _parse_positive_int(raw: str | None, default: int, name: str) -> int:
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class ApiSettings:
    """Runtime settings for database, Redis cache, model artifact, and CORS."""

    database_url: str
    redis_url: str
    model_path: Path
    cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    app_title: str = "F1 Live Race Win Probability API"
    app_version: str = "0.1.0"


def get_settings() -> ApiSettings:
    """Load ApiSettings from environment variables and repository defaults."""
    model_raw = _get_config_value("MODEL_PATH") or str(DEFAULT_ARTIFACTS_DIR / "models.joblib")
    return ApiSettings(
        database_url=get_database_url(),
        redis_url=get_redis_url(),
        model_path=Path(model_raw),
        cache_ttl_seconds=_parse_positive_int(
            _get_config_value("CACHE_TTL_SECONDS"),
            DEFAULT_CACHE_TTL_SECONDS,
            "CACHE_TTL_SECONDS",
        ),
        cors_origins=_parse_cors_origins(_get_config_value("CORS_ORIGINS")),
    )
