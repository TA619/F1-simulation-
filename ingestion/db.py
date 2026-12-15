"""Database connection, initialization, and idempotent upsert helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from ingestion.models import Base

DEFAULT_DATABASE_URL = "postgresql+psycopg2://f1user:f1localdev@localhost:5432/f1_insights"
_REPO_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_dotenv_database_url() -> str | None:
    """Read DATABASE_URL from the repository .env file if present."""
    if not _REPO_ENV_PATH.exists():
        return None
    for raw_line in _REPO_ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "DATABASE_URL":
            return value.strip().strip('"').strip("'")
    return None


def normalize_database_url(url: str) -> str:
    """Normalize postgres:// and bare postgresql:// URLs for SQLAlchemy psycopg2."""
    if url.startswith("postgres://"):
        return f"postgresql+psycopg2://{url[len('postgres://'):]}"
    if url.startswith("postgresql://"):
        return f"postgresql+psycopg2://{url[len('postgresql://'):]}"
    return url


def _build_url_from_postgres_env() -> str | None:
    """Build an escaped SQLAlchemy PostgreSQL URL from discrete POSTGRES_* env vars."""
    host = os.getenv("POSTGRES_HOST")
    if not host:
        return None
    port_raw = os.getenv("POSTGRES_PORT", "5432")
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"POSTGRES_PORT must be an integer, got {port_raw!r}") from exc
    return URL.create(
        "postgresql+psycopg2",
        username=os.getenv("POSTGRES_USER", "f1user"),
        password=os.getenv("POSTGRES_PASSWORD", "f1localdev"),
        host=host,
        port=port,
        database=os.getenv("POSTGRES_DB", "f1_insights"),
    ).render_as_string(hide_password=False)


def get_database_url() -> str:
    """Resolve the database URL from environment variables, discrete PG vars, or .env."""
    raw_url = (
        os.getenv("DATABASE_URL")
        or _build_url_from_postgres_env()
        or _load_dotenv_database_url()
        or DEFAULT_DATABASE_URL
    )
    return normalize_database_url(raw_url)


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for the configured database."""
    url = normalize_database_url(database_url) if database_url else get_database_url()
    return create_engine(url, pool_pre_ping=True)


def init_db(engine: Engine) -> None:
    """Create all database tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session(engine: Engine) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    session = Session(bind=engine, autoflush=False, expire_on_commit=False)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def upsert_rows(
    session: Session,
    model: type[Base],
    rows: list[dict[str, Any]],
    conflict_columns: list[str],
    chunk_size: int = 250,
) -> int:
    """Idempotently upsert rows into PostgreSQL or SQLite.

    Returns the number of processed rows.
    """
    if not rows:
        return 0

    bind = session.get_bind()
    dialect_name = bind.dialect.name
    if dialect_name == "postgresql":
        insert_fn = pg_insert
    elif dialect_name == "sqlite":
        insert_fn = sqlite_insert
    else:
        raise ValueError(f"Unsupported database dialect for upsert: {dialect_name}")

    table = model.__table__
    update_cols = [col.name for col in table.columns if col.name not in conflict_columns]
    if not update_cols:
        raise ValueError(f"Model {table.name} has no non-key columns to update")

    for start in range(0, len(rows), chunk_size):
        batch = rows[start : start + chunk_size]
        stmt = insert_fn(table).values(batch)
        set_mapping = {col: getattr(stmt.excluded, col) for col in update_cols}
        stmt = stmt.on_conflict_do_update(
            index_elements=conflict_columns,
            set_=set_mapping,
        )
        session.execute(stmt)

    return len(rows)
