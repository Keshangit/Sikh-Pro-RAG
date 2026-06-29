from pathlib import Path
from typing import Iterator

import psycopg
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings, get_settings


_pool: ConnectionPool | None = None


def _configure_connection(connection: Connection) -> None:
    register_vector(connection)


def get_pool(settings: Settings | None = None) -> ConnectionPool:
    global _pool

    settings = settings or get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required for database access.")

    if _pool is None:
        _pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=1,
            max_size=settings.db_pool_size,
            kwargs={"row_factory": dict_row},
            configure=_configure_connection,
            open=True,
        )

    return _pool


def close_pool() -> None:
    global _pool

    if _pool is not None:
        _pool.close()
        _pool = None


def connection() -> Iterator[Connection]:
    with get_pool().connection() as conn:
        yield conn


def init_db(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required for database initialization.")

    schema_path = Path(__file__).with_name("schema.sql")
    schema_sql = schema_path.read_text(encoding="utf-8")

    # Create the vector extension before pooled connections register pgvector types.
    with psycopg.connect(settings.database_url) as conn:
        conn.execute(schema_sql)
        conn.commit()


def check_db() -> bool:
    try:
        with get_pool().connection() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False
