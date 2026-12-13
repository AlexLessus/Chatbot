from typing import Any, Dict

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings
from app.db.models import Base


def _build_asyncpg_connect_args(database_url: str) -> Dict[str, Any]:
    """Configura SSL y compatibilidad con PgBouncer/Pooler para Supabase."""
    connect_args: Dict[str, Any] = {}
    is_supabase = "supabase.co" in database_url or "supabase.com" in database_url

    if is_supabase:
        connect_args["ssl"] = "require"

    # Transaction pooler (puerto 6543) requiere desactivar caché de prepared statements
    if ":6543/" in database_url or "pooler.supabase.com" in database_url:
        connect_args["statement_cache_size"] = 0

    return connect_args


def _normalize_database_url(database_url: str) -> str:
    """Asegura el driver postgresql+asyncpg:// aunque se pegue la URI estándar de Supabase."""
    url = database_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    # asyncpg no acepta ?sslmode=require en la URL; se maneja vía connect_args["ssl"]
    if "?sslmode=" in url:
        url = url.split("?sslmode=")[0]
    elif "&sslmode=" in url:
        url = url.split("&sslmode=")[0]

    return url


def create_engine_and_sessionmaker() -> tuple:
    """Crea el motor asíncrono de SQLAlchemy y su fábrica de sesiones."""
    settings = get_settings()
    db_url = _normalize_database_url(settings.database_url)
    connect_args = _build_asyncpg_connect_args(db_url)

    engine: AsyncEngine = create_async_engine(
        db_url,
        echo=False,
        pool_pre_ping=True,
        connect_args=connect_args,
    )
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    return engine, session_factory


async def init_db(engine: AsyncEngine) -> None:
    """Habilita la extensión pgvector y crea las tablas si no existen."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
