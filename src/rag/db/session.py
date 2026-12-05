"""Async engine and session factories.

The URL is passed in rather than read from settings here, so callers (CLI, API,
tests) decide where to connect.
"""

from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def create_engine(database_url: str) -> AsyncEngine:
    """Create an async engine for a ``postgresql+asyncpg://`` URL."""
    return create_async_engine(database_url)


def create_session_factory(
    bind: AsyncEngine | AsyncConnection,
) -> async_sessionmaker[AsyncSession]:
    """Create a session factory; objects stay readable after commit."""
    return async_sessionmaker(bind, expire_on_commit=False)
