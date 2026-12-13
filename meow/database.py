"""PostgreSQL connection lifecycle and LangGraph checkpoint storage."""

import atexit
from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from meow.config import get_settings


@lru_cache(maxsize=1)
def get_checkpointer():
    settings = get_settings()
    pool = ConnectionPool(
        conninfo=settings.postgres_uri,
        max_size=20,
        min_size=0,
        max_idle=30,
        timeout=settings.request_timeout,
        kwargs={"autocommit": True, "connect_timeout": 10},
    )
    try:
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
    except Exception:
        pool.close()
        raise
    atexit.register(pool.close)
    return checkpointer
