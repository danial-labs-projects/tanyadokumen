import os

import pytest

from app.store import MemoryStore


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    """Every store test runs against MemoryStore and, when TEST_DATABASE_URL is set
    (as it is in CI), against PostgreSQL with pgvector."""
    if request.param == "memory":
        yield MemoryStore()
        return
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    import psycopg

    from app.store import PgStore

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, documents, usage")
    s = PgStore(url, max_size=2)
    yield s
    s.close()
