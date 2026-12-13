from app.db.session import _build_asyncpg_connect_args, _normalize_database_url


def test_normalize_supabase_postgres_uri():
    raw = "postgres://postgres.abc:secret@aws-0-us-west-1.pooler.supabase.com:5432/postgres?sslmode=require"
    normalized = _normalize_database_url(raw)
    assert normalized == (
        "postgresql+asyncpg://postgres.abc:secret@aws-0-us-west-1.pooler.supabase.com:5432/postgres"
    )


def test_supabase_pooler_connect_args():
    url = "postgresql+asyncpg://postgres.abc:secret@aws-0-us-west-1.pooler.supabase.com:6543/postgres"
    args = _build_asyncpg_connect_args(url)
    assert args["ssl"] == "require"
    assert args["statement_cache_size"] == 0
