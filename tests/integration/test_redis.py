"""Redis service integration tests."""

import os
from uuid import uuid4

import pytest
from redis import Redis


@pytest.fixture
def redis_client():
    url = os.environ.get("REDIS_URL")

    if not url:
        pytest.skip("REDIS_URL is not configured")

    client = Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )

    try:
        yield client
    finally:
        client.close()


def test_redis_connection(redis_client):
    """Verify connectivity to the Redis service."""
    assert redis_client.ping() is True


def test_redis_cache_roundtrip(redis_client):
    """Verify cache write, read and expiration settings."""
    key = f"rag:integration:{uuid4().hex}"

    try:
        assert (
            redis_client.set(
                key,
                "rag-cache-test",
                ex=30,
            )
            is True
        )

        assert redis_client.get(key) == "rag-cache-test"

        assert 0 < redis_client.ttl(key) <= 30

    finally:
        redis_client.delete(key)
