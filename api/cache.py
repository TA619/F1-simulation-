"""Redis read-through caching helpers for race predictions, timelines, and strategy."""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

import redis
from redis.exceptions import RedisError

from api.config import DEFAULT_CACHE_TTL_SECONDS

logger = logging.getLogger(__name__)


DEFAULT_MODEL_VERSION = "0.1.0"


def prediction_cache_key(
    race_id: str, lap: int, model_version: str = DEFAULT_MODEL_VERSION
) -> str:
    """Return canonical Redis key for single-lap race predictions (`version:race_id:lap`)."""
    return f"{model_version}:{race_id}:{lap}"


def timeline_cache_key(race_id: str, model_version: str = DEFAULT_MODEL_VERSION) -> str:
    """Return Redis key for a full-race prediction timeline."""
    return f"timeline:{model_version}:{race_id}"


def strategy_cache_key(race_id: str) -> str:
    """Return Redis key for a race strategy summary."""
    return f"strategy:{race_id}"


class RedisClientProtocol(Protocol):
    """Minimal Redis interface required by PredictionCache."""

    def get(self, name: str) -> Any: ...

    def setex(self, name: str, time: int, value: str | bytes) -> Any: ...

    def pipeline(self, transaction: bool = True) -> Any: ...

    def ping(self) -> Any: ...

    def close(self) -> Any: ...


def create_redis_client(redis_url: str) -> redis.Redis:
    """Instantiate a pooled redis-py client with short connection timeouts."""
    return redis.Redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=1.5,
        socket_timeout=1.5,
    )


class PredictionCache:
    """Fault-tolerant JSON cache backed by Redis."""

    def __init__(
        self,
        client: RedisClientProtocol | None,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self._client = client
        self.ttl_seconds = ttl_seconds

    def get_json(self, key: str) -> dict[str, Any] | None:
        """Fetch and decode a cached JSON object, returning None on miss or error."""
        if self._client is None:
            return None
        try:
            raw = self._client.get(key)
        except (RedisError, UnicodeDecodeError) as exc:
            logger.warning("Redis GET failed for key %s: %s", key, exc)
            return None
        if raw is None:
            return None
        try:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            loaded = json.loads(raw)
        except (UnicodeDecodeError, TypeError, ValueError) as exc:
            logger.warning("Corrupt JSON cached under key %s: %s", key, exc)
            return None
        return loaded if isinstance(loaded, dict) else None

    def set_json(self, key: str, payload: dict[str, Any]) -> bool:
        """Store a JSON object in Redis with the configured TTL."""
        if self._client is None:
            return False
        try:
            encoded = json.dumps(payload)
            self._client.setex(key, self.ttl_seconds, encoded)
            return True
        except RedisError as exc:
            logger.warning("Redis SETEX failed for key %s: %s", key, exc)
            return False

    def set_many_json(self, items: dict[str, dict[str, Any]]) -> int:
        """Store multiple JSON objects in a single Redis pipeline batch."""
        if self._client is None or not items:
            return 0
        try:
            pipe = self._client.pipeline(transaction=False)
            for key, payload in items.items():
                pipe.setex(key, self.ttl_seconds, json.dumps(payload))
            pipe.execute()
            return len(items)
        except RedisError as exc:
            logger.warning("Redis pipeline write failed (%d keys): %s", len(items), exc)
            return 0

    def ping(self) -> bool:
        """Return True if Redis responds to PING."""
        if self._client is None:
            return False
        try:
            return bool(self._client.ping())
        except RedisError:
            return False

    def close(self) -> None:
        """Close the underlying Redis client cleanly."""
        if self._client is None:
            return
        try:
            self._client.close()
        except RedisError:
            pass
