"""Cached HTTP clients for Jolpica (Ergast) and OpenF1 APIs."""

from __future__ import annotations

import json
import logging
import os
import random
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
OPENF1_BASE_URL = "https://api.openf1.org/v1"
DEFAULT_CACHE_DIR = Path("data/raw")
MAX_RETRY_AFTER_S = 300.0


def _parse_retry_after(response: httpx.Response | None) -> float | None:
    """Parse numeric or HTTP-date Retry-After header into seconds."""
    if response is None:
        return None
    raw_header = response.headers.get("Retry-After")
    if not raw_header:
        return None

    stripped = raw_header.strip()
    try:
        return min(MAX_RETRY_AFTER_S, max(0.0, float(stripped)))
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None

    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=UTC)
    delta = (target_dt - datetime.now(UTC)).total_seconds()
    return min(MAX_RETRY_AFTER_S, max(0.0, delta))


def _compute_retry_delay(response: httpx.Response | None, attempt: int) -> float:
    """Compute retry delay from Retry-After header or jittered exponential backoff."""
    header_delay = _parse_retry_after(response)
    if header_delay is not None:
        return header_delay
    base = min(2.0**attempt, 60.0)
    return base + random.uniform(0.0, 0.25 * base)


def _atomic_write_json(cache_path: Path, payload: Any) -> None:
    """Atomically write JSON payload to cache_path."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, cache_path)


class BaseCachedClient:
    """HTTP client with disk JSON caching, request pacing, and retry/backoff."""

    def __init__(
        self,
        base_url: str,
        cache_dir: Path,
        min_interval_s: float = 0.2,
        max_retries: int = 6,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self._last_request_ts = 0.0
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=30.0, follow_redirects=True)

    def __enter__(self) -> BaseCachedClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)

    def _read_cache(self, cache_path: Path) -> tuple[bool, Any]:
        if not cache_path.exists():
            return False, None
        try:
            return True, json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Corrupt cache file %s; re-fetching", cache_path)
            cache_path.unlink(missing_ok=True)
            return False, None

    def _fetch_with_retry(
        self, url: str, params: dict[str, Any] | None, allow_404: bool
    ) -> Any:
        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                response = self._client.get(url, params=params)
                self._last_request_ts = time.monotonic()

                if response.status_code == 404 and allow_404:
                    return []

                if response.status_code == 429 or response.status_code >= 500:
                    if attempt == self.max_retries:
                        response.raise_for_status()
                    delay = _compute_retry_delay(response, attempt)
                    logger.warning(
                        "HTTP %s from %s; retrying in %.1fs (%d/%d)",
                        response.status_code,
                        url,
                        delay,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(delay)
                    continue

                response.raise_for_status()
                return response.json()
            except (httpx.TransportError, json.JSONDecodeError) as exc:
                if attempt == self.max_retries:
                    raise
                delay = _compute_retry_delay(None, attempt)
                logger.warning(
                    "Transient error for %s (%s); retrying in %.1fs (%d/%d)",
                    url,
                    exc,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)

        raise RuntimeError(f"Exhausted retries for {url}")

    def _get_json(
        self,
        path: str,
        cache_key: str,
        params: dict[str, Any] | None = None,
        force_refresh: bool = False,
        allow_404: bool = False,
    ) -> Any:
        cache_path = self.cache_dir / f"{cache_key}.json"
        if not force_refresh:
            hit, cached = self._read_cache(cache_path)
            if hit:
                return cached

        url = f"{self.base_url}/{path.lstrip('/')}"
        payload = self._fetch_with_retry(url, params=params, allow_404=allow_404)
        _atomic_write_json(cache_path, payload)
        return payload


class JolpicaClient(BaseCachedClient):
    """Client for Jolpica (Ergast) F1 endpoints."""

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CACHE_DIR / "jolpica",
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            base_url=JOLPICA_BASE_URL,
            cache_dir=cache_dir,
            min_interval_s=0.25,
            http_client=http_client,
        )

    def _iter_pages(
        self, path: str, cache_prefix: str, force_refresh: bool
    ) -> Iterator[dict[str, Any]]:
        limit = 100
        offset = 0
        page_idx = 0

        while True:
            data = self._get_json(
                path,
                cache_key=f"{cache_prefix}_p{page_idx:03d}",
                params={"limit": limit, "offset": offset},
                force_refresh=force_refresh,
            )
            mr_data = data.get("MRData", {})
            total = int(mr_data.get("total") or 0)
            page_limit = max(1, int(mr_data.get("limit") or limit))
            races = mr_data.get("RaceTable", {}).get("Races", [])
            if races:
                yield races[0]

            offset += page_limit
            page_idx += 1
            if offset >= total or total == 0:
                break

    def get_schedule(
        self, season: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch race schedule for a season."""
        data = self._get_json(
            f"{season}.json",
            cache_key=f"{season}/schedule",
            params={"limit": 100},
            force_refresh=force_refresh,
        )
        return data.get("MRData", {}).get("RaceTable", {}).get("Races", [])

    def get_results(
        self, season: int, round_num: int, force_refresh: bool = False
    ) -> dict[str, Any]:
        """Fetch race metadata and final results for a single round."""
        data = self._get_json(
            f"{season}/{round_num}/results.json",
            cache_key=f"{season}/round_{round_num:02d}/results",
            params={"limit": 100},
            force_refresh=force_refresh,
        )
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            raise ValueError(f"No Jolpica results found for {season} round {round_num}")
        return races[0]

    def get_laps(
        self, season: int, round_num: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch all paginated lap timing entries for a race."""
        all_laps_by_num: dict[int, list[dict[str, Any]]] = {}
        pages = self._iter_pages(
            f"{season}/{round_num}/laps.json",
            cache_prefix=f"{season}/round_{round_num:02d}/laps",
            force_refresh=force_refresh,
        )
        for race in pages:
            for lap_entry in race.get("Laps", []):
                lap_num = int(lap_entry["number"])
                all_laps_by_num.setdefault(lap_num, []).extend(
                    lap_entry.get("Timings", [])
                )
        return [
            {"number": str(lap_num), "Timings": timings}
            for lap_num, timings in sorted(all_laps_by_num.items())
        ]

    def get_pitstops(
        self, season: int, round_num: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch all paginated pit stop entries for a race."""
        pitstops: list[dict[str, Any]] = []
        pages = self._iter_pages(
            f"{season}/{round_num}/pitstops.json",
            cache_prefix=f"{season}/round_{round_num:02d}/pitstops",
            force_refresh=force_refresh,
        )
        for race in pages:
            pitstops.extend(race.get("PitStops", []))
        return pitstops


class OpenF1Client(BaseCachedClient):
    """Client for OpenF1 v1 endpoints."""

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CACHE_DIR / "openf1",
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            base_url=OPENF1_BASE_URL,
            cache_dir=cache_dir,
            min_interval_s=0.5,
            http_client=http_client,
        )

    def _get_list(
        self,
        endpoint: str,
        cache_key: str,
        params: dict[str, Any],
        force_refresh: bool,
        allow_404: bool = False,
    ) -> list[dict[str, Any]]:
        payload = self._get_json(
            endpoint,
            cache_key=cache_key,
            params=params,
            force_refresh=force_refresh,
            allow_404=allow_404,
        )
        if not isinstance(payload, list):
            raise ValueError(
                f"Expected list payload from OpenF1 {endpoint}, got {type(payload).__name__}"
            )
        return payload

    def _get_session_data(
        self,
        endpoint: str,
        session_key: int,
        force_refresh: bool = False,
        allow_404: bool = False,
    ) -> list[dict[str, Any]]:
        return self._get_list(
            endpoint,
            cache_key=f"session_{session_key}/{endpoint}",
            params={"session_key": session_key},
            force_refresh=force_refresh,
            allow_404=allow_404,
        )

    def get_race_sessions(
        self, season: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch all Race sessions for a given season."""
        return self._get_list(
            "sessions",
            cache_key=f"{season}/sessions_race",
            params={"year": season, "session_name": "Race"},
            force_refresh=force_refresh,
            allow_404=False,
        )

    def get_drivers(
        self, session_key: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch driver metadata for an OpenF1 session."""
        return self._get_session_data("drivers", session_key, force_refresh)

    def get_laps(
        self, session_key: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch OpenF1 lap records for a session."""
        return self._get_session_data("laps", session_key, force_refresh)

    def get_stints(
        self, session_key: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch tyre stint records for a session."""
        return self._get_session_data("stints", session_key, force_refresh)

    def get_weather(
        self, session_key: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch weather time-series records for a session."""
        return self._get_session_data("weather", session_key, force_refresh)

    def get_race_control(
        self, session_key: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch race control messages (SC/VSC/flags) for a session."""
        return self._get_session_data(
            "race_control", session_key, force_refresh, allow_404=True
        )
