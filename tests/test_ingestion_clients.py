"""Unit tests for Jolpica and OpenF1 HTTP clients, pagination, caching, and retries."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from ingestion.clients import JolpicaClient, OpenF1Client


def _laps_page(lap_num: str, time_str: str) -> dict:
    return {
        "MRData": {
            "total": "2",
            "limit": "1",
            "RaceTable": {
                "Races": [
                    {
                        "Laps": [
                            {
                                "number": lap_num,
                                "Timings": [
                                    {"driverId": "ver", "position": "1", "time": time_str}
                                ],
                            }
                        ]
                    }
                ]
            },
        }
    }


def test_jolpica_pagination_respects_server_limit_and_caches(tmp_path: Path) -> None:
    """Paginate across multiple pages using MRData.limit and serve cached pages from disk."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset", "0"))
        calls.append(offset)
        payload = _laps_page("1", "1:20.0") if offset == 0 else _laps_page("2", "1:19.0")
        return httpx.Response(200, text=json.dumps(payload))

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = JolpicaClient(cache_dir=tmp_path, http_client=http_client)
        laps_first = client.get_laps(2023, 6)
        laps_second = client.get_laps(2023, 6)

    assert len(laps_first) == 2
    assert laps_first == laps_second
    assert calls == [0, 1]


def test_jolpica_pitstops_pagination(tmp_path: Path) -> None:
    """Merge pitstops across multiple paginated responses."""

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset", "0"))
        stop = "1" if offset == 0 else "2"
        payload = {
            "MRData": {
                "total": "2",
                "limit": "1",
                "RaceTable": {"Races": [{"PitStops": [{"driverId": "ver", "lap": stop}]}]},
            }
        }
        return httpx.Response(200, text=json.dumps(payload))

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = JolpicaClient(cache_dir=tmp_path, http_client=http_client)
        stops = client.get_pitstops(2023, 6)

    assert [s["lap"] for s in stops] == ["1", "2"]


def test_openf1_404_is_cached_and_does_not_retry(tmp_path: Path) -> None:
    """OpenF1 race_control 404 returns [] immediately and caches empty result on disk."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, json={"detail": "Not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenF1Client(cache_dir=tmp_path, http_client=http_client)
        assert client.get_race_control(9094) == []
        assert client.get_race_control(9094) == []

    assert calls == 1


def test_openf1_sessions_404_does_not_poison_cache(tmp_path: Path) -> None:
    """OpenF1 sessions 404 raises immediately without writing empty cache."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OpenF1Client(cache_dir=tmp_path, http_client=http_client)
        with pytest.raises(httpx.HTTPStatusError):
            client.get_race_sessions(2023)

    assert not (tmp_path / "2023" / "sessions_race.json").exists()


def test_non_retryable_4xx_fails_fast(tmp_path: Path) -> None:
    """Non-429 4xx responses must fail immediately without exponential backoff retries."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": "bad request"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = JolpicaClient(cache_dir=tmp_path, http_client=http_client)
        with pytest.raises(httpx.HTTPStatusError):
            client.get_schedule(2023)

    assert calls == 1


def test_429_and_corrupt_json_retry_recovery(tmp_path: Path) -> None:
    """Retry 429 and malformed JSON 200 responses, recovering from corrupt disk cache."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        if calls == 2:
            return httpx.Response(200, text="<html>bad gateway</html>")
        return httpx.Response(
            200, json={"MRData": {"RaceTable": {"Races": [{"round": "1"}]}}}
        )

    corrupt_path = tmp_path / "2023" / "schedule.json"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{corrupt json", encoding="utf-8")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = JolpicaClient(cache_dir=tmp_path, http_client=http_client)
        client.min_interval_s = 0.0
        races = client.get_schedule(2023)

    assert races == [{"round": "1"}]
    assert calls == 3
