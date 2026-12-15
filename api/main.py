"""FastAPI application factory, lifespan management, middleware, and route handlers."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request, Response, status
from fastapi import Path as ApiPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from api.cache import PredictionCache, create_redis_client
from api.config import ApiSettings, get_settings
from api.schemas import (
    HealthResponse,
    RacePredictionResponse,
    RacesResponse,
    RaceStrategyResponse,
    RaceTimelineResponse,
)
from api.service import (
    InvalidLapError,
    ModelUnavailableError,
    RaceNotFoundError,
    check_db_health,
    get_race_predictions,
    get_race_strategy,
    get_race_timeline,
    list_races,
)
from ingestion.db import create_db_engine, init_db
from ml import RaceOutcomeModels, load_models

_UNSET: Any = object()
_EXTRA_LOG_FIELDS = ("method", "path", "status_code", "duration_ms", "cache")
RaceIdPath = Annotated[str, ApiPath(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")]


class _JsonLogFormatter(logging.Formatter):
    """Emit structured JSON log lines with request timing and cache metadata."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _EXTRA_LOG_FIELDS:
            val = getattr(record, field, None)
            if val is not None:
                payload[field] = val
        return json.dumps(payload)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured JSON logging for the api logger without duplicate handlers."""
    api_logger = logging.getLogger("api")
    api_logger.setLevel(level)
    if not api_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonLogFormatter())
        api_logger.addHandler(handler)
    return api_logger


def _get_engine(request: Request) -> Engine:
    return request.app.state.db_engine


def _get_cache(request: Request) -> PredictionCache:
    return request.app.state.cache


def _get_model_bundle(request: Request) -> RaceOutcomeModels | None:
    return request.app.state.model_bundle


EngineDep = Annotated[Engine, Depends(_get_engine)]
CacheDep = Annotated[PredictionCache, Depends(_get_cache)]
ModelDep = Annotated[RaceOutcomeModels | None, Depends(_get_model_bundle)]


def _init_schema_with_retry(
    db_engine: Engine,
    logger: logging.Logger,
    *,
    attempts: int = 3,
    delay_seconds: float = 0.5,
) -> bool:
    """Attempt schema initialization with brief retries; return whether schema is ready."""
    for attempt in range(1, attempts + 1):
        try:
            init_db(db_engine)
            return True
        except SQLAlchemyError as exc:
            logger.warning(
                "Schema initialization attempt %d/%d failed: %s",
                attempt,
                attempts,
                exc,
            )
            if attempt < attempts:
                time.sleep(delay_seconds)
    return False


def create_app(
    settings: ApiSettings | None = None,
    *,
    engine: Any = _UNSET,
    cache: Any = _UNSET,
    model_bundle: Any = _UNSET,
) -> FastAPI:
    """Construct the FastAPI application with startup-loaded resources and routes."""
    cfg = settings or get_settings()
    api_logger = configure_logging()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        owns_engine = engine is _UNSET
        db_engine = create_db_engine(cfg.database_url) if owns_engine else engine
        schema_initialized = True
        if owns_engine and db_engine is not None:
            schema_initialized = _init_schema_with_retry(db_engine, api_logger)

        owns_cache = cache is _UNSET
        if owns_cache:
            pred_cache = PredictionCache(
                create_redis_client(cfg.redis_url),
                ttl_seconds=cfg.cache_ttl_seconds,
            )
        elif cache is None:
            pred_cache = PredictionCache(None, ttl_seconds=cfg.cache_ttl_seconds)
        else:
            pred_cache = cache

        if model_bundle is _UNSET:
            if cfg.model_path.exists():
                loaded_bundle = load_models(cfg.model_path)
                api_logger.info("Loaded model artifact from %s", cfg.model_path)
            else:
                loaded_bundle = None
                api_logger.warning("Model artifact not found at %s", cfg.model_path)
        else:
            loaded_bundle = model_bundle

        app_instance.state.settings = cfg
        app_instance.state.db_engine = db_engine
        app_instance.state.schema_initialized = schema_initialized
        app_instance.state.cache = pred_cache
        app_instance.state.model_bundle = loaded_bundle

        try:
            yield
        finally:
            if owns_cache and pred_cache is not None:
                pred_cache.close()
            if owns_engine and db_engine is not None:
                db_engine.dispose()

    app = FastAPI(
        title=cfg.app_title,
        version=cfg.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def timing_middleware(request: Request, call_next: Any) -> Response:
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            api_logger.exception(
                "request_failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "duration_ms": duration_ms,
                },
            )
            raise
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
        api_logger.info(
            "request_completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "cache": response.headers.get("X-Cache"),
            },
        )
        return response

    @app.exception_handler(RaceNotFoundError)
    async def handle_race_not_found(_request: Request, exc: RaceNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @app.exception_handler(InvalidLapError)
    async def handle_invalid_lap(_request: Request, exc: InvalidLapError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(ModelUnavailableError)
    async def handle_model_unavailable(
        _request: Request, exc: ModelUnavailableError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(
        request: Request,
        db_engine: EngineDep,
        pred_cache: CacheDep,
        bundle: ModelDep,
        strict: bool = False,
    ) -> HealthResponse | JSONResponse:
        schema_ready = bool(getattr(request.app.state, "schema_initialized", True))
        if not schema_ready and db_engine is not None:
            try:
                init_db(db_engine)
                request.app.state.schema_initialized = True
                schema_ready = True
            except SQLAlchemyError as exc:
                api_logger.warning("Deferred schema initialization failed: %s", exc)
        db_ok = schema_ready and (check_db_health(db_engine) if db_engine is not None else False)
        redis_ok = pred_cache.ping() if pred_cache is not None else False
        model_loaded = bundle is not None
        overall = "ok" if (db_ok and model_loaded) else "degraded"
        payload = HealthResponse(
            status=overall,
            database="ok" if db_ok else "unavailable",
            redis="ok" if redis_ok else "unavailable",
            model_loaded=model_loaded,
            model_version=bundle.version if bundle is not None else None,
        )
        if not db_ok or (strict and not model_loaded):
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(mode="json"),
            )
        return payload

    @app.get("/races", response_model=RacesResponse, tags=["races"])
    def races(
        db_engine: EngineDep,
        season: Annotated[int | None, Query(ge=1950, le=2100)] = None,
    ) -> RacesResponse:
        return list_races(db_engine, season=season)

    @app.get("/races/{race_id}/predictions", response_model=RacePredictionResponse, tags=["races"])
    def race_predictions(
        race_id: RaceIdPath,
        response: Response,
        db_engine: EngineDep,
        pred_cache: CacheDep,
        bundle: ModelDep,
        lap: Annotated[int, Query(ge=1)],
    ) -> RacePredictionResponse:
        payload, cache_hit = get_race_predictions(
            race_id=race_id,
            lap=lap,
            engine=db_engine,
            cache=pred_cache,
            model_bundle=bundle,
        )
        response.headers["X-Cache"] = "HIT" if cache_hit else "MISS"
        return payload

    @app.get("/races/{race_id}/timeline", response_model=RaceTimelineResponse, tags=["races"])
    def race_timeline(
        race_id: RaceIdPath,
        response: Response,
        db_engine: EngineDep,
        pred_cache: CacheDep,
        bundle: ModelDep,
    ) -> RaceTimelineResponse:
        payload, cache_hit = get_race_timeline(
            race_id=race_id,
            engine=db_engine,
            cache=pred_cache,
            model_bundle=bundle,
        )
        response.headers["X-Cache"] = "HIT" if cache_hit else "MISS"
        return payload

    @app.get("/races/{race_id}/strategy", response_model=RaceStrategyResponse, tags=["races"])
    def race_strategy(
        race_id: RaceIdPath,
        response: Response,
        db_engine: EngineDep,
        pred_cache: CacheDep,
    ) -> RaceStrategyResponse:
        payload, cache_hit = get_race_strategy(
            race_id=race_id,
            engine=db_engine,
            cache=pred_cache,
        )
        response.headers["X-Cache"] = "HIT" if cache_hit else "MISS"
        return payload

    return app


app = create_app()
