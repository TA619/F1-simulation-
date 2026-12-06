# Engineering & Architecture Decisions

Log of technical decisions, alternatives considered, and trade-offs made while building `f1-race-insights`.

---

## ADR-001: Local Python Runtime (`3.14` vs `3.11`)
- **Context:** `Plan.md` specifies Python `3.11`, while the local development machine has Python `3.14.2` installed.
- **Decision:** Set `requires-python = ">=3.11"` in `pyproject.toml` and target `3.11` in CI/Docker for broad wheel stability while verifying local compatibility on `3.14.2`.
- **Alternatives Considered:** Installing a separate Python 3.11 toolchain immediately.
- **Trade-offs:** Keeps CI/production pinned to a battle-tested Python minor version (`3.11`) while avoiding unnecessary local environment friction if all packages install cleanly on `3.14.2`.

## ADR-002: PostgreSQL + Redis Backing Services
- **Context:** The pipeline needs relational storage for structured race/lap/weather tables (`races`, `drivers`, `laps`, `results`, `weather`) and low-latency reads for lap-by-lap replay endpoints.
- **Decision:** Use PostgreSQL as the source of truth and Redis as a read-through prediction cache keyed by `race_id:lap` (and full race timelines).
- **Alternatives Considered:** SQLite + in-process `lru_cache`.
- **Trade-offs:** Adds two containerized services in `compose.yaml`, in exchange for realistic production querying, SQL indexing, and measurable cold-vs-cached API latency benchmarks.

## ADR-003: `compose.yaml` Naming & Pinned Infrastructure Images
- **Context:** Phase 0 requires local PostgreSQL and Redis via Docker Compose.
- **Decision:** Use the modern Compose v2 canonical filename `compose.yaml` with pinned Alpine images (`postgres:16-alpine`, `redis:7-alpine`), native health checks (`pg_isready`, `redis-cli ping`), named volumes, and environment variable fallbacks rather than hardcoded secrets.
- **Alternatives Considered:** Legacy `docker-compose.yml` with unpinned `latest` tags.
- **Trade-offs:** Slightly different filename than the legacy reference in `Plan.md`, but fully compatible with `docker compose up` and avoids mutable `:latest` image drift.

## ADR-004: Strict Sequential Commits & Local Agent Tooling Exclusion
- **Context:** Clean commit history is an explicit project goal, and local AI/skill helpers live under `.agents/` and `ECC/`.
- **Decision:** Keep `.agents/`, `ECC/`, `skills-lock.json`, and raw `data/` in `.gitignore`, and ship each Phase 0 milestone as an isolated, sequential commit.
- **Alternatives Considered:** Committing `.agents/` or bundling all setup files into one commit.
- **Trade-offs:** Keeps the repository focused strictly on application code, tests, infrastructure, and documentation.

## ADR-005: Free Data Sourcing via Jolpica + OpenF1 APIs (`2023–2025` Scope)
- **Context:** `Plan.md` originally specified FastF1 (`livetiming.formula1.com`), which now returns `HTTP 401` without paid F1 TV authentication (`F1_USERNAME` / `F1_PASSWORD`).
- **Decision:** Lock the dataset to **2023–2025** (`71` races) using free, unauthenticated APIs: **Jolpica API** (`api.jolpi.ca/ergast/f1`) for schedules, results, `grid_position`, `constructor`, per-lap `position`/`lap_time_ms`, and `pitstops`, joined with **OpenF1 API** (`api.openf1.org/v1`) for tyre `stints`, `weather`, `race_control` (SC/VSC/Yellow/Red), and `pit` timestamps. Use chronological splits: **Train** `2023 + 2024 R1–R16` (39 races), **Validation** `2024 R17–R24` (8 races), **Held-out Test** `2025` (24 races).
- **Alternatives Considered:** Requiring a paid F1 TV subscription, or mixing 2018–2022 Jolpica-only rows (100% `NULL` tyre/weather/SC) with 2023–2025 rows.
- **Trade-offs:** Avoids severe 2018–2022 vs. 2023–2025 missing-feature distribution shift and keeps the entire pipeline 100% free and reproducible, at the cost of a 3-season (`71`-race) corpus instead of 7 seasons.
