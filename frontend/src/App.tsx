import { useCallback, useEffect, useRef, useState } from "react";

import { fetchRaceStrategy, fetchRaceTimeline, fetchRaces } from "./api/client";
import { CurrentLapTable } from "./components/CurrentLapTable";
import { ProbabilityTimelineChart } from "./components/ProbabilityTimelineChart";
import { RaceSelector } from "./components/RaceSelector";
import { ReplayControls } from "./components/ReplayControls";
import { StrategyView } from "./components/StrategyView";
import { SAMPLE_RACES, SAMPLE_STRATEGY, SAMPLE_TIMELINE } from "./data/sampleRace";
import { useRaceReplay } from "./hooks/useRaceReplay";
import type {
  MetricMode,
  RaceStrategyResponse,
  RaceSummary,
  RaceTimelineResponse,
} from "./types/api";

function getSeasonsDesc(races: RaceSummary[]): number[] {
  return [...new Set(races.map((r) => r.season))].sort((a, b) => b - a);
}

export function App() {
  const [allRaces, setAllRaces] = useState<RaceSummary[]>([]);
  const [selectedSeason, setSelectedSeason] = useState<number>(2024);
  const [selectedRaceId, setSelectedRaceId] = useState<string>("");
  const [metricMode, setMetricMode] = useState<MetricMode>("win_prob");

  const [timeline, setTimeline] = useState<RaceTimelineResponse | null>(null);
  const [strategy, setStrategy] = useState<RaceStrategyResponse | null>(null);

  const [isLoadingRaces, setIsLoadingRaces] = useState<boolean>(true);
  const [isLoadingRaceData, setIsLoadingRaceData] = useState<boolean>(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [telemetryError, setTelemetryError] = useState<string | null>(null);
  const [isSampleMode, setIsSampleMode] = useState<boolean>(false);
  const [reloadTick, setReloadTick] = useState<number>(0);
  const catalogRequestIdRef = useRef<number>(0);
  const telemetryRequestIdRef = useRef<number>(0);
  const errorMessage = catalogError ?? telemetryError;

  const loadRaceCatalog = useCallback((signal: AbortSignal) => {
    const requestId = ++catalogRequestIdRef.current;
    setIsLoadingRaces(true);
    setCatalogError(null);
    setIsSampleMode(false);

    fetchRaces(null, signal)
      .then((res) => {
        if (signal.aborted || requestId !== catalogRequestIdRef.current) {
          return;
        }
        setAllRaces(res.races);
        if (res.races.length === 0) {
          telemetryRequestIdRef.current += 1;
          setIsLoadingRaceData(false);
          setTelemetryError(null);
          setSelectedRaceId("");
          setTimeline(null);
          setStrategy(null);
          return;
        }
        const seasonsDesc = getSeasonsDesc(res.races);
        const initialSeason = seasonsDesc[0];
        const defaultRace = res.races.find((r) => r.season === initialSeason) ?? res.races[0];
        setSelectedRaceId((prevId) => {
          const preserved = prevId ? res.races.find((r) => r.race_id === prevId) : undefined;
          const target = preserved ?? defaultRace;
          setSelectedSeason(target.season);
          return target.race_id;
        });
      })
      .catch((err: unknown) => {
        if (
          signal.aborted ||
          requestId !== catalogRequestIdRef.current ||
          (err instanceof Error && err.name === "AbortError")
        ) {
          return;
        }
        const message =
          err instanceof Error ? err.message : "Unable to load race catalog from API.";
        setCatalogError(message);
      })
      .finally(() => {
        if (requestId === catalogRequestIdRef.current) {
          setIsLoadingRaces(false);
        }
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadRaceCatalog(controller.signal);
    return () => controller.abort();
  }, [loadRaceCatalog, reloadTick]);

  useEffect(() => {
    if (!selectedRaceId || isSampleMode) {
      setIsLoadingRaceData(false);
      if (!selectedRaceId) {
        setTelemetryError(null);
      }
      return undefined;
    }

    const requestId = ++telemetryRequestIdRef.current;
    const controller = new AbortController();
    setIsLoadingRaceData(true);
    setTelemetryError(null);

    Promise.all([
      fetchRaceTimeline(selectedRaceId, controller.signal),
      fetchRaceStrategy(selectedRaceId, controller.signal),
    ])
      .then(([tlResp, stratResp]) => {
        if (controller.signal.aborted || requestId !== telemetryRequestIdRef.current) {
          return;
        }
        setTelemetryError(null);
        setTimeline(tlResp);
        setStrategy(stratResp);
      })
      .catch((err: unknown) => {
        if (
          controller.signal.aborted ||
          requestId !== telemetryRequestIdRef.current ||
          (err instanceof Error && err.name === "AbortError")
        ) {
          return;
        }
        const message =
          err instanceof Error ? err.message : "Unable to load race telemetry timeline.";
        setTelemetryError(message);
        setTimeline(null);
        setStrategy(null);
      })
      .finally(() => {
        if (requestId === telemetryRequestIdRef.current) {
          setIsLoadingRaceData(false);
        }
      });

    return () => controller.abort();
  }, [selectedRaceId, isSampleMode, reloadTick]);

  const laps = timeline?.laps ?? [];
  const replay = useRaceReplay(laps);

  const seasons = getSeasonsDesc(allRaces);
  const seasonRaces = allRaces.filter((r) => r.season === selectedSeason);
  const activeRace = allRaces.find((r) => r.race_id === selectedRaceId) ?? null;

  function handleSeasonChange(season: number): void {
    setIsSampleMode(false);
    setTelemetryError(null);
    setSelectedSeason(season);
    const matching = allRaces.filter((r) => r.season === season);
    setSelectedRaceId(matching[0]?.race_id ?? "");
  }

  function handleRaceChange(raceId: string): void {
    setIsSampleMode(false);
    setTelemetryError(null);
    setSelectedRaceId(raceId);
  }

  function activateSamplePreview(): void {
    catalogRequestIdRef.current += 1;
    telemetryRequestIdRef.current += 1;
    setIsSampleMode(true);
    setIsLoadingRaces(false);
    setIsLoadingRaceData(false);
    setCatalogError(null);
    setTelemetryError(null);
    setAllRaces(SAMPLE_RACES);
    setSelectedSeason(SAMPLE_RACES[0].season);
    setSelectedRaceId(SAMPLE_RACES[0].race_id);
    setTimeline(SAMPLE_TIMELINE);
    setStrategy(SAMPLE_STRATEGY);
  }

  function retryLiveApi(): void {
    if (isSampleMode) {
      telemetryRequestIdRef.current += 1;
      setSelectedRaceId("");
      setTimeline(null);
      setStrategy(null);
    }
    setReloadTick((prev) => prev + 1);
  }

  const raceSubtitle = activeRace
    ? `${activeRace.season} Round ${activeRace.round} — ${activeRace.name} (${activeRace.circuit})`
    : "Select a Grand Prix to replay lap-by-lap win and podium probabilities";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <h1 className="brand-title">F1 Live Race Win Probability</h1>
          <p className="brand-meta">{raceSubtitle}</p>
        </div>

        <RaceSelector
          seasons={seasons}
          selectedSeason={selectedSeason}
          races={seasonRaces}
          selectedRaceId={selectedRaceId}
          metricMode={metricMode}
          isLoading={isLoadingRaces}
          onSeasonChange={handleSeasonChange}
          onRaceChange={handleRaceChange}
          onMetricModeChange={setMetricMode}
        />
      </header>

      {isSampleMode && (
        <div className="sample-banner" role="status">
          <span>
            Viewing bundled sample telemetry (2024 Azerbaijan GP, 20 laps). Connect the
            FastAPI backend and Postgres database to replay full race history.
          </span>
          <button type="button" className="action-btn" onClick={retryLiveApi}>
            Connect live API
          </button>
        </div>
      )}

      {errorMessage && (
        <section className="panel state-panel" role="alert">
          <h2 className="state-title">Could not load race data</h2>
          <p className="state-copy">
            {errorMessage}. Ensure the FastAPI server and PostgreSQL database are running, or
            load the bundled sample race to inspect the dashboard locally.
          </p>
          <div className="state-actions">
            <button type="button" className="action-btn action-btn-primary" onClick={retryLiveApi}>
              Retry connection
            </button>
            <button type="button" className="action-btn" onClick={activateSamplePreview}>
              Load sample replay
            </button>
          </div>
        </section>
      )}

      {!errorMessage && (isLoadingRaces || isLoadingRaceData) && (
        <section className="panel state-panel" aria-live="polite">
          <h2 className="state-title">Loading race telemetry</h2>
          <p className="state-copy">
            Fetching lap-by-lap probability timeline and tyre stint strategy...
          </p>
        </section>
      )}

      {!errorMessage && !isLoadingRaces && !isLoadingRaceData && allRaces.length === 0 && (
        <section className="panel state-panel">
          <h2 className="state-title">No races found in database</h2>
          <p className="state-copy">
            Run the ingestion backfill to populate races, or load the bundled sample race to
            explore the replay interface.
          </p>
          <div className="state-actions">
            <button type="button" className="action-btn" onClick={retryLiveApi}>
              Refresh catalog
            </button>
            <button
              type="button"
              className="action-btn action-btn-primary"
              onClick={activateSamplePreview}
            >
              Load sample replay
            </button>
          </div>
        </section>
      )}

      {!errorMessage && !isLoadingRaces && !isLoadingRaceData && timeline && (
        <>
          <ReplayControls
            lapIndex={replay.lapIndex}
            maxIndex={Math.max(0, laps.length - 1)}
            currentLap={replay.currentLap}
            totalLaps={replay.totalLaps}
            currentEntry={replay.currentEntry}
            isPlaying={replay.isPlaying}
            speed={replay.speed}
            onTogglePlay={replay.togglePlay}
            onStepBack={replay.stepBack}
            onStepForward={replay.stepForward}
            onReset={replay.resetReplay}
            onScrub={replay.scrubToIndex}
            onSpeedChange={replay.setSpeed}
          />

          <div className="telemetry-grid">
            <ProbabilityTimelineChart
              laps={laps}
              currentLap={replay.currentLap}
              metricMode={metricMode}
            />
            <CurrentLapTable
              predictions={replay.currentEntry?.predictions ?? []}
              currentLap={replay.currentLap}
              metricMode={metricMode}
            />
          </div>

          <StrategyView
            drivers={strategy?.drivers ?? []}
            totalLaps={strategy?.total_laps ?? timeline.total_laps}
            currentLap={replay.currentLap}
          />
        </>
      )}
    </div>
  );
}

export default App;
