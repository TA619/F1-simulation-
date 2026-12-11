import type { MetricMode, RaceSummary } from "../types/api";

interface RaceSelectorProps {
  seasons: number[];
  selectedSeason: number;
  races: RaceSummary[];
  selectedRaceId: string;
  metricMode: MetricMode;
  isLoading: boolean;
  onSeasonChange: (season: number) => void;
  onRaceChange: (raceId: string) => void;
  onMetricModeChange: (mode: MetricMode) => void;
}

export function RaceSelector({
  seasons,
  selectedSeason,
  races,
  selectedRaceId,
  metricMode,
  isLoading,
  onSeasonChange,
  onRaceChange,
  onMetricModeChange,
}: RaceSelectorProps) {
  return (
    <div className="selector-bar" aria-label="Race selection controls">
      <label className="selector-field">
        <span className="selector-label">Season</span>
        <select
          aria-label="Season"
          className="selector-input"
          value={selectedSeason}
          disabled={isLoading || seasons.length === 0}
          onChange={(event) => onSeasonChange(Number(event.target.value))}
        >
          {seasons.map((year) => (
            <option key={year} value={year}>
              {year}
            </option>
          ))}
        </select>
      </label>

      <label className="selector-field selector-field-wide">
        <span className="selector-label">Grand Prix</span>
        <select
          aria-label="Grand Prix"
          className="selector-input"
          value={selectedRaceId}
          disabled={isLoading || races.length === 0}
          onChange={(event) => onRaceChange(event.target.value)}
        >
          {races.length === 0 ? (
            <option value="">No races available</option>
          ) : (
            races.map((race) => (
              <option key={race.race_id} value={race.race_id}>
                R{String(race.round).padStart(2, "0")} — {race.name}
              </option>
            ))
          )}
        </select>
      </label>

      <div className="metric-toggle" role="group" aria-label="Probability metric">
        <button
          type="button"
          className={`metric-btn ${metricMode === "win_prob" ? "is-active" : ""}`}
          aria-pressed={metricMode === "win_prob"}
          onClick={() => onMetricModeChange("win_prob")}
        >
          Win %
        </button>
        <button
          type="button"
          className={`metric-btn ${metricMode === "podium_prob" ? "is-active" : ""}`}
          aria-pressed={metricMode === "podium_prob"}
          onClick={() => onMetricModeChange("podium_prob")}
        >
          Podium %
        </button>
      </div>
    </div>
  );
}
