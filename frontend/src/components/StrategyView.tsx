import type { DriverStrategy } from "../types/api";
import { COMPOUND_ORDER, getCompoundMeta } from "../utils/telemetry";

interface StrategyViewProps {
  drivers: DriverStrategy[];
  totalLaps: number | null;
  currentLap: number;
}

export function StrategyView({ drivers, totalLaps, currentLap }: StrategyViewProps) {
  const maxStintEnd = drivers.reduce((maxLap, drv) => {
    const drvEnd = drv.stints.reduce((end, stint) => Math.max(end, stint.end_lap), 0);
    return Math.max(maxLap, drvEnd);
  }, 0);
  const raceLength = Math.max(1, totalLaps ?? 0, maxStintEnd);
  const cursorLeftPct =
    currentLap > 0 ? Math.min(100, Math.max(0, (currentLap / raceLength) * 100)) : null;

  return (
    <section className="panel strategy-panel" aria-label="Race tyre strategy view">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Tyre strategy &amp; stint history</h2>
          <p className="panel-subtitle">
            Horizontal stint intervals across {raceLength} scheduled laps
          </p>
        </div>

        <ul className="compound-legend" aria-label="Tyre compound legend">
          {COMPOUND_ORDER.map((name) => {
            const meta = getCompoundMeta(name);
            return (
              <li key={name} className="compound-legend-item">
                <span
                  className="legend-swatch"
                  style={{ backgroundColor: meta.bg }}
                />
                <span>{meta.label}</span>
              </li>
            );
          })}
        </ul>
      </div>

      {drivers.length === 0 ? (
        <div className="empty-state">No stint telemetry recorded for this race.</div>
      ) : (
        <div className="strategy-rows">
          {drivers.map((driver) => {
            const visibleStints =
              currentLap > 0
                ? driver.stints.filter((stint) => stint.start_lap <= currentLap)
                : driver.stints;
            const visibleStops =
              currentLap > 0
                ? driver.pit_stops.filter((stop) => stop.lap < currentLap).length
                : driver.total_stops;

            return (
              <div key={driver.driver_id} className="strategy-row">
                <div className="strategy-driver">
                  <span className="driver-code">{driver.driver_code}</span>
                  <span className="mono-value stops-count">
                    {visibleStops} {visibleStops === 1 ? "stop" : "stops"}
                  </span>
                </div>

                <div className="stint-track">
                  {visibleStints.map((stint) => {
                    const compound = getCompoundMeta(stint.compound);
                    const visibleEnd =
                      currentLap > 0 ? Math.min(stint.end_lap, currentLap) : stint.end_lap;
                    const spanLaps = Math.max(1, visibleEnd - stint.start_lap + 1);
                    const leftPct = Math.min(
                      98,
                      Math.max(0, ((stint.start_lap - 1) / raceLength) * 100),
                    );
                    const widthPct = Math.min(
                      100 - leftPct,
                      Math.max(2, (spanLaps / raceLength) * 100),
                    );
                    const showRange = widthPct >= 11;
                    return (
                      <div
                        key={`${driver.driver_id}-stint-${stint.stint}`}
                        className="stint-segment"
                        style={{
                          left: `${leftPct}%`,
                          width: `${widthPct}%`,
                          backgroundColor: compound.bg,
                          color: compound.fg,
                          borderColor: compound.border,
                        }}
                        title={`${driver.driver_code} Stint ${stint.stint}: ${compound.label} (L${stint.start_lap}–L${visibleEnd}, ${spanLaps} ${spanLaps === 1 ? "lap" : "laps"})`}
                      >
                        {showRange && (
                          <span className="stint-label mono-value">
                            {compound.shortLabel} {stint.start_lap}-{visibleEnd}
                          </span>
                        )}
                      </div>
                    );
                  })}

                  {cursorLeftPct != null && (
                    <div
                      className="strategy-lap-cursor"
                      style={{ left: `${cursorLeftPct}%` }}
                      aria-hidden="true"
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
