import type { DriverPrediction, MetricMode } from "../types/api";
import { formatGap, formatPercent, getCompoundMeta } from "../utils/telemetry";

interface CurrentLapTableProps {
  predictions: DriverPrediction[];
  currentLap: number;
  metricMode: MetricMode;
}

export function CurrentLapTable({
  predictions,
  currentLap,
  metricMode,
}: CurrentLapTableProps) {
  const sorted = [...predictions].sort(
    (a, b) => b[metricMode] - a[metricMode] || (a.position ?? 999) - (b.position ?? 999),
  );
  const metricHeader = metricMode === "win_prob" ? "Win %" : "Podium %";
  const secondaryHeader = metricMode === "win_prob" ? "Podium %" : "Win %";

  return (
    <section className="panel table-panel" aria-label="Current lap driver standings">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Lap {currentLap} classification &amp; odds</h2>
          <p className="panel-subtitle">
            Sorted by live {metricMode === "win_prob" ? "win" : "podium"} probability
          </p>
        </div>
      </div>

      {sorted.length === 0 ? (
        <div className="empty-state">No driver predictions available at this lap.</div>
      ) : (
        <div className="table-scroll">
          <table className="timing-table">
            <thead>
              <tr>
                <th>Pos</th>
                <th>Driver</th>
                <th>Tyre</th>
                <th>Age</th>
                <th>Gap</th>
                <th>{metricHeader}</th>
                <th>{secondaryHeader}</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((driver, idx) => {
                const compound = getCompoundMeta(driver.tyre_compound);
                const primaryProb = driver[metricMode];
                const secondaryProb =
                  metricMode === "win_prob" ? driver.podium_prob : driver.win_prob;

                return (
                  <tr key={driver.driver_id} className={idx < 5 ? "is-contender" : ""}>
                    <td className="mono-value">
                      {driver.position != null ? `P${driver.position}` : "—"}
                    </td>
                    <td>
                      <div className="driver-cell">
                        <span className="driver-code">{driver.driver_code}</span>
                        <span className="driver-team">
                          {driver.constructor ?? driver.driver_name}
                        </span>
                      </div>
                    </td>
                    <td>
                      <span
                        className="compound-pill"
                        style={{
                          backgroundColor: compound.bg,
                          color: compound.fg,
                        }}
                        title={`${compound.label} (${driver.stops_made} stops)`}
                      >
                        {compound.shortLabel}
                      </span>
                    </td>
                    <td className="mono-value">
                      {driver.tyre_age != null ? `${driver.tyre_age}L` : "—"}
                    </td>
                    <td className="mono-value gap-cell">
                      {formatGap(driver.gap_to_leader, driver.position)}
                    </td>
                    <td className="prob-cell">
                      <div className="prob-stack">
                        <span className="mono-value">{formatPercent(primaryProb)}</span>
                        <span className="prob-bar-track" aria-hidden="true">
                          <span
                            className="prob-bar-fill"
                            style={{ width: `${Math.round(primaryProb * 100)}%` }}
                          />
                        </span>
                      </div>
                    </td>
                    <td className="mono-value muted-value">
                      {formatPercent(secondaryProb)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
