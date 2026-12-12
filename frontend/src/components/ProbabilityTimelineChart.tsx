import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { LapTimelineEntry, MetricMode } from "../types/api";
import { buildTimelineChartData } from "../utils/telemetry";

interface ProbabilityTimelineChartProps {
  laps: LapTimelineEntry[];
  currentLap: number;
  metricMode: MetricMode;
}

interface CustomTooltipPayloadItem {
  dataKey?: string | number;
  value?: number;
  color?: string;
}

interface CustomTooltipProps {
  active?: boolean;
  label?: number | string;
  payload?: CustomTooltipPayloadItem[];
}

function TimelineTooltip({ active, label, payload }: CustomTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  const topItems = [...payload]
    .filter((item) => typeof item.value === "number")
    .sort((a, b) => (b.value ?? 0) - (a.value ?? 0))
    .slice(0, 6);

  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-header">Lap {label}</div>
      <ul className="chart-tooltip-list">
        {topItems.map((item) => (
          <li key={String(item.dataKey)} className="chart-tooltip-row">
            <span className="chart-tooltip-driver">
              <span
                className="legend-swatch"
                style={{ backgroundColor: item.color ?? "#94A3B8" }}
              />
              {String(item.dataKey)}
            </span>
            <span className="mono-value">{(item.value ?? 0).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ProbabilityTimelineChart({
  laps,
  currentLap,
  metricMode,
}: ProbabilityTimelineChartProps) {
  const { rows, series } = buildTimelineChartData(laps, currentLap, metricMode);
  const topFive = series.filter((driver) => driver.isTopFive);
  const backgroundDrivers = series.filter((driver) => !driver.isTopFive);
  const isFirstVisibleLap = laps.length > 0 && currentLap <= laps[0].lap;
  const title =
    metricMode === "win_prob" ? "Win probability timeline" : "Podium probability timeline";

  return (
    <section className="panel chart-panel" aria-label={title}>
      <div className="panel-header">
        <div>
          <h2 className="panel-title">{title}</h2>
          <p className="panel-subtitle">
            Live progression through lap {currentLap} (top 5 highlighted)
          </p>
        </div>

        <ul className="top-legend" aria-label="Top 5 contenders">
          {topFive.map((driver) => (
            <li key={driver.driverId} className="legend-chip">
              <span
                className="legend-swatch"
                style={{ backgroundColor: driver.color }}
              />
              <span className="legend-code">{driver.driverCode}</span>
              <span className="mono-value legend-pct">
                {driver.currentProbPct.toFixed(1)}%
              </span>
            </li>
          ))}
        </ul>
      </div>

      {rows.length === 0 ? (
        <div className="empty-state">No lap probabilities available for this race.</div>
      ) : (
        <div className="chart-container">
          <ResponsiveContainer width="100%" height={330}>
            <LineChart
              data={rows}
              margin={{ top: 10, right: 18, left: -12, bottom: 4 }}
            >
              <CartesianGrid stroke="#232D3B" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="lap"
                stroke="#94A3B8"
                tick={{ fill: "#94A3B8", fontSize: 12 }}
                tickLine={false}
              />
              <YAxis
                domain={[0, 100]}
                stroke="#94A3B8"
                tick={{ fill: "#94A3B8", fontSize: 12 }}
                tickFormatter={(value: number) => `${value}%`}
                tickLine={false}
              />
              <Tooltip content={<TimelineTooltip />} />
              {currentLap > 0 && (
                <ReferenceLine
                  x={currentLap}
                  stroke="#FF2800"
                  strokeDasharray="4 4"
                  strokeWidth={1.75}
                />
              )}
              {backgroundDrivers.map((driver) => (
                <Line
                  key={driver.driverId}
                  type="monotone"
                  dataKey={driver.driverCode}
                  stroke={driver.color}
                  strokeWidth={1.25}
                  strokeOpacity={0.28}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
              {topFive.map((driver) => (
                <Line
                  key={driver.driverId}
                  type="monotone"
                  dataKey={driver.driverCode}
                  stroke={driver.color}
                  strokeWidth={2.5}
                  dot={
                    isFirstVisibleLap
                      ? { r: 3.5, strokeWidth: 0, fill: driver.color }
                      : false
                  }
                  activeDot={{ r: 4 }}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}
