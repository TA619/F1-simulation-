import type { LapTimelineEntry, MetricMode } from "../types/api";

export interface CompoundMeta {
  label: string;
  shortLabel: string;
  bg: string;
  fg: string;
  border: string;
}

export const COMPOUND_ORDER = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"] as const;

const COMPOUND_TABLE: Record<string, CompoundMeta> = {
  SOFT: {
    label: "Soft",
    shortLabel: "S",
    bg: "#E10600",
    fg: "#FFFFFF",
    border: "#FF4D47",
  },
  MEDIUM: {
    label: "Medium",
    shortLabel: "M",
    bg: "#F5C518",
    fg: "#111827",
    border: "#FDE047",
  },
  HARD: {
    label: "Hard",
    shortLabel: "H",
    bg: "#F1F5F9",
    fg: "#0F172A",
    border: "#CBD5E1",
  },
  INTERMEDIATE: {
    label: "Intermediate",
    shortLabel: "I",
    bg: "#22C55E",
    fg: "#052E16",
    border: "#4ADE80",
  },
  WET: {
    label: "Wet",
    shortLabel: "W",
    bg: "#38BDF8",
    fg: "#082F49",
    border: "#7DD3FC",
  },
};

const UNKNOWN_COMPOUND: CompoundMeta = {
  label: "Unknown",
  shortLabel: "?",
  bg: "#475569",
  fg: "#F8FAFC",
  border: "#64748B",
};

export const TOP_FIVE_PALETTE = [
  "#FF2800",
  "#38BDF8",
  "#F5C518",
  "#22C55E",
  "#C084FC",
] as const;

export const MUTED_LINE_COLOR = "#64748B";

export function getCompoundMeta(compound: string | null | undefined): CompoundMeta {
  if (!compound) {
    return UNKNOWN_COMPOUND;
  }
  return COMPOUND_TABLE[compound.toUpperCase()] ?? UNKNOWN_COMPOUND;
}

export function formatPercent(probability: number): string {
  const clamped = Math.max(0, Math.min(1, probability));
  return `${(clamped * 100).toFixed(1)}%`;
}

export function formatGap(gapSeconds: number | null, position: number | null): string {
  if (position === 1) {
    return "Leader";
  }
  if (gapSeconds == null || Number.isNaN(gapSeconds)) {
    return "—";
  }
  return `+${gapSeconds.toFixed(2)}s`;
}

export interface ChartDriverSeries {
  driverId: string;
  driverCode: string;
  driverName: string;
  currentProbPct: number;
  isTopFive: boolean;
  color: string;
}

export type TimelineChartRow = {
  lap: number;
} & Record<string, number | undefined>;

export function buildTimelineChartData(
  laps: LapTimelineEntry[],
  currentLap: number,
  metricMode: MetricMode,
): { rows: TimelineChartRow[]; series: ChartDriverSeries[] } {
  if (laps.length === 0) {
    return { rows: [], series: [] };
  }

  const activeEntry =
    laps.find((entry) => entry.lap === currentLap) ?? laps[0];

  const ranked = [...activeEntry.predictions].sort(
    (a, b) => b[metricMode] - a[metricMode],
  );

  const series: ChartDriverSeries[] = ranked.map((pred, idx) => {
    const isTopFive = idx < 5;
    return {
      driverId: pred.driver_id,
      driverCode: pred.driver_code,
      driverName: pred.driver_name,
      currentProbPct: Number((pred[metricMode] * 100).toFixed(1)),
      isTopFive,
      color: isTopFive ? TOP_FIVE_PALETTE[idx] : MUTED_LINE_COLOR,
    };
  });

  const rows: TimelineChartRow[] = laps.map((entry) => {
    const point: TimelineChartRow = { lap: entry.lap };
    if (entry.lap <= currentLap) {
      for (const pred of entry.predictions) {
        point[pred.driver_id] = Number((pred[metricMode] * 100).toFixed(1));
      }
    }
    return point;
  });

  return { rows, series };
}
