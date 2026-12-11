export type MetricMode = "win_prob" | "podium_prob";

export type ReplaySpeed = 1 | 2 | 4 | 8;

export interface RaceSummary {
  race_id: string;
  season: number;
  round: number;
  name: string;
  circuit: string;
  date: string;
  total_laps: number | null;
}

export interface RacesResponse {
  season: number | null;
  count: number;
  races: RaceSummary[];
}

export interface DriverPrediction {
  driver_id: string;
  driver_code: string;
  driver_name: string;
  constructor: string | null;
  position: number | null;
  grid_position: number | null;
  gap_to_leader: number | null;
  tyre_compound: string;
  tyre_age: number | null;
  stops_made: number;
  win_prob: number;
  podium_prob: number;
}

export interface LapTimelineEntry {
  lap: number;
  safety_car_active: boolean;
  vsc_active: boolean;
  rain_flag: boolean;
  predictions: DriverPrediction[];
}

export interface RaceTimelineResponse {
  race_id: string;
  name: string;
  season: number;
  round: number;
  total_laps: number | null;
  laps: LapTimelineEntry[];
}

export interface StintSummary {
  stint: number;
  compound: string;
  start_lap: number;
  end_lap: number;
  lap_count: number;
  tyre_age_start: number | null;
  tyre_age_end: number | null;
}

export interface PitStopEvent {
  lap: number;
  stop_number: number;
  compound_before: string | null;
  compound_after: string | null;
}

export interface DriverStrategy {
  driver_id: string;
  driver_code: string;
  driver_name: string;
  constructor: string | null;
  total_stops: number;
  stints: StintSummary[];
  pit_stops: PitStopEvent[];
}

export interface RaceStrategyResponse {
  race_id: string;
  name: string;
  season: number;
  round: number;
  total_laps: number | null;
  drivers: DriverStrategy[];
}
