import type {
  DriverPrediction,
  LapTimelineEntry,
  RaceStrategyResponse,
  RaceSummary,
  RaceTimelineResponse,
} from "../types/api";

const SAMPLE_RACE: RaceSummary = {
  race_id: "2024_17",
  season: 2024,
  round: 17,
  name: "Azerbaijan Grand Prix",
  circuit: "Baku City Circuit",
  date: "2024-09-15",
  total_laps: 20,
};

interface SampleDriverSeed {
  driver_id: string;
  driver_code: string;
  driver_name: string;
  constructor: string;
  grid: number;
  pitLap: number;
}

const SAMPLE_DRIVERS: SampleDriverSeed[] = [
  {
    driver_id: "piastri",
    driver_code: "PIA",
    driver_name: "Oscar Piastri",
    constructor: "McLaren",
    grid: 2,
    pitLap: 8,
  },
  {
    driver_id: "leclerc",
    driver_code: "LEC",
    driver_name: "Charles Leclerc",
    constructor: "Ferrari",
    grid: 1,
    pitLap: 7,
  },
  {
    driver_id: "russell",
    driver_code: "RUS",
    driver_name: "George Russell",
    constructor: "Mercedes",
    grid: 5,
    pitLap: 9,
  },
  {
    driver_id: "norris",
    driver_code: "NOR",
    driver_name: "Lando Norris",
    constructor: "McLaren",
    grid: 15,
    pitLap: 14,
  },
  {
    driver_id: "verstappen",
    driver_code: "VER",
    driver_name: "Max Verstappen",
    constructor: "Red Bull Racing",
    grid: 6,
    pitLap: 6,
  },
  {
    driver_id: "alonso",
    driver_code: "ALO",
    driver_name: "Fernando Alonso",
    constructor: "Aston Martin",
    grid: 8,
    pitLap: 10,
  },
];

function buildSampleLaps(): LapTimelineEntry[] {
  const laps: LapTimelineEntry[] = [];

  for (let lap = 1; lap <= 20; lap += 1) {
    const rawWeights = SAMPLE_DRIVERS.map((drv) => {
      if (drv.driver_id === "leclerc") {
        return lap < 11 ? 0.56 - lap * 0.015 : Math.max(0.18, 0.42 - (lap - 11) * 0.028);
      }
      if (drv.driver_id === "piastri") {
        return lap < 11 ? 0.24 + lap * 0.025 : Math.min(0.76, 0.45 + (lap - 11) * 0.035);
      }
      if (drv.driver_id === "russell") {
        return lap >= 16 ? 0.14 : 0.09;
      }
      if (drv.driver_id === "norris") {
        return lap >= 12 ? 0.08 : 0.03;
      }
      if (drv.driver_id === "verstappen") {
        return 0.06;
      }
      return 0.02;
    });

    const sumW = rawWeights.reduce((acc, w) => acc + w, 0);
    const orderedScores = rawWeights.map((w, idx) => ({ idx, win: w / sumW }));
    const sortedByWin = [...orderedScores].sort((a, b) => b.win - a.win);
    const posByIdx = new Map<number, number>();
    sortedByWin.forEach((item, rank) => posByIdx.set(item.idx, rank + 1));

    const predictions: DriverPrediction[] = SAMPLE_DRIVERS.map((drv, idx) => {
      const winProb = Number((rawWeights[idx] / sumW).toFixed(4));
      const pos = posByIdx.get(idx) ?? idx + 1;
      const onHard = lap > drv.pitLap;
      return {
        driver_id: drv.driver_id,
        driver_code: drv.driver_code,
        driver_name: drv.driver_name,
        constructor: drv.constructor,
        position: pos,
        grid_position: drv.grid,
        gap_to_leader: pos === 1 ? 0 : Number(((pos - 1) * 1.45).toFixed(2)),
        tyre_compound: onHard ? "HARD" : "MEDIUM",
        tyre_age: onHard ? lap - drv.pitLap : lap,
        stops_made: onHard ? 1 : 0,
        win_prob: winProb,
        podium_prob: Number(Math.min(0.98, Math.max(0.04, winProb * 2.1 + 0.15)).toFixed(4)),
      };
    }).sort((a, b) => b.win_prob - a.win_prob);

    laps.push({
      lap,
      safety_car_active: lap >= 18,
      vsc_active: lap === 17,
      rain_flag: false,
      predictions,
    });
  }

  return laps;
}

export const SAMPLE_RACES: RaceSummary[] = [SAMPLE_RACE];

export const SAMPLE_TIMELINE: RaceTimelineResponse = {
  race_id: SAMPLE_RACE.race_id,
  name: SAMPLE_RACE.name,
  season: SAMPLE_RACE.season,
  round: SAMPLE_RACE.round,
  total_laps: SAMPLE_RACE.total_laps,
  laps: buildSampleLaps(),
};

export const SAMPLE_STRATEGY: RaceStrategyResponse = {
  race_id: SAMPLE_RACE.race_id,
  name: SAMPLE_RACE.name,
  season: SAMPLE_RACE.season,
  round: SAMPLE_RACE.round,
  total_laps: SAMPLE_RACE.total_laps,
  drivers: SAMPLE_DRIVERS.map((drv) => ({
    driver_id: drv.driver_id,
    driver_code: drv.driver_code,
    driver_name: drv.driver_name,
    constructor: drv.constructor,
    total_stops: 1,
    stints: [
      {
        stint: 1,
        compound: "MEDIUM",
        start_lap: 1,
        end_lap: drv.pitLap,
        lap_count: drv.pitLap,
        tyre_age_start: 1,
        tyre_age_end: drv.pitLap,
      },
      {
        stint: 2,
        compound: "HARD",
        start_lap: drv.pitLap + 1,
        end_lap: 20,
        lap_count: 20 - drv.pitLap,
        tyre_age_start: 1,
        tyre_age_end: 20 - drv.pitLap,
      },
    ],
    pit_stops: [
      {
        lap: drv.pitLap,
        stop_number: 1,
        compound_before: "MEDIUM",
        compound_after: "HARD",
      },
    ],
  })),
};
