import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import App from "./App";
import { fetchRaceTimeline } from "./api/client";
import { StrategyView } from "./components/StrategyView";
import type {
  RacesResponse,
  RaceStrategyResponse,
  RaceTimelineResponse,
} from "./types/api";
import { buildTimelineChartData } from "./utils/telemetry";

const MOCK_RACES: RacesResponse = {
  season: null,
  count: 2,
  races: [
    {
      race_id: "2023_01",
      season: 2023,
      round: 1,
      name: "Bahrain Grand Prix",
      circuit: "Bahrain International Circuit",
      date: "2023-03-05",
      total_laps: 3,
    },
    {
      race_id: "2024_17",
      season: 2024,
      round: 17,
      name: "Azerbaijan Grand Prix",
      circuit: "Baku City Circuit",
      date: "2024-09-15",
      total_laps: 3,
    },
  ],
};

function makeTimeline(raceId: string, name: string, season: number, round: number): RaceTimelineResponse {
  return {
    race_id: raceId,
    name,
    season,
    round,
    total_laps: 3,
    laps: [
      {
        lap: 1,
        safety_car_active: false,
        vsc_active: false,
        rain_flag: false,
        predictions: [
          {
            driver_id: "leclerc",
            driver_code: "LEC",
            driver_name: "Charles Leclerc",
            constructor: "Ferrari",
            position: 1,
            grid_position: 1,
            gap_to_leader: 0,
            tyre_compound: "MEDIUM",
            tyre_age: 1,
            stops_made: 0,
            win_prob: 0.62,
            podium_prob: 0.91,
          },
          {
            driver_id: "piastri",
            driver_code: "PIA",
            driver_name: "Oscar Piastri",
            constructor: "McLaren",
            position: 2,
            grid_position: 2,
            gap_to_leader: 1.25,
            tyre_compound: "MEDIUM",
            tyre_age: 1,
            stops_made: 0,
            win_prob: 0.38,
            podium_prob: 0.84,
          },
        ],
      },
      {
        lap: 2,
        safety_car_active: true,
        vsc_active: false,
        rain_flag: false,
        predictions: [
          {
            driver_id: "piastri",
            driver_code: "PIA",
            driver_name: "Oscar Piastri",
            constructor: "McLaren",
            position: 1,
            grid_position: 2,
            gap_to_leader: 0,
            tyre_compound: "HARD",
            tyre_age: 1,
            stops_made: 1,
            win_prob: 0.71,
            podium_prob: 0.94,
          },
          {
            driver_id: "leclerc",
            driver_code: "LEC",
            driver_name: "Charles Leclerc",
            constructor: "Ferrari",
            position: 2,
            grid_position: 1,
            gap_to_leader: 0.85,
            tyre_compound: "HARD",
            tyre_age: 2,
            stops_made: 1,
            win_prob: 0.29,
            podium_prob: 0.82,
          },
        ],
      },
      {
        lap: 3,
        safety_car_active: false,
        vsc_active: false,
        rain_flag: true,
        predictions: [
          {
            driver_id: "piastri",
            driver_code: "PIA",
            driver_name: "Oscar Piastri",
            constructor: "McLaren",
            position: 1,
            grid_position: 2,
            gap_to_leader: 0,
            tyre_compound: "INTERMEDIATE",
            tyre_age: 1,
            stops_made: 2,
            win_prob: 0.86,
            podium_prob: 0.97,
          },
          {
            driver_id: "leclerc",
            driver_code: "LEC",
            driver_name: "Charles Leclerc",
            constructor: "Ferrari",
            position: 2,
            grid_position: 1,
            gap_to_leader: 2.1,
            tyre_compound: "INTERMEDIATE",
            tyre_age: 1,
            stops_made: 2,
            win_prob: 0.14,
            podium_prob: 0.78,
          },
        ],
      },
    ],
  };
}

function makeStrategy(raceId: string, name: string, season: number, round: number): RaceStrategyResponse {
  return {
    race_id: raceId,
    name,
    season,
    round,
    total_laps: 3,
    drivers: [
      {
        driver_id: "piastri",
        driver_code: "PIA",
        driver_name: "Oscar Piastri",
        constructor: "McLaren",
        total_stops: 1,
        stints: [
          {
            stint: 1,
            compound: "MEDIUM",
            start_lap: 1,
            end_lap: 1,
            lap_count: 1,
            tyre_age_start: 1,
            tyre_age_end: 1,
          },
          {
            stint: 2,
            compound: "HARD",
            start_lap: 2,
            end_lap: 3,
            lap_count: 2,
            tyre_age_start: 1,
            tyre_age_end: 2,
          },
        ],
        pit_stops: [
          {
            lap: 1,
            stop_number: 1,
            compound_before: "MEDIUM",
            compound_after: "HARD",
          },
        ],
      },
    ],
  };
}

function installFetchMock() {
  return vi.spyOn(globalThis, "fetch").mockImplementation((input: RequestInfo | URL) => {
    const url = String(input);
    if (url.endsWith("/races")) {
      return Promise.resolve(new Response(JSON.stringify(MOCK_RACES), { status: 200 }));
    }
    if (url.includes("/races/2024_17/timeline")) {
      return Promise.resolve(
        new Response(
          JSON.stringify(makeTimeline("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
          { status: 200 },
        ),
      );
    }
    if (url.includes("/races/2024_17/strategy")) {
      return Promise.resolve(
        new Response(
          JSON.stringify(makeStrategy("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
          { status: 200 },
        ),
      );
    }
    if (url.includes("/races/2023_01/timeline")) {
      return Promise.resolve(
        new Response(
          JSON.stringify(makeTimeline("2023_01", "Bahrain Grand Prix", 2023, 1)),
          { status: 200 },
        ),
      );
    }
    if (url.includes("/races/2023_01/strategy")) {
      return Promise.resolve(
        new Response(
          JSON.stringify(makeStrategy("2023_01", "Bahrain Grand Prix", 2023, 1)),
          { status: 200 },
        ),
      );
    }
    return Promise.resolve(new Response(JSON.stringify({ detail: "Not found" }), { status: 404 }));
  });
}

describe("F1 Live Race Win Probability Dashboard", () => {
  it("loads races, fetches timeline & strategy once, and replays laps client-side", async () => {
    const fetchSpy = installFetchMock();
    const user = userEvent.setup();

    render(<App />);

    expect(await screen.findByText("Lap 1 / 3")).toBeInTheDocument();
    const table = screen.getByRole("table");
    const legend = screen.getByRole("list", { name: "Top 5 contenders" });
    expect(within(table).getByText("62.0%")).toBeInTheDocument();
    expect(within(legend).getByText("62.0%")).toBeInTheDocument();
    expect(screen.getByText("Green Flag")).toBeInTheDocument();
    expect(screen.getByText("Tyre strategy & stint history")).toBeInTheDocument();
    expect(fetchSpy).toHaveBeenCalledTimes(3);

    // Step forward to Lap 2 (Safety Car, no extra fetch)
    await user.click(screen.getByRole("button", { name: "Next lap" }));
    expect(screen.getByText("Lap 2 / 3")).toBeInTheDocument();
    expect(screen.getByText("Safety Car")).toBeInTheDocument();
    expect(within(table).getByText("71.0%")).toBeInTheDocument();
    expect(fetchSpy).toHaveBeenCalledTimes(3);

    // Toggle Podium % metric and change speed
    await user.click(screen.getByRole("button", { name: "Podium %" }));
    expect(screen.getByRole("button", { name: "Podium %" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByText("Podium probability timeline")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "4x" }));
    expect(screen.getByRole("button", { name: "4x" })).toHaveAttribute("aria-pressed", "true");

    // Step to Lap 3 (Rain flag), then reset and play automatically at 8x
    await user.click(screen.getByRole("button", { name: "Next lap" }));
    expect(screen.getByText("Lap 3 / 3")).toBeInTheDocument();
    expect(screen.getByText("Rain")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Reset replay" }));
    expect(screen.getByText("Lap 1 / 3")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "8x" }));
    await user.click(screen.getByRole("button", { name: "Play replay" }));
    expect(await screen.findByText("Lap 2 / 3")).toBeInTheDocument();
  });

  it("switches seasons and reloads the selected race timeline", async () => {
    installFetchMock();
    const user = userEvent.setup();

    render(<App />);
    expect(await screen.findByText("Lap 1 / 3")).toBeInTheDocument();

    const seasonSelect = screen.getByLabelText("Season");
    await user.selectOptions(seasonSelect, "2023");

    await waitFor(() => {
      expect(screen.getByText(/2023 Round 1 — Bahrain Grand Prix/)).toBeInTheDocument();
    });
  });

  it("displays actionable error state and lets user preview sample replay", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Backend offline"));
    const user = userEvent.setup();

    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load race data");
    await user.click(screen.getByRole("button", { name: "Load sample replay" }));

    expect(await screen.findByText("Lap 1 / 20")).toBeInTheDocument();
    expect(screen.getByText(/Viewing bundled sample telemetry/)).toBeInTheDocument();
  });

  it("reloads telemetry on Retry connection even when the first race id stays identical", async () => {
    let timelineAttempts = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/races")) {
        return Promise.resolve(new Response(JSON.stringify(MOCK_RACES), { status: 200 }));
      }
      if (url.includes("/races/2024_17/timeline")) {
        timelineAttempts += 1;
        if (timelineAttempts === 1) {
          return Promise.resolve(
            new Response(JSON.stringify({ detail: "Temporary telemetry failure" }), { status: 500 }),
          );
        }
        return Promise.resolve(
          new Response(
            JSON.stringify(makeTimeline("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      if (url.includes("/races/2024_17/strategy")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeStrategy("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response(null, { status: 404 }));
    });

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Temporary telemetry failure");
    await user.click(screen.getByRole("button", { name: "Retry connection" }));

    expect(await screen.findByText("Lap 1 / 3")).toBeInTheDocument();
    expect(timelineAttempts).toBe(2);
  });

  it("clears telemetry loading state when switching back to sample mode mid-flight", async () => {
    let failLive = false;
    vi.spyOn(globalThis, "fetch").mockImplementation((input: RequestInfo | URL) => {
      const url = String(input);
      if (!failLive) {
        return Promise.reject(new Error("Backend offline"));
      }
      if (url.endsWith("/races")) {
        return Promise.reject(new Error("Catalog unavailable"));
      }
      return new Promise<Response>(() => {
        // Intentionally pending telemetry request while user clicks Load sample replay
      });
    });

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole("alert")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Load sample replay" }));
    expect(await screen.findByText("Lap 1 / 20")).toBeInTheDocument();

    failLive = true;
    await user.click(screen.getByRole("button", { name: "Connect live API" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Catalog unavailable");

    await user.click(screen.getByRole("button", { name: "Load sample replay" }));
    expect(await screen.findByText("Lap 1 / 20")).toBeInTheDocument();
    expect(screen.queryByText("Loading race telemetry")).not.toBeInTheDocument();
  });

  it("rethrows fetch cancellation on error response bodies and sizes stint bars by lap span", async () => {
    const controller = new AbortController();
    const abortErr = new DOMException("The operation was aborted.", "AbortError");
    vi.spyOn(globalThis, "fetch").mockResolvedValue({
      ok: false,
      status: 500,
      json: () => {
        controller.abort();
        return Promise.reject(abortErr);
      },
    } as unknown as Response);

    await expect(fetchRaceTimeline("2024_17", controller.signal)).rejects.toMatchObject({
      name: "AbortError",
    });

    render(
      <StrategyView
        totalLaps={5}
        currentLap={5}
        drivers={[
          {
            driver_id: "ver",
            driver_code: "VER",
            driver_name: "Max Verstappen",
            constructor: "Red Bull",
            total_stops: 0,
            stints: [
              {
                stint: 1,
                compound: "SOFT",
                start_lap: 1,
                end_lap: 5,
                lap_count: 4,
                tyre_age_start: 1,
                tyre_age_end: 5,
              },
            ],
            pit_stops: [],
          },
        ]}
      />,
    );

    const stintBar = screen.getByTitle(/VER Stint 1: Soft \(L1–L5, 5 laps\)/);
    expect(stintBar).toHaveStyle({ left: "0%", width: "100%" });
  });

  it("preserves catalog error when concurrent telemetry succeeds and drops stale empty-catalog telemetry", async () => {
    let phase: "initial" | "retry_fail_catalog" | "retry_empty_catalog" = "initial";
    const deferred: { resolve: ((resp: Response) => void) | null } = { resolve: null };

    vi.spyOn(globalThis, "fetch").mockImplementation((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/races")) {
        if (phase === "initial") {
          return Promise.resolve(new Response(JSON.stringify(MOCK_RACES), { status: 200 }));
        }
        if (phase === "retry_fail_catalog") {
          return Promise.reject(new Error("Catalog refresh failed"));
        }
        return Promise.resolve(
          new Response(JSON.stringify({ season: null, count: 0, races: [] }), { status: 200 }),
        );
      }
      if (url.includes("/races/2024_17/timeline")) {
        if (phase === "initial") {
          return Promise.reject(new Error("Initial telemetry error"));
        }
        if (phase === "retry_empty_catalog") {
          return new Promise<Response>((resolve) => {
            deferred.resolve = resolve;
          });
        }
        return Promise.resolve(
          new Response(
            JSON.stringify(makeTimeline("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      if (url.includes("/races/2024_17/strategy")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeStrategy("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response(null, { status: 404 }));
    });

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Initial telemetry error");

    phase = "retry_fail_catalog";
    await user.click(screen.getByRole("button", { name: "Retry connection" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Catalog refresh failed");

    phase = "retry_empty_catalog";
    await user.click(screen.getByRole("button", { name: "Retry connection" }));
    expect(await screen.findByText("No races found in database")).toBeInTheDocument();

    deferred.resolve?.(
      new Response(
        JSON.stringify(makeTimeline("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
        { status: 200 },
      ),
    );
    await waitFor(() => {
      expect(screen.queryByText("Lap 1 / 3")).not.toBeInTheDocument();
    });
  });

  it("does not fetch sample race telemetry when exiting sample mode via Connect live API", async () => {
    let isOffline = true;
    const only2023Catalog: RacesResponse = {
      season: null,
      count: 1,
      races: [MOCK_RACES.races[0]],
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation((input: RequestInfo | URL) => {
        const url = String(input);
        if (isOffline) {
          return Promise.reject(new Error("Backend offline"));
        }
        if (url.endsWith("/races")) {
          return Promise.resolve(new Response(JSON.stringify(only2023Catalog), { status: 200 }));
        }
        if (url.includes("/races/2023_01/timeline")) {
          return Promise.resolve(
            new Response(
              JSON.stringify(makeTimeline("2023_01", "Bahrain Grand Prix", 2023, 1)),
              { status: 200 },
            ),
          );
        }
        if (url.includes("/races/2023_01/strategy")) {
          return Promise.resolve(
            new Response(
              JSON.stringify(makeStrategy("2023_01", "Bahrain Grand Prix", 2023, 1)),
              { status: 200 },
            ),
          );
        }
        return Promise.resolve(new Response(null, { status: 404 }));
      });

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole("alert")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Load sample replay" }));
    expect(await screen.findByText("Lap 1 / 20")).toBeInTheDocument();

    isOffline = false;
    await user.click(screen.getByRole("button", { name: "Connect live API" }));
    expect(await screen.findByText(/2023 Round 1 — Bahrain Grand Prix/)).toBeInTheDocument();
    expect(await screen.findByText("Lap 1 / 3")).toBeInTheDocument();

    const requestedUrls = fetchSpy.mock.calls.map(([req]) => String(req));
    expect(requestedUrls.some((url) => url.includes("/races/2024_17/"))).toBe(false);
  });

  it("clears stale telemetry error when catalog refreshes to empty", async () => {
    let returnEmpty = false;
    vi.spyOn(globalThis, "fetch").mockImplementation((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/races")) {
        if (returnEmpty) {
          return Promise.resolve(
            new Response(JSON.stringify({ season: null, count: 0, races: [] }), { status: 200 }),
          );
        }
        return Promise.resolve(new Response(JSON.stringify(MOCK_RACES), { status: 200 }));
      }
      if (url.includes("/races/2024_17/timeline")) {
        return Promise.reject(new Error("Telemetry timeout"));
      }
      if (url.includes("/races/2024_17/strategy")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeStrategy("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response(null, { status: 404 }));
    });

    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Telemetry timeout");
    returnEmpty = true;
    await user.click(screen.getByRole("button", { name: "Retry connection" }));

    expect(await screen.findByText("No races found in database")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("progressively reveals chart probabilities and tyre strategy only up to currentLap", () => {
    const timeline = makeTimeline("2024_17", "Azerbaijan Grand Prix", 2024, 17);
    const lap1Chart = buildTimelineChartData(timeline.laps, 1, "win_prob");

    expect(lap1Chart.rows).toHaveLength(3);
    expect(lap1Chart.rows[0].leclerc).toBe(62);
    expect(lap1Chart.rows[1].leclerc).toBeUndefined();
    expect(lap1Chart.rows[2].piastri).toBeUndefined();

    // Missing/zero currentLap falls back to laps[0] (never leaks final-lap rankings)
    const zeroLapChart = buildTimelineChartData(timeline.laps, 0, "win_prob");
    expect(zeroLapChart.series[0].driverId).toBe("leclerc");

    const lap2Chart = buildTimelineChartData(timeline.laps, 2, "win_prob");
    expect(lap2Chart.rows[1].piastri).toBe(71);
    expect(lap2Chart.rows[2].piastri).toBeUndefined();

    const strategy = makeStrategy("2024_17", "Azerbaijan Grand Prix", 2024, 17);
    const { rerender } = render(
      <StrategyView drivers={strategy.drivers} totalLaps={3} currentLap={1} />,
    );

    expect(screen.getByText("0 stops")).toBeInTheDocument();
    expect(screen.getByTitle(/PIA Stint 1: Medium \(L1–L1, 1 lap\)/)).toBeInTheDocument();
    expect(screen.queryByTitle(/PIA Stint 2/)).not.toBeInTheDocument();

    rerender(<StrategyView drivers={strategy.drivers} totalLaps={3} currentLap={2} />);
    expect(screen.getByText("1 stop")).toBeInTheDocument();
    expect(screen.getByTitle(/PIA Stint 2: Hard \(L2–L2, 1 lap\)/)).toBeInTheDocument();

    // Final 1-lap stint on a 70-lap race stays clamped within 100% width
    rerender(
      <StrategyView
        totalLaps={70}
        currentLap={70}
        drivers={[
          {
            driver_id: "ver",
            driver_code: "VER",
            driver_name: "Max Verstappen",
            constructor: "Red Bull",
            total_stops: 1,
            stints: [
              {
                stint: 1,
                compound: "SOFT",
                start_lap: 70,
                end_lap: 70,
                lap_count: 1,
                tyre_age_start: 1,
                tyre_age_end: 1,
              },
            ],
            pit_stops: [],
          },
        ]}
      />,
    );
    const lateStint = screen.getByTitle(/VER Stint 1: Soft \(L70–L70, 1 lap\)/);
    expect(lateStint).toHaveStyle({ left: "98%", width: "2%" });
  });

  it("preserves selected race when retrying telemetry after an error", async () => {
    let fail2023 = true;
    vi.spyOn(globalThis, "fetch").mockImplementation((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/races")) {
        return Promise.resolve(new Response(JSON.stringify(MOCK_RACES), { status: 200 }));
      }
      if (url.includes("/races/2024_17/timeline")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeTimeline("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      if (url.includes("/races/2024_17/strategy")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeStrategy("2024_17", "Azerbaijan Grand Prix", 2024, 17)),
            { status: 200 },
          ),
        );
      }
      if (url.includes("/races/2023_01/timeline")) {
        if (fail2023) {
          return Promise.reject(new Error("2023 telemetry offline"));
        }
        return Promise.resolve(
          new Response(
            JSON.stringify(makeTimeline("2023_01", "Bahrain Grand Prix", 2023, 1)),
            { status: 200 },
          ),
        );
      }
      if (url.includes("/races/2023_01/strategy")) {
        return Promise.resolve(
          new Response(
            JSON.stringify(makeStrategy("2023_01", "Bahrain Grand Prix", 2023, 1)),
            { status: 200 },
          ),
        );
      }
      return Promise.resolve(new Response(null, { status: 404 }));
    });

    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByText("Lap 1 / 3")).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText("Season"), "2023");
    expect(await screen.findByRole("alert")).toHaveTextContent("2023 telemetry offline");

    fail2023 = false;
    await user.click(screen.getByRole("button", { name: "Retry connection" }));
    expect(await screen.findByText(/2023 Round 1 — Bahrain Grand Prix/)).toBeInTheDocument();
    expect(await screen.findByText("Lap 1 / 3")).toBeInTheDocument();
  });
});
