import type {
  RacesResponse,
  RaceStrategyResponse,
  RaceTimelineResponse,
} from "../types/api";

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (typeof configured === "string" && configured.trim().length > 0) {
    return configured.replace(/\/+$/, "");
  }
  return "/api";
}

async function fetchJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${getApiBaseUrl()}${path}`, {
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (typeof body.detail === "string" && body.detail.trim().length > 0) {
        detail = body.detail;
      }
    } catch (err: unknown) {
      if (signal?.aborted || (err instanceof Error && err.name === "AbortError")) {
        throw err;
      }
      // Non-JSON error body; keep status-based message
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function fetchRaces(
  season?: number | null,
  signal?: AbortSignal,
): Promise<RacesResponse> {
  const query = season != null ? `?season=${encodeURIComponent(String(season))}` : "";
  return fetchJson<RacesResponse>(`/races${query}`, signal);
}

export function fetchRaceTimeline(
  raceId: string,
  signal?: AbortSignal,
): Promise<RaceTimelineResponse> {
  return fetchJson<RaceTimelineResponse>(
    `/races/${encodeURIComponent(raceId)}/timeline`,
    signal,
  );
}

export function fetchRaceStrategy(
  raceId: string,
  signal?: AbortSignal,
): Promise<RaceStrategyResponse> {
  return fetchJson<RaceStrategyResponse>(
    `/races/${encodeURIComponent(raceId)}/strategy`,
    signal,
  );
}
