import { useEffect, useState } from "react";

import type { LapTimelineEntry, ReplaySpeed } from "../types/api";

interface UseRaceReplayResult {
  lapIndex: number;
  currentEntry: LapTimelineEntry | null;
  currentLap: number;
  totalLaps: number;
  isPlaying: boolean;
  speed: ReplaySpeed;
  setSpeed: (nextSpeed: ReplaySpeed) => void;
  togglePlay: () => void;
  stepBack: () => void;
  stepForward: () => void;
  resetReplay: () => void;
  scrubToIndex: (index: number) => void;
}

const BASE_TICK_MS = 800;

export function useRaceReplay(laps: LapTimelineEntry[]): UseRaceReplayResult {
  const [lapIndex, setLapIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<ReplaySpeed>(2);

  useEffect(() => {
    setLapIndex(0);
    setIsPlaying(false);
  }, [laps]);

  useEffect(() => {
    if (!isPlaying || laps.length <= 1) {
      return undefined;
    }

    const intervalMs = Math.max(100, Math.round(BASE_TICK_MS / speed));
    const timerId = window.setInterval(() => {
      setLapIndex((prev) => {
        if (prev >= laps.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        const next = prev + 1;
        if (next >= laps.length - 1) {
          setIsPlaying(false);
        }
        return next;
      });
    }, intervalMs);

    return () => window.clearInterval(timerId);
  }, [isPlaying, speed, laps.length]);

  const boundedIndex = Math.min(Math.max(0, lapIndex), Math.max(0, laps.length - 1));
  const currentEntry = laps[boundedIndex] ?? null;

  function togglePlay(): void {
    if (laps.length <= 1) {
      return;
    }
    if (!isPlaying && boundedIndex >= laps.length - 1) {
      setLapIndex(0);
    }
    setIsPlaying((prev) => !prev);
  }

  function stepBack(): void {
    setIsPlaying(false);
    setLapIndex((prev) => Math.max(0, prev - 1));
  }

  function stepForward(): void {
    setIsPlaying(false);
    setLapIndex((prev) => Math.min(Math.max(0, laps.length - 1), prev + 1));
  }

  function resetReplay(): void {
    setIsPlaying(false);
    setLapIndex(0);
  }

  function scrubToIndex(index: number): void {
    setIsPlaying(false);
    setLapIndex(Math.min(Math.max(0, index), Math.max(0, laps.length - 1)));
  }

  return {
    lapIndex: boundedIndex,
    currentEntry,
    currentLap: currentEntry?.lap ?? 0,
    totalLaps: laps.length > 0 ? laps[laps.length - 1].lap : 0,
    isPlaying,
    speed,
    setSpeed,
    togglePlay,
    stepBack,
    stepForward,
    resetReplay,
    scrubToIndex,
  };
}
