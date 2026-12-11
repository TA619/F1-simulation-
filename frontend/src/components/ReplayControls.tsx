import { Pause, Play, RotateCcw, SkipBack, SkipForward } from "lucide-react";

import type { LapTimelineEntry, ReplaySpeed } from "../types/api";

interface ReplayControlsProps {
  lapIndex: number;
  maxIndex: number;
  currentLap: number;
  totalLaps: number;
  currentEntry: LapTimelineEntry | null;
  isPlaying: boolean;
  speed: ReplaySpeed;
  onTogglePlay: () => void;
  onStepBack: () => void;
  onStepForward: () => void;
  onReset: () => void;
  onScrub: (index: number) => void;
  onSpeedChange: (speed: ReplaySpeed) => void;
}

const SPEED_OPTIONS: ReplaySpeed[] = [1, 2, 4, 8];

export function ReplayControls({
  lapIndex,
  maxIndex,
  currentLap,
  totalLaps,
  currentEntry,
  isPlaying,
  speed,
  onTogglePlay,
  onStepBack,
  onStepForward,
  onReset,
  onScrub,
  onSpeedChange,
}: ReplayControlsProps) {
  const hasMultipleLaps = maxIndex > 0;

  return (
    <section className="panel replay-bar" aria-label="Race replay controls">
      <div className="replay-transport">
        <button
          type="button"
          className="transport-btn transport-btn-primary"
          onClick={onTogglePlay}
          disabled={!hasMultipleLaps}
          aria-label={isPlaying ? "Pause replay" : "Play replay"}
        >
          {isPlaying ? <Pause size={16} /> : <Play size={16} />}
          <span>{isPlaying ? "Pause" : "Play"}</span>
        </button>

        <button
          type="button"
          className="transport-btn"
          onClick={onStepBack}
          disabled={lapIndex <= 0}
          aria-label="Previous lap"
        >
          <SkipBack size={15} />
        </button>

        <button
          type="button"
          className="transport-btn"
          onClick={onStepForward}
          disabled={lapIndex >= maxIndex}
          aria-label="Next lap"
        >
          <SkipForward size={15} />
        </button>

        <button
          type="button"
          className="transport-btn"
          onClick={onReset}
          disabled={lapIndex === 0 && !isPlaying}
          aria-label="Reset replay"
        >
          <RotateCcw size={15} />
        </button>
      </div>

      <div className="replay-scrubber">
        <div className="replay-lap-readout">
          <span className="mono-value">
            Lap {currentLap} / {totalLaps}
          </span>
          <div className="track-badges">
            {currentEntry?.safety_car_active && (
              <span className="status-badge badge-sc">Safety Car</span>
            )}
            {currentEntry?.vsc_active && (
              <span className="status-badge badge-vsc">Virtual SC</span>
            )}
            {currentEntry?.rain_flag && (
              <span className="status-badge badge-rain">Rain</span>
            )}
            {!currentEntry?.safety_car_active &&
              !currentEntry?.vsc_active &&
              !currentEntry?.rain_flag && (
                <span className="status-badge badge-green">Green Flag</span>
              )}
          </div>
        </div>

        <input
          type="range"
          className="lap-slider"
          aria-label="Replay lap"
          min={0}
          max={Math.max(0, maxIndex)}
          value={lapIndex}
          disabled={!hasMultipleLaps}
          onChange={(event) => onScrub(Number(event.target.value))}
        />
      </div>

      <div className="speed-group" role="group" aria-label="Replay speed">
        <span className="speed-label">Speed</span>
        {SPEED_OPTIONS.map((option) => (
          <button
            key={option}
            type="button"
            className={`speed-btn ${speed === option ? "is-active" : ""}`}
            aria-pressed={speed === option}
            onClick={() => onSpeedChange(option)}
          >
            {option}x
          </button>
        ))}
      </div>
    </section>
  );
}
