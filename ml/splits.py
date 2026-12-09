"""Chronological season/round dataset splitting per ADR-005."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SUPPORTED_SEASONS = frozenset({2023, 2024, 2025})


@dataclass(frozen=True)
class DatasetSplits:
    """Strict chronological train, validation, and held-out test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def parse_race_id(race_id: str) -> tuple[int, int]:
    """Extract (season, round_num) from a 'YYYY_RR' race_id string."""
    parts = str(race_id).split("_", 1)
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid race_id format (expected YYYY_RR): {race_id!r}")
    return int(parts[0]), int(parts[1])


def _extract_season_round(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    if {"season", "round"}.issubset(df.columns):
        return df["season"].astype(int), df["round"].astype(int)
    parsed = df["race_id"].map(parse_race_id)
    seasons = parsed.map(lambda pair: pair[0]).astype(int)
    rounds = parsed.map(lambda pair: pair[1]).astype(int)
    return seasons, rounds


def split_by_chronology(df: pd.DataFrame) -> DatasetSplits:
    """Split dataset chronologically: 2023+2024 R1-16 train, 2024 R17-24 val, 2025 test."""
    if df.empty:
        return DatasetSplits(train=df.copy(), val=df.copy(), test=df.copy())

    seasons, rounds = _extract_season_round(df)
    unsupported = sorted(set(seasons.unique()) - SUPPORTED_SEASONS)
    if unsupported:
        raise ValueError(
            f"Unsupported seasons {unsupported}; ADR-005 restricts corpus to 2023-2025"
        )

    train_mask = (seasons == 2023) | ((seasons == 2024) & (rounds <= 16))
    val_mask = (seasons == 2024) & (rounds >= 17)
    test_mask = seasons == 2025

    train_df = df.loc[train_mask].copy().reset_index(drop=True)
    val_df = df.loc[val_mask].copy().reset_index(drop=True)
    test_df = df.loc[test_mask].copy().reset_index(drop=True)

    train_races = set(train_df["race_id"])
    val_races = set(val_df["race_id"])
    test_races = set(test_df["race_id"])
    if (train_races & val_races) or (train_races & test_races) or (val_races & test_races):
        raise ValueError("Data split leakage detected: overlapping race_id across splits")

    return DatasetSplits(train=train_df, val=val_df, test=test_df)
