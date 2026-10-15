"""Minute grid: one row per team per <=60 s bin (bins never cross a period boundary).

Inputs: presence_intervals.parquet, score_events.parquet, inventory, event files
(for period lengths). All times are match-time seconds, as in presence.py.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.presence import PERIOD_START_CLOCK, period_lengths

log = logging.getLogger("grid")
BIN = 60.0


def period_bins(lengths: dict[int, float]):
    bins, offset = [], 0.0
    for p in sorted(lengths):
        if p > 4:
            continue
        length, k, s = lengths[p], 0, 0.0
        while s < length - 1e-6:
            bins.append((p, k, offset + s, offset + min(s + BIN, length)))
            k += 1
            s += BIN
        offset += length
    return bins


def mean_players(g: pd.DataFrame | None, bs: np.ndarray, be: np.ndarray) -> np.ndarray:
    if g is None:
        return np.full(len(bs), np.nan)
    s, e = g.start_sec.to_numpy(), g.end_sec.to_numpy()
    overlap = np.clip(np.minimum(e[None, :], be[:, None]) - np.maximum(s[None, :], bs[:, None]), 0, None)
    return overlap.sum(axis=1) / (be - bs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, nargs="*")
    ap.add_argument("--competition", type=str, default=None)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    ap.add_argument("--inv-dir", type=Path, default=Path("data/processed/inventory"))
    ap.add_argument("--presence", type=Path, default=Path("data/processed/presence/presence_intervals.parquet"))
    ap.add_argument("--score", type=Path, default=Path("data/processed/score/score_events.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/grid"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    m = pd.read_csv(a.inv_dir / "match_inventory.csv")
    if a.competition:
        m = m[m.competition_name == a.competition]
    if a.team_id:
        m = m[m.home_team_id.isin(a.team_id) | m.away_team_id.isin(a.team_id)]

    iv_g = {k: g for k, g in pd.read_parquet(a.presence).groupby(["match_id", "team_id"])}
    sc_g = {k: g for k, g in pd.read_parquet(a.score).groupby("match_id")}

    frames, no_presence = [], []
    for i, r in enumerate(m.itertuples(), 1):
        events = json.load(open(a.data_dir / "events" / f"{r.match_id}.json", encoding="utf-8"))
        b = pd.DataFrame(period_bins(period_lengths(events)),
                         columns=["period", "bin_in_period", "start_sec", "end_sec"])
        bs, be = b.start_sec.to_numpy(), b.end_sec.to_numpy()

        goals = sc_g.get(r.match_id)
        t_all = goals.time_sec.to_numpy() if goals is not None else np.array([])
        scorer = goals.scoring_team_id.to_numpy() if goals is not None else np.array([], dtype=int)
        idx = np.clip(np.searchsorted(bs, t_all, side="right") - 1, 0, len(bs) - 1)

        players = {}
        for tid in (r.home_team_id, r.away_team_id):
            g = iv_g.get((r.match_id, tid))
            if g is None:
                no_presence.append((r.match_id, tid))
            players[tid] = mean_players(g, bs, be)

        for tid, oid, home in ((r.home_team_id, r.away_team_id, True), (r.away_team_id, r.home_team_id, False)):
            is_for = scorer == tid
            in_for = np.bincount(idx[is_for], minlength=len(bs))
            in_ag = np.bincount(idx[~is_for], minlength=len(bs))
            df = b.copy()
            df["match_id"], df["team_id"], df["opponent_id"], df["is_home"] = r.match_id, tid, oid, home
            df["clock_minute"] = df.period.map(lambda p: PERIOD_START_CLOCK[p] / 60) + df.bin_in_period
            df["duration_sec"] = be - bs
            df["goals_for_in_bin"], df["goals_against_in_bin"] = in_for, in_ag
            df["score_for_start"] = np.cumsum(in_for) - in_for
            df["score_against_start"] = np.cumsum(in_ag) - in_ag
            df["score_diff_start"] = df.score_for_start - df.score_against_start
            df["players_own"], df["players_opp"] = players[tid], players[oid]
            df["player_diff"] = df.players_own - df.players_opp
            frames.append(df)
        if i % 100 == 0:
            log.info("%d/%d matches", i, len(m))

    grid = pd.concat(frames, ignore_index=True).merge(
        m[["match_id", "competition_name", "season_name", "match_date", "home_score", "away_score"]],
        on="match_id")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    grid.drop(columns=["home_score", "away_score"]).to_parquet(a.out_dir / "minute_grid.parquet", index=False)

    last = grid.sort_values("start_sec").groupby(["match_id", "team_id"]).tail(1)
    final_for = last.score_for_start + last.goals_for_in_bin
    official = np.where(last.is_home, last.home_score, last.away_score)
    bad_score = int((final_for.to_numpy() != official).sum())
    per_period = grid.groupby(["match_id", "team_id", "period"]).size()

    report = [
        f"Matches: {len(m)} | team-matches: {grid.groupby(['match_id', 'team_id']).ngroups} | grid rows: {len(grid)}",
        f"Bins per period (min / median / max): {per_period.min()} / {per_period.median()} / {per_period.max()}",
        f"Team-matches with no presence data: {len(no_presence)} {no_presence[:5]}",
        f"Final score from grid != official: {bad_score} team-matches",
        f"Bins with players_own > 11.01: {int((grid.players_own > 11.01).sum())} | NaN players: {int(grid.players_own.isna().sum())}",
        f"Bins where player counts differ (|diff| > 0.01): {(grid.player_diff.abs() > 0.01).mean():.2%}",
        f"Bins by score state at start (leading / level / trailing): "
        f"{int((grid.score_diff_start > 0).sum())} / {int((grid.score_diff_start == 0).sum())} / {int((grid.score_diff_start < 0).sum())}",
    ]
    print("\n".join(report))
    (a.out_dir / "grid_quality_report.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()