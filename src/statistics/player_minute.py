"""Minutes on/off the pitch per player for one competition-season.

Shows which players have enough time both on and off for an on/off analysis, and
separates 'off' time inside matches the player took part in (substitutions) from
'off' time in matches he did not appear in (injury, rotation, not yet signed).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", default="La Liga")
    ap.add_argument("--season", default="2015/2016")
    ap.add_argument("--min-on", type=float, default=600, help="minimum minutes on the pitch")
    ap.add_argument("--min-off-within", type=float, default=300,
                    help="minimum minutes off inside matches the player appeared in")
    ap.add_argument("--grid", type=Path, default=Path("data/processed/grid/minute_grid.parquet"))
    ap.add_argument("--presence", type=Path, default=Path("data/processed/presence/presence_intervals.parquet"))
    ap.add_argument("--inv", type=Path, default=Path("data/processed/inventory/match_inventory.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/analysis"))
    a = ap.parse_args()

    grid = pd.read_parquet(a.grid, columns=["match_id", "team_id", "duration_sec", "competition_name", "season_name"])
    grid = grid[(grid.competition_name == a.competition) & (grid.season_name == a.season)]
    tm = grid.groupby(["match_id", "team_id"], as_index=False).duration_sec.sum().rename(columns={"duration_sec": "match_sec"})

    iv = pd.read_parquet(a.presence)
    have = iv.merge(tm[["match_id", "team_id"]].drop_duplicates(), on=["match_id", "team_id"])
    print(f"{a.competition} {a.season}: {len(tm)} team-matches in grid | with presence data: "
          f"{have.groupby(['match_id', 'team_id']).ngroups}")

    iv = iv.merge(tm, on=["match_id", "team_id"])
    iv["on_sec"] = iv.end_sec - iv.start_sec
    pm = iv.groupby(["team_id", "player_id", "player_name", "match_id"], as_index=False).agg(
        on_sec=("on_sec", "sum"), match_sec=("match_sec", "first"))
    pm["off_sec"] = (pm.match_sec - pm.on_sec).clip(lower=0)
    pm["partial"] = pm.off_sec > 1

    per = pm.groupby(["team_id", "player_id", "player_name"], as_index=False).agg(
        matches_played=("match_id", "nunique"),
        partial_matches=("partial", "sum"),
        on_min=("on_sec", lambda s: s.sum() / 60),
        off_within_min=("off_sec", lambda s: s.sum() / 60),
        played_match_sec=("match_sec", "sum"))

    team_tot = tm.groupby("team_id").agg(team_matches=("match_id", "nunique"), team_sec=("match_sec", "sum")).reset_index()
    per = per.merge(team_tot, on="team_id")
    per["matches_missed"] = per.team_matches - per.matches_played
    per["off_between_min"] = (per.team_sec - per.played_match_sec) / 60
    per["off_total_min"] = per.off_within_min + per.off_between_min

    inv = pd.read_csv(a.inv)
    names = {**dict(zip(inv.home_team_id, inv.home_team_name)), **dict(zip(inv.away_team_id, inv.away_team_name))}
    per.insert(0, "team", per.team_id.map(names))
    per["qualifies_within"] = (per.on_min >= a.min_on) & (per.off_within_min >= a.min_off_within)
    per = per.drop(columns=["played_match_sec", "team_sec"]).round(1).sort_values(
        ["qualifies_within", "off_within_min"], ascending=False)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    per.to_csv(a.out_dir / "player_minutes.csv", index=False)

    print(f"\nPlayers: {len(per)} | with >= {a.min_on:.0f} min on AND >= {a.min_off_within:.0f} min off within played matches: "
          f"{int(per.qualifies_within.sum())}")
    print("\nQualifying players per team:")
    print(per[per.qualifies_within].groupby("team").size().sort_values(ascending=False).to_string())
    cols = ["team", "player_name", "matches_played", "partial_matches", "on_min",
            "off_within_min", "off_between_min", "matches_missed"]
    print("\nTop 25 by minutes off within played matches (among players with enough minutes on):")
    print(per[per.on_min >= a.min_on].sort_values("off_within_min", ascending=False).head(25)[cols].to_string(index=False))


if __name__ == "__main__":
    main()