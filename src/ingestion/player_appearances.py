"""Count appearances per player from lineup files, to find players with enough
matches and enough on/off variation for the player-impact analysis."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("appearances")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/inventory"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    rows = []
    for path in sorted((args.data_dir / "lineups").glob("*.json")):
        match_id = int(path.stem)
        with open(path, encoding="utf-8") as f:
            teams = json.load(f)
        for team in teams:
            for p in team.get("lineup", []):
                positions = p.get("positions") or []
                if not positions:  # named in squad but never played
                    continue
                first, last = positions[0], positions[-1]
                rows.append(
                    {
                        "match_id": match_id,
                        "team_id": team["team_id"],
                        "team_name": team["team_name"],
                        "player_id": p["player_id"],
                        "player_name": p["player_name"],
                        "started": first.get("start_reason") == "Starting XI",
                        "played_full": first.get("from") == "00:00" and last.get("to") is None,
                    }
                )

    app = pd.DataFrame(rows)
    app.to_csv(args.out_dir / "player_match_appearances.csv", index=False)

    team_matches = app.groupby("team_id").match_id.nunique().rename("team_matches")
    summary = (
        app.groupby(["team_id", "team_name", "player_id", "player_name"])
        .agg(appearances=("match_id", "nunique"),
             starts=("started", "sum"),
             full_matches=("played_full", "sum"))
        .reset_index()
        .merge(team_matches, on="team_id")
    )
    summary["partial_appearances"] = summary["appearances"] - summary["full_matches"]
    summary["share_of_team_matches"] = (summary["appearances"] / summary["team_matches"]).round(2)
    summary = summary.sort_values("appearances", ascending=False)
    summary.to_csv(args.out_dir / "player_summary.csv", index=False)

    log.info("Player-match rows: %d | players: %d", len(app), summary["player_id"].nunique())
    print(summary.head(30).to_string(index=False))


if __name__ == "__main__":
    main()