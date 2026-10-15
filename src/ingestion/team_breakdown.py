"""Break down one team's matches by competition-season and manager."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    ap.add_argument("--inv-dir", type=Path, default=Path("data/processed/inventory"))
    a = ap.parse_args()

    m = pd.read_csv(a.inv_dir / "match_inventory.csv")
    tm = m[(m.home_team_id == a.team_id) | (m.away_team_id == a.team_id)]
    wanted = set(tm.match_id)

    print(f"Total matches: {len(tm)}\n")
    print("=== By competition and season ===")
    print(
        tm.groupby(["competition_name", "season_name"]).size()
        .rename("n_matches").reset_index().to_string(index=False)
    )

    # Managers live in the raw match files, so read those
    managers = Counter()
    sample_keys = None
    for src in tm.source_file.unique():
        for match in json.load(open(a.data_dir / src, encoding="utf-8")):
            if match["match_id"] not in wanted:
                continue
            side = "home_team" if match["home_team"]["home_team_id"] == a.team_id else "away_team"
            if sample_keys is None:
                sample_keys = sorted(match[side].keys())
            for mg in match[side].get("managers") or []:
                managers[(mg.get("name"), match["season"]["season_name"])] += 1

    print("\nKeys on the team block (to confirm where managers live):", sample_keys)
    print("\n=== Managers by season (matches) ===")
    for (name, season), n in sorted(managers.items(), key=lambda x: (x[0][1], -x[1])):
        print(f"{season:10s} {name}: {n}")
    if not managers:
        print("No manager info found; check the keys line above.")


if __name__ == "__main__":
    main()