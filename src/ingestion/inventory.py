"""Phase 1: inventory of StatsBomb Open Data.

Produces four CSVs describing what the dataset actually contains:
  match_inventory.csv, team_inventory.csv,
  competition_inventory.csv, file_coverage.csv
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("inventory")

EXPECTED_DIRS = ["matches", "events", "lineups", "three-sixty"]


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_structure(data_dir: Path) -> None:
    """Report the real repository layout instead of assuming it."""
    log.info("Contents of %s: %s", data_dir, sorted(p.name for p in data_dir.iterdir()))
    for name in EXPECTED_DIRS:
        if not (data_dir / name).exists():
            log.warning("Expected directory missing: %s", name)
    if not (data_dir / "competitions.json").exists():
        raise FileNotFoundError("competitions.json not found in data dir")


def build_match_inventory(data_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((data_dir / "matches").glob("*/*.json")):
        comp_id, season_id = int(path.parent.name), int(path.stem)
        for m in load_json(path):
            home, away = m.get("home_team", {}), m.get("away_team", {})
            rows.append(
                {
                    "match_id": m.get("match_id"),
                    "competition_id": comp_id,
                    "season_id": season_id,
                    "competition_name": m.get("competition", {}).get("competition_name"),
                    "season_name": m.get("season", {}).get("season_name"),
                    "match_date": m.get("match_date"),
                    "kick_off": m.get("kick_off"),
                    "home_team_id": home.get("home_team_id"),
                    "home_team_name": home.get("home_team_name"),
                    "away_team_id": away.get("away_team_id"),
                    "away_team_name": away.get("away_team_name"),
                    "home_score": m.get("home_score"),
                    "away_score": m.get("away_score"),
                    "match_status": m.get("match_status"),
                    "match_status_360": m.get("match_status_360"),
                    "source_file": str(path.relative_to(data_dir)),
                }
            )
    df = pd.DataFrame(rows)
    dupes = df["match_id"].duplicated().sum()
    if dupes:
        log.warning("%d duplicate match_id values found", dupes)
    return df


def build_file_coverage(data_dir: Path, matches: pd.DataFrame) -> pd.DataFrame:
    def exists(sub: str, match_id) -> bool:
        return (data_dir / sub / f"{match_id}.json").exists()

    cov = matches[["match_id", "competition_id", "season_id"]].copy()
    cov["has_events"] = cov["match_id"].map(lambda i: exists("events", i))
    cov["has_lineups"] = cov["match_id"].map(lambda i: exists("lineups", i))
    cov["has_360"] = cov["match_id"].map(lambda i: exists("three-sixty", i))
    return cov


def build_team_inventory(matches: pd.DataFrame) -> pd.DataFrame:
    keys = ["competition_id", "season_id", "competition_name", "season_name"]
    home = matches[keys + ["home_team_id", "home_team_name"]].rename(
        columns={"home_team_id": "team_id", "home_team_name": "team_name"}
    )
    away = matches[keys + ["away_team_id", "away_team_name"]].rename(
        columns={"away_team_id": "team_id", "away_team_name": "team_name"}
    )
    long = pd.concat([home, away], ignore_index=True)
    return (
        long.groupby(keys + ["team_id", "team_name"], dropna=False)
        .size()
        .reset_index(name="n_matches")
        .sort_values(["competition_name", "season_name", "n_matches"], ascending=[True, True, False])
    )


def build_competition_inventory(data_dir: Path, matches: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    comps = pd.json_normalize(load_json(data_dir / "competitions.json"))
    merged = matches.merge(cov[["match_id", "has_events", "has_lineups", "has_360"]], on="match_id")
    actual = (
        merged.groupby(["competition_id", "season_id"])
        .agg(
            n_matches_found=("match_id", "nunique"),
            n_with_events=("has_events", "sum"),
            n_with_lineups=("has_lineups", "sum"),
            n_with_360=("has_360", "sum"),
            first_match=("match_date", "min"),
            last_match=("match_date", "max"),
        )
        .reset_index()
    )
    return comps.merge(actual, on=["competition_id", "season_id"], how="outer")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/inventory"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    check_structure(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    matches = build_match_inventory(args.data_dir)
    cov = build_file_coverage(args.data_dir, matches)
    teams = build_team_inventory(matches)
    comps = build_competition_inventory(args.data_dir, matches, cov)

    matches.to_csv(args.out_dir / "match_inventory.csv", index=False)
    cov.to_csv(args.out_dir / "file_coverage.csv", index=False)
    teams.to_csv(args.out_dir / "team_inventory.csv", index=False)
    comps.to_csv(args.out_dir / "competition_inventory.csv", index=False)

    log.info("Matches: %d | Competition-seasons: %d | Distinct teams: %d",
             len(matches), len(comps), teams["team_id"].nunique())
    log.info("Matches with events: %d, lineups: %d, 360: %d",
             cov["has_events"].sum(), cov["has_lineups"].sum(), cov["has_360"].sum())
    log.info("Wrote 4 CSVs to %s", args.out_dir)


if __name__ == "__main__":
    main()