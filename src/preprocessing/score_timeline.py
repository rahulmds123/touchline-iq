"""Goal timeline per match, validated against official final scores.

Goals: Shot events with outcome 'Goal' (periods 1-4 only; shootouts excluded)
plus own goals. Times are match-time seconds, the same clock as presence.py.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import pandas as pd

from src.preprocessing.presence import period_lengths, ts_to_sec

log = logging.getLogger("score")


def goal_events(match_id, events, lengths, home_id, away_id, own_goal_type):
    out = []
    for e in events:
        if e["period"] > 4:
            continue
        name = e["type"]["name"]
        scorer = kind = None
        if name == "Shot" and e["shot"]["outcome"]["name"] == "Goal":
            scorer, kind = e["team"]["id"], "shot"
        elif name == own_goal_type:
            if own_goal_type == "Own Goal For":
                scorer = e["team"]["id"]  # event logged for the team credited
            else:  # "Own Goal Against": event logged for the team that conceded
                scorer = away_id if e["team"]["id"] == home_id else home_id
            kind = "own_goal"
        if scorer is None:
            continue
        t = sum(lengths.get(p, 0.0) for p in range(1, e["period"])) + ts_to_sec(e["timestamp"])
        out.append(
            {
                "match_id": match_id,
                "event_id": e["id"],
                "period": e["period"],
                "minute": e["minute"],
                "time_sec": round(t, 1),
                "scoring_team_id": scorer,
                "kind": kind,
            }
        )
    return sorted(out, key=lambda r: r["time_sec"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, nargs="*")
    ap.add_argument("--competition", type=str, default=None)
    ap.add_argument("--own-goal-type", choices=["Own Goal For", "Own Goal Against"], default="Own Goal For")
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    ap.add_argument("--inv-dir", type=Path, default=Path("data/processed/inventory"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/score"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    m = pd.read_csv(a.inv_dir / "match_inventory.csv")
    if a.competition:
        m = m[m.competition_name == a.competition]
    if a.team_id:
        m = m[m.home_team_id.isin(a.team_id) | m.away_team_id.isin(a.team_id)]

    rows, mismatches, failures, kinds = [], [], [], Counter()
    for i, r in enumerate(m.itertuples(), 1):
        try:
            events = json.load(open(a.data_dir / "events" / f"{r.match_id}.json", encoding="utf-8"))
            lengths = period_lengths(events)
            goals = goal_events(r.match_id, events, lengths, r.home_team_id, r.away_team_id, a.own_goal_type)
        except Exception as exc:
            failures.append((r.match_id, repr(exc)))
            continue
        h = s = 0
        for g in goals:
            if g["scoring_team_id"] == r.home_team_id:
                h += 1
            else:
                s += 1
            kinds[g["kind"]] += 1
            rows.append({**g, "home_score_after": h, "away_score_after": s})
        if (h, s) != (int(r.home_score), int(r.away_score)):
            mismatches.append((r.match_id, f"{r.home_team_name} v {r.away_team_name}",
                               f"computed {h}-{s}", f"official {r.home_score}-{r.away_score}"))
        if i % 100 == 0:
            log.info("%d/%d matches", i, len(m))

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(a.out_dir / "score_events.parquet", index=False)

    report = [
        f"Own-goal rule: {a.own_goal_type}",
        f"Matches requested: {len(m)} | failed: {len(failures)}",
        *[f"  FAILED {mid}: {err}" for mid, err in failures[:10]],
        f"Goal events: {dict(kinds)}",
        f"Final-score mismatches vs official: {len(mismatches)}",
        *[f"  {x}" for x in mismatches[:15]],
    ]
    print("\n".join(report))
    (a.out_dir / "score_quality_report.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()