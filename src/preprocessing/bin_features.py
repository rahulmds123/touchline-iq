"""Per-bin style features: counts of what each team did in each grid bin.

Every event is attributed to the team that performed it, and to the grid bin that
contains its start time (same match-time clock as presence.py / minute_grid.py).
Counts and sums only; rates are computed later using duration_sec.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.minute_grid import period_bins
from src.preprocessing.presence import period_lengths, ts_to_sec

log = logging.getLogger("features")
KEYS = ["match_id", "team_id", "period", "bin_in_period"]
GOAL = (120.0, 40.0)
THIRDS = ("own", "mid", "final")


def dist_to_goal(p) -> float:
    return math.hypot(GOAL[0] - p[0], GOAL[1] - p[1])


def in_box(p) -> bool:
    return p[0] >= 102 and 18 <= p[1] <= 62


def progressive(a, b) -> bool:
    d0, d1 = dist_to_goal(a), dist_to_goal(b)
    return (d0 - d1) >= 10 and d1 <= 0.75 * d0


def third(x: float) -> str:
    return THIRDS[0] if x < 40 else THIRDS[1] if x < 80 else THIRDS[2]


def event_features(e: dict) -> Counter:
    t = e["type"]["name"]
    f: Counter = Counter()
    if t == "Pass":
        p = e["pass"]
        a, b = e["location"], p["end_location"]
        complete = (p.get("outcome") or {}).get("name") is None
        f["passes"] += 1
        f["passes_complete"] += int(complete)
        f[f"pass_start_{third(a[0])}"] += 1
        f["pass_dx_sum"] += b[0] - a[0]
        f["pass_length_sum"] += p.get("length") or math.hypot(b[0] - a[0], b[1] - a[1])
        f["onball_sec"] += e.get("duration") or 0.0
        if complete and progressive(a, b):
            f["progressive_passes"] += 1
        if complete and in_box(b) and not in_box(a):
            f["box_entries_pass"] += 1
        if complete and b[0] >= 80 and a[0] < 80:
            f["final_third_entries_pass"] += 1
    elif t == "Carry":
        a, b = e["location"], e["carry"]["end_location"]
        f["carries"] += 1
        f["carry_dx_sum"] += b[0] - a[0]
        f["carry_dist_sum"] += math.hypot(b[0] - a[0], b[1] - a[1])
        f["onball_sec"] += e.get("duration") or 0.0
        if progressive(a, b):
            f["progressive_carries"] += 1
        if in_box(b) and not in_box(a):
            f["box_entries_carry"] += 1
        if b[0] >= 80 and a[0] < 80:
            f["final_third_entries_carry"] += 1
    elif t == "Shot":
        s = e["shot"]
        f["shots"] += 1
        f["shot_goals"] += int(s["outcome"]["name"] == "Goal")
        xg = s.get("statsbomb_xg")
        if xg is not None:
            f["xg_sum"] += xg
            f["shots_with_xg"] += 1
    elif t == "Pressure":
        f["pressures"] += 1
        f["pressures_opp_half"] += int(e["location"][0] >= 60)
    elif t == "Ball Recovery":
        f["recoveries"] += 1
        f["recoveries_opp_half"] += int(e["location"][0] >= 60)
    elif t == "Dispossessed":
        f["dispossessed"] += 1
    elif t == "Miscontrol":
        f["miscontrols"] += 1
    return f


def match_rows(match_id: int, events: list[dict]) -> tuple[list[dict], Counter]:
    lengths = period_lengths(events)
    bins = period_bins(lengths)
    bs = np.array([b[2] for b in bins])
    offset = {p: sum(lengths.get(q, 0.0) for q in range(1, p)) for p in lengths}
    agg: dict[tuple[int, int], Counter] = defaultdict(Counter)
    raw: Counter = Counter()
    for e in events:
        p = e["period"]
        if p > 4 or p not in lengths:
            continue
        name = e["type"]["name"]
        raw[name] += 1
        feats = event_features(e)
        if not feats:
            continue
        t = offset[p] + ts_to_sec(e["timestamp"])
        idx = int(np.clip(np.searchsorted(bs, t, side="right") - 1, 0, len(bs) - 1))
        while bins[idx][0] > p and idx > 0:  # event at the exact end of a period
            idx -= 1
        agg[(e["team"]["id"], idx)].update(feats)
    rows = [
        {"match_id": match_id, "team_id": tid, "period": bins[idx][0],
         "bin_in_period": bins[idx][1], **c}
        for (tid, idx), c in agg.items()
    ]
    return rows, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, nargs="*")
    ap.add_argument("--competition", type=str, default=None)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    ap.add_argument("--inv-dir", type=Path, default=Path("data/processed/inventory"))
    ap.add_argument("--grid", type=Path, default=Path("data/processed/grid/minute_grid.parquet"))
    ap.add_argument("--score", type=Path, default=Path("data/processed/score/score_events.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/features"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    m = pd.read_csv(a.inv_dir / "match_inventory.csv")
    if a.competition:
        m = m[m.competition_name == a.competition]
    if a.team_id:
        m = m[m.home_team_id.isin(a.team_id) | m.away_team_id.isin(a.team_id)]

    rows, raw_total = [], Counter()
    for i, mid in enumerate(m.match_id, 1):
        events = json.load(open(a.data_dir / "events" / f"{mid}.json", encoding="utf-8"))
        r, raw = match_rows(mid, events)
        rows += r
        raw_total.update(raw)
        if i % 100 == 0:
            log.info("%d/%d matches", i, len(m))

    feat = pd.DataFrame(rows)
    grid = pd.read_parquet(a.grid)
    grid = grid[grid.match_id.isin(m.match_id)][KEYS + ["duration_sec"]]
    lost = len(feat) - len(feat.merge(grid[KEYS], on=KEYS))
    cols = [c for c in feat.columns if c not in KEYS]
    out = grid.merge(feat, on=KEYS, how="left")
    out[cols] = out[cols].fillna(0)
    out["onball_share"] = (out.onball_sec / out.duration_sec).clip(upper=1.0)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out_dir / "bin_features.parquet", index=False)

    score = pd.read_parquet(a.score)
    score_goals = int(((score.match_id.isin(m.match_id)) & (score.kind == "shot")).sum())
    report = [
        f"Matches: {len(m)} | feature rows: {len(out)} | grid rows: {len(grid)} | feature rows not in grid: {lost}",
        f"Passes: raw {raw_total['Pass']} vs features {int(out.passes.sum())}",
        f"Carries: raw {raw_total['Carry']} vs features {int(out.carries.sum())}",
        f"Shots: raw {raw_total['Shot']} vs features {int(out.shots.sum())} | with xG: {int(out.shots_with_xg.sum())}",
        f"Shot goals: features {int(out.shot_goals.sum())} vs score timeline {score_goals}",
        f"Pass completion overall: {out.passes_complete.sum() / out.passes.sum():.1%}",
        f"Bins with zero passes: {(out.passes == 0).mean():.1%} | max on-ball share in a bin: {out.onball_share.max():.2f}",
    ]
    if a.team_id:
        tid = a.team_id[0]
        per = out.groupby(["match_id", "team_id"]).agg(
            passes=("passes", "sum"), shots=("shots", "sum"), xg=("xg_sum", "sum"),
            onball=("onball_sec", "sum"), dur=("duration_sec", "sum"))
        per["share"] = per.onball / per.dur
        for label, sel in (("focus team", per.index.get_level_values(1) == tid),
                           ("opponents", per.index.get_level_values(1) != tid)):
            s = per[sel]
            report.append(f"{label}: passes/match {s.passes.mean():.0f} | shots/match {s.shots.mean():.1f} | "
                          f"xG/match {s.xg.mean():.2f} | on-ball share {s.share.mean():.1%}")
    print("\n".join(report))
    (a.out_dir / "feature_quality_report.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()