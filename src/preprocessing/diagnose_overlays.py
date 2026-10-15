"""Show who is on the pitch at each overlap, beside nearby Substitution events."""
import json
from pathlib import Path

import pandas as pd

from src.preprocessing.presence import period_lengths, ts_to_sec

DATA = Path("data/raw/open-data/data")
CASES = [(68329, 217), (69144, 212), (69222, 1220), (70220, 217), (70263, 215)]

iv = pd.read_parquet("data/processed/presence/presence_intervals.parquet")

for mid, tid in CASES:
    g = iv[(iv.match_id == mid) & (iv.team_id == tid)]
    t = next(
        (s for s in sorted(set(g.start_sec)) if ((g.start_sec <= s) & (g.end_sec > s)).sum() > 11),
        None,
    )
    if t is None:
        print(f"\n=== match {mid}, team {tid}: no overlap found ===")
        continue
    events = json.load(open(DATA / "events" / f"{mid}.json", encoding="utf-8"))
    lengths = period_lengths(events)
    print(f"\n=== match {mid}, team {tid}, overlap at {t}s ===")
    on = g[(g.start_sec <= t) & (g.end_sec > t)].sort_values("start_sec")
    print(on[["player_name", "start_sec", "end_sec"]].to_string(index=False))
    print("Substitution events for this team within 3 min:")
    for e in events:
        if e["type"]["name"] != "Substitution" or e["team"]["id"] != tid:
            continue
        et = sum(lengths.get(p, 0.0) for p in range(1, e["period"])) + ts_to_sec(e["timestamp"])
        if abs(et - t) <= 180:
            print(
                f"  {et:7.1f}s  off: {e['player']['name']} | "
                f"on: {e['substitution']['replacement']['name']} | {e['substitution']['outcome']['name']}"
            )