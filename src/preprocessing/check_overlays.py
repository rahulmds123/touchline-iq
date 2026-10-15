import pandas as pd
iv = pd.read_parquet("data/processed/presence/presence_intervals.parquet")
for mid, tid in [(68329, 217), (69144, 212), (69222, 1220), (70220, 217), (70263, 215)]:
    g = iv[(iv.match_id == mid) & (iv.team_id == tid)]
    for t in sorted(set(g.start_sec)):
        on = g[(g.start_sec <= t) & (g.end_sec > t)]
        if len(on) > 11:
            print(f"match {mid} team {tid} at {t}s: {len(on)} players on")
            print(on.sort_values("start_sec").tail(3)[["player_name", "start_sec", "end_sec"]].to_string(index=False))
            break


