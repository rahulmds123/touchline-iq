"""Check the event fields needed for per-bin style features, on a sample of matches."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

DATA = Path("data/raw/open-data/data")
m = pd.read_csv("data/processed/inventory/match_inventory.csv")
bar = m[(m.competition_name == "La Liga") & ((m.home_team_id == 217) | (m.away_team_id == 217))]
sample = bar.match_id.sample(40, random_state=0).tolist()

total, with_loc = Counter(), Counter()
pass_outcomes, pass_end, carry_end, n_pass, n_carry = Counter(), 0, 0, 0, 0
rows = []
for mid in sample:
    for e in json.load(open(DATA / "events" / f"{mid}.json", encoding="utf-8")):
        t = e["type"]["name"]
        total[t] += 1
        if "location" in e:
            with_loc[t] += 1
        if t == "Pass":
            n_pass += 1
            pass_end += "end_location" in e["pass"]
            pass_outcomes[(e["pass"].get("outcome") or {}).get("name", "(none = complete)")] += 1
            rows.append((mid, e["team"]["id"], e["period"], e["location"][0], e["pass"]["end_location"][0]))
        elif t == "Carry":
            n_carry += 1
            carry_end += "end_location" in e["carry"]

print(f"Matches sampled: {len(sample)}")
print("\nEvent types and share with a location:")
for t, n in total.most_common(14):
    print(f"  {t:18s} {n:6d}  location: {with_loc[t] / n:.0%}")
print(f"\nPasses with end_location: {pass_end}/{n_pass} | Carries with end_location: {carry_end}/{n_carry}")
print("Pass outcomes:", dict(pass_outcomes))

df = pd.DataFrame(rows, columns=["match_id", "team_id", "period", "x0", "x1"])
df["dx"] = df.x1 - df.x0
print("\nDirection check (mean pass start x and mean forward dx, by period):")
print(df[df.team_id == 217].groupby("period")[["x0", "dx"]].mean().round(1).to_string())
print("Opponents:")
print(df[df.team_id != 217].groupby("period")[["x0", "dx"]].mean().round(1).to_string())