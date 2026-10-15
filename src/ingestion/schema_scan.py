"""Scan one team's matches to confirm how substitutions, cards, periods and
lineup times are recorded, and whether lineup times agree with event times."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd


def mmss(s: str) -> int:
    mm, ss = s.split(":")[:2]
    return int(mm) * 60 + int(ss)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    ap.add_argument("--inv-dir", type=Path, default=Path("data/processed/inventory"))
    a = ap.parse_args()

    m = pd.read_csv(a.inv_dir / "match_inventory.csv")
    ids = m[(m.home_team_id == a.team_id) | (m.away_team_id == a.team_id)].match_id.tolist()

    start_r, end_r, outcomes, max_period, cards = Counter(), Counter(), Counter(), Counter(), Counter()
    off_diffs, on_diffs, period_mismatch, examples = [], [], 0, []

    for i, mid in enumerate(ids, 1):
        lineups = json.load(open(a.data_dir / "lineups" / f"{mid}.json", encoding="utf-8"))
        events = json.load(open(a.data_dir / "events" / f"{mid}.json", encoding="utf-8"))
        max_period[max(e["period"] for e in events)] += 1

        off, on = {}, {}
        for team in lineups:
            for p in team["lineup"]:
                pos = p.get("positions") or []
                for q in pos:
                    start_r[q.get("start_reason")] += 1
                    end_r[q.get("end_reason")] += 1
                if not pos:
                    continue
                if pos[-1].get("to"):
                    off[(team["team_id"], p["player_id"])] = (mmss(pos[-1]["to"]), pos[-1].get("to_period"))
                if pos[0].get("from") and pos[0].get("start_reason") != "Starting XI":
                    on[(team["team_id"], p["player_id"])] = mmss(pos[0]["from"])

        for e in events:
            for key in ("foul_committed", "bad_behaviour"):
                card = (e.get(key) or {}).get("card", {}).get("name")
                if card:
                    cards[(key, card)] += 1
            if e["type"]["name"] != "Substitution":
                continue
            outcomes[e["substitution"]["outcome"]["name"]] += 1
            ev_sec = e["minute"] * 60 + e["second"]
            k_off = (e["team"]["id"], e["player"]["id"])
            k_on = (e["team"]["id"], e["substitution"]["replacement"]["id"])
            if k_off in off:
                d = off[k_off][0] - ev_sec
                off_diffs.append(d)
                if off[k_off][1] != e["period"]:
                    period_mismatch += 1
                if abs(d) > 2:
                    examples.append((mid, e["player"]["name"], off[k_off][0], ev_sec, e["period"]))
            if k_on in on:
                on_diffs.append(on[k_on] - ev_sec)

    print(f"Matches scanned: {len(ids)}")
    print("\nHighest period per match:", dict(max_period))
    print("\nLineup start_reason:", dict(start_r))
    print("\nLineup end_reason:", dict(end_r))
    print("\nSubstitution outcomes:", dict(outcomes))
    print("\nCards found in events (field, card):", dict(cards) or "none found")

    for label, d in (("OFF", off_diffs), ("ON", on_diffs)):
        if d:
            within = sum(abs(x) <= 2 for x in d) / len(d)
            print(f"\nLineup-vs-event time ({label}): n={len(d)}, within 2s={within:.1%}, "
                  f"median diff={statistics.median(d)}s, max abs diff={max(abs(x) for x in d)}s")
    print("Period mismatches (OFF):", period_mismatch)
    print("Largest disagreements (match, player, lineup_sec, event_sec, period):")
    for ex in sorted(examples, key=lambda x: -abs(x[2] - x[3]))[:8]:
        print("  ", ex)


if __name__ == "__main__":
    main()