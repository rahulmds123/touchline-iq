"""Print the real structure of one match's lineup and event files."""
import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    a = ap.parse_args()

    lineups = json.load(open(a.data_dir / "lineups" / f"{a.match_id}.json", encoding="utf-8"))
    events = json.load(open(a.data_dir / "events" / f"{a.match_id}.json", encoding="utf-8"))

    print("=== LINEUP: a player who was substituted ===")
    found = False
    for team in lineups:
        for p in team["lineup"]:
            pos = p.get("positions") or []
            if pos and (pos[-1].get("to") or pos[0].get("start_reason") != "Starting XI"):
                print(team["team_name"], p["player_name"])
                print(json.dumps(pos, indent=1))
                found = True
                break
        if found:
            break

    print("\n=== EVENT TYPE COUNTS ===")
    counts = Counter(e["type"]["name"] for e in events)
    for name, n in counts.most_common():
        print(f"{n:5d}  {name}")

    print("\n=== EVENT TOP-LEVEL KEYS (first event) ===")
    print(sorted(events[0].keys()))

    for wanted in ["Substitution", "Starting XI", "Half Start", "Half End"]:
        ev = next((e for e in events if e["type"]["name"] == wanted), None)
        print(f"\n=== SAMPLE: {wanted} ===")
        print(json.dumps(ev, indent=1)[:1200] if ev else "none in this match")

    print("\n=== PERIODS PRESENT ===", sorted({e["period"] for e in events}))


if __name__ == "__main__":
    main()
