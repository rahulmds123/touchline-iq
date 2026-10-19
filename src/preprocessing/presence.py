"""Per-player on-pitch intervals from StatsBomb lineups, in match-time seconds.

Match time = seconds of play since kick-off (stoppage time included, half-time
excluded). Period lengths come from the events file. The lineup clock restarts
at 45:00 in period 2, so every lineup time is converted using its period.
"""
from __future__ import annotations

import argparse #can change info from terminal 
import json
import logging #keeps tabs
from collections import Counter
from pathlib import Path

import pandas as pd

log = logging.getLogger("presence")

PERIOD_START_CLOCK = {1: 0, 2: 2700, 3: 5400, 4: 6300}  # match clock (s) at period start
SENDING_OFF = {"Red Card", "Second Yellow"}


def clock_to_sec(s: str) -> float:
    parts = s.split(":")#["45":"10"]
    return int(parts[0]) * 60 + float(parts[1]) #the math


def ts_to_sec(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def period_lengths(events: list[dict]) -> dict[int, float]:#[keys,values]
    lengths: dict[int, float] = {}
    for e in events:
        if e["type"]["name"] == "Half End" and e["period"] <= 4:
            lengths[e["period"]] = max(lengths.get(e["period"], 0.0), ts_to_sec(e["timestamp"]))
    return lengths


def to_match_time(period: int, clock_sec: float, lengths: dict[int, float]) -> float:
    before = sum(lengths.get(p, 0.0) for p in range(1, period))
    return before + (clock_sec - PERIOD_START_CLOCK[period])


def build_intervals(match_id: int, lineups: list[dict], lengths: dict[int, float]) -> list[dict]:
    total = sum(lengths.values())
    rows = []
    for team in lineups:
        for pl in team["lineup"]:
            segs = []
            for pos in pl.get("positions") or []:
                if pos["from_period"] > 4:  # penalty shootout
                    continue
                start = to_match_time(pos["from_period"], clock_to_sec(pos["from"]), lengths)
                if pos.get("to"):
                    end = to_match_time(pos["to_period"], clock_to_sec(pos["to"]), lengths)
                else:
                    end = total
                segs.append([start, min(end, total)])
            segs.sort()
            merged: list[list[float]] = []
            for s, e in segs:  # merge position changes; real gaps stay as gaps
                if merged and s <= merged[-1][1] + 1.0:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            for k, (s, e) in enumerate(merged):
                rows.append(
                    {
                        "match_id": match_id,
                        "team_id": team["team_id"],
                        "player_id": pl["player_id"],
                        "player_name": pl["player_name"],
                        "interval_no": k,
                        "start_sec": round(s, 1),
                        "end_sec": round(e, 1),
                    }
                )
    return rows


def sending_offs(match_id: int, events: list[dict], lengths: dict[int, float]) -> list[dict]:
    out = []
    for e in events:
        if e["period"] > 4:
            continue
        for key in ("foul_committed", "bad_behaviour"):
            card = ((e.get(key) or {}).get("card") or {}).get("name")
            if card in SENDING_OFF and "player" in e:
                t = sum(lengths.get(p, 0.0) for p in range(1, e["period"])) + ts_to_sec(e["timestamp"])
                out.append({"match_id": match_id, "team_id": e["team"]["id"],
                            "player_id": e["player"]["id"], "card": card, "time_sec": t})
    return out


def max_concurrent(g: pd.DataFrame) -> int:
    points = [(s, 1) for s in g.start_sec] + [(e, -1) for e in g.end_sec]
    points.sort()  # at equal times, exits sort before entries
    cur = peak = 0
    for _, d in points:
        cur += d
        peak = max(peak, cur)
    return peak
def apply_sending_offs(iv: pd.DataFrame, offs: list[dict]) -> pd.DataFrame:
    """Cut a sent-off player's intervals at the card time (lineups rarely record dismissals)."""
    iv = iv.copy()
    iv["sent_off"] = False
    drop = pd.Series(False, index=iv.index)
    for o in offs:
        mask = (iv.match_id == o["match_id"]) & (iv.player_id == o["player_id"])
        t = o["time_sec"]
        drop |= mask & (iv.start_sec >= t)
        cut = mask & (iv.start_sec < t) & (iv.end_sec > t)
        iv.loc[cut, "end_sec"] = round(t, 1)
        iv.loc[mask, "sent_off"] = True
    return iv[~drop].reset_index(drop=True)
def substitution_events(match_id: int, events: list[dict], lengths: dict[int, float]) -> list[dict]:
    out = []
    for e in events:
        if e["type"]["name"] != "Substitution" or e["period"] > 4:
            continue
        t = sum(lengths.get(p, 0.0) for p in range(1, e["period"])) + ts_to_sec(e["timestamp"])
        out.append({"match_id": match_id, "team_id": e["team"]["id"],
                    "off_id": e["player"]["id"],
                    "on_id": e["substitution"]["replacement"]["id"],
                    "time_sec": t})
    return out


def apply_substitutions(iv: pd.DataFrame, subs: list[dict], max_shift: float = 60.0):
    """Treat Substitution events as the authority for exits and arrivals."""
    iv = iv.copy()
    drop = pd.Series(False, index=iv.index)
    stats: Counter = Counter()
    for s in subs:
        t = s["time_sec"]
        base = iv.match_id == s["match_id"]

        off = base & (iv.player_id == s["off_id"])
        if not off.any():
            stats["departing player has no lineup interval"] += 1
        else:
            drop |= off & (iv.start_sec >= t)
            live = off & (iv.start_sec < t)
            if live.any():
                last = iv.loc[live, "end_sec"].idxmax()
                end = iv.at[last, "end_sec"]
                if end > t + 2.0:
                    stats["exit missing or late in lineup: cut at substitution"] += 1
                    iv.at[last, "end_sec"] = round(t, 1)
                elif end >= t - 2.0:
                    iv.at[last, "end_sec"] = round(t, 1)  # rounding alignment
                else:
                    stats["lineup exit >2s before substitution event (unchanged)"] += 1

        on = base & (iv.player_id == s["on_id"])
        if not on.any():
            stats["arriving player has no lineup interval"] += 1
        else:
            first = iv.loc[on, "start_sec"].idxmin()
            shift = iv.at[first, "start_sec"] - t
            if abs(shift) <= max_shift:
                if abs(shift) > 2.0:
                    stats["arrival moved to event time (>2s)"] += 1
                iv.at[first, "start_sec"] = round(t, 1)
            else:
                stats["arrival differs from event by >60s (unchanged)"] += 1
    return iv[~drop].reset_index(drop=True), stats


def normalise(iv: pd.DataFrame) -> pd.DataFrame:
    """Merge touching intervals, drop slivers, renumber interval_no."""
    out = []
    keys = ["match_id", "team_id", "player_id", "player_name"]
    for (mid, tid, pid, name), g in iv.sort_values("start_sec").groupby(keys, sort=False):
        merged: list[list[float]] = []
        for r in g.itertuples():
            if r.end_sec - r.start_sec < 0.5:
                continue
            if merged and r.start_sec <= merged[-1][1] + 1.0:
                merged[-1][1] = max(merged[-1][1], r.end_sec)
            else:
                merged.append([r.start_sec, r.end_sec])
        sent = bool(g.sent_off.any())
        for k, (s, e) in enumerate(merged):
            out.append({"match_id": mid, "team_id": tid, "player_id": pid, "player_name": name,
                        "interval_no": k, "start_sec": s, "end_sec": e, "sent_off": sent})
    return pd.DataFrame(out)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, nargs="*", help="only matches involving these teams (default: all)")
    ap.add_argument("--competition", type=str, default=None, help="e.g. 'La Liga' (default: all)")
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/open-data/data"))
    ap.add_argument("--inv-dir", type=Path, default=Path("data/processed/inventory"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/presence"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    m = pd.read_csv(a.inv_dir / "match_inventory.csv")
    if a.competition:
        m = m[m.competition_name == a.competition]
    if a.team_id:
        m = m[m.home_team_id.isin(a.team_id) | m.away_team_id.isin(a.team_id)]

    rows, offs, subs, failures = [], [], [], []
    for i, mid in enumerate(m.match_id, 1):
        try:
            lineups = json.load(open(a.data_dir / "lineups" / f"{mid}.json", encoding="utf-8"))
            events = json.load(open(a.data_dir / "events" / f"{mid}.json", encoding="utf-8"))
            lengths = period_lengths(events)
            if 1 not in lengths or 2 not in lengths:
                raise ValueError(f"missing Half End for period 1 or 2: {lengths}")
            rows += build_intervals(mid, lineups, lengths)
            offs += sending_offs(mid, events, lengths)
            subs += substitution_events(mid, events, lengths)
        except Exception as exc:  # report, never silently drop
            failures.append((mid, repr(exc)))
        if i % 100 == 0:
            log.info("%d/%d matches", i, len(m))

    iv_raw = pd.DataFrame(rows)
    iv_sub, sub_stats = apply_substitutions(iv_raw, subs)
    iv = normalise(apply_sending_offs(iv_sub, offs))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    iv.to_parquet(a.out_dir / "presence_intervals.parquet", index=False)

    peaks = {k: max_concurrent(g) for k, g in iv.groupby(["match_id", "team_id"])}
    kickoff = iv[iv.start_sec <= 0.5].groupby(["match_id", "team_id"]).size()
    gaps = (iv.groupby(["match_id", "player_id"]).interval_no.max() > 0).sum()
    last_end = iv_raw.groupby(["match_id", "player_id"]).end_sec.max()
    outcome: Counter = Counter()
    for o in offs:
        key = (o["match_id"], o["player_id"])
        if key not in last_end.index:
            outcome["no interval for player"] += 1
        else:
            d = last_end[key] - o["time_sec"]
            if abs(d) <= 5:
                outcome["raw lineup interval ends at card (+-5s)"] += 1
            elif d > 5:
                outcome["raw lineup: player still on pitch after card"] += 1
            else:
                outcome["raw lineup interval ended before card"] += 1

    over = [k for k, v in peaks.items() if v > 11]
    report = [
        f"Matches requested: {len(m)} | processed: {len(m) - len(failures)} | failed: {len(failures)}",
        *[f"  FAILED {mid}: {err}" for mid, err in failures[:10]],
        f"Substitution events: {len(subs)} | adjustments: {dict(sub_stats)}",
        f"Team-matches: {len(peaks)} | peak players on pitch >11: {len(over)} | <11: {sum(v < 11 for v in peaks.values())}",
        f"  first offenders (match_id, team_id) with >11: {over[:10]}",
        f"Players on pitch at kick-off per team-match: {dict(Counter(kickoff.values))}",
        f"Player-matches with a temporary absence (>1 interval): {gaps}",
        f"Sending-offs in events: {len(offs)} -> {dict(outcome)}",
        f"Players cut short by a sending-off: {int(iv.drop_duplicates(['match_id', 'player_id']).sent_off.sum())}",
    ]
    print("\n".join(report))
    (a.out_dir / "presence_quality_report.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()