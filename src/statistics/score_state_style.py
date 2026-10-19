"""Descriptive analysis: how does one team's style change with score state?

Within-team comparison of trailing / leading vs level, standardised over 15-minute
match-time buckets, with a match-level bootstrap for uncertainty. Descriptive only:
no causal claim (score state is partly a result of how the team and opponent played).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["match_id", "team_id", "period", "bin_in_period"]
EDGES = [0, 15, 30, 45, 60, 75, 1000]
STATES = ["trailing", "level", "leading"]
METRICS = {
    "passes per min": ("passes", "mins"),
    "on-ball share": ("onball_sec", "duration_sec"),
    "mean pass dx (yards)": ("pass_dx_sum", "passes"),
    "final-third pass share": ("pass_start_final", "passes"),
    "progressive actions per min": ("prog", "mins"),
    "box entries per min": ("box", "mins"),
    "shots per min": ("shots", "mins"),
    "xG per min": ("xg_sum", "mins"),
    "pressures per min": ("pressures", "mins"),
    "opp-half pressure share": ("pressures_opp_half", "pressures"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-id", type=int, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--grid", type=Path, default=Path("data/processed/grid/minute_grid.parquet"))
    ap.add_argument("--features", type=Path, default=Path("data/processed/features/bin_features.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/analysis"))
    a = ap.parse_args()

    grid = pd.read_parquet(a.grid)[KEYS + ["clock_minute", "score_diff_start", "player_diff"]]
    df = pd.read_parquet(a.features).merge(grid, on=KEYS)
    n_all = int((df.team_id == a.team_id).sum())
    df = df[(df.team_id == a.team_id) & (df.player_diff.abs() <= 0.01)].copy()
    print(f"Team {a.team_id}: {len(df)} bins used of {n_all} (unequal-player bins removed)")

    df["state"] = np.select([df.score_diff_start < 0, df.score_diff_start == 0], ["trailing", "level"], "leading")
    cm = np.where(df.period == 1, np.minimum(df.clock_minute, 44.99), df.clock_minute)
    df["bucket"] = pd.cut(cm, EDGES, right=False, labels=False).astype(int)
    df["mins"] = df.duration_sec / 60
    df["prog"] = df.progressive_passes + df.progressive_carries
    df["box"] = df.box_entries_pass + df.box_entries_carry

    cols = sorted({c for pair in METRICS.values() for c in pair})
    col = {c: i for i, c in enumerate(cols)}
    matches = np.sort(df.match_id.unique())
    n = len(matches)
    df["mi"] = df.match_id.map({m: i for i, m in enumerate(matches)})
    df["si"] = df.state.map({s: i for i, s in enumerate(STATES)})
    g = df.groupby(["mi", "si", "bucket"])[cols].sum()
    arr = np.zeros((n, 3, len(EDGES) - 1, len(cols)))
    idx = g.index.to_frame().to_numpy()
    arr[idx[:, 0], idx[:, 1], idx[:, 2]] = g.to_numpy()

    print("\nSample by state:")
    for i, s in enumerate(STATES):
        sub = df[df.si == i]
        print(f"  {s:9s} {sub.mins.sum():8.0f} min | {sub.match_id.nunique():3d} matches")

    full = arr.sum(0)
    w = full[1, :, col["mins"]]  # fixed weights: minutes spent level in each bucket

    def summarise(tot: np.ndarray, metric: str) -> np.ndarray:
        num, den = METRICS[metric]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(tot[..., col[den]] > 0, tot[..., col[num]] / tot[..., col[den]], np.nan)
        lvl = r[1]
        ok = ~np.isnan(lvl)
        out = [np.nansum(w * ok * np.nan_to_num(lvl)) / (w * ok).sum()]
        for s in (0, 2):
            m = ok & ~np.isnan(r[s])
            out.append(np.nan if (w * m).sum() == 0 else (w * m * (np.nan_to_num(r[s]) - np.nan_to_num(lvl))).sum() / (w * m).sum())
        return np.array(out)  # [level value, trailing - level, leading - level]

    point = {m: summarise(full, m) for m in METRICS}
    rng = np.random.default_rng(0)
    boots = np.empty((a.n_boot, len(METRICS), 3))
    for b in range(a.n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        tot = np.tensordot(counts, arr, axes=(0, 0))
        boots[b] = [summarise(tot, m) for m in METRICS]
    lo, hi = np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)

    rows = []
    for k, m in enumerate(METRICS):
        p = point[m]
        rows.append({
            "metric": m, "level": round(p[0], 3),
            "trailing_minus_level": round(p[1], 3), "trail_ci": f"[{lo[k, 1]:.3f}, {hi[k, 1]:.3f}]",
            "leading_minus_level": round(p[2], 3), "lead_ci": f"[{lo[k, 2]:.3f}, {hi[k, 2]:.3f}]",
        })
    res = pd.DataFrame(rows)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out_dir / f"score_state_style_team{a.team_id}.csv", index=False)
    print("\n" + res.to_string(index=False))


if __name__ == "__main__":
    main()