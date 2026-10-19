"""Team-agnostic score-state analysis: the same within-team comparison for every team in one
competition-season, then pooled with equal weight per team.

Per team: trailing/leading minus level, standardised over 15-minute match buckets (as in
score_state_style.py). Pooled: simple mean over teams. Uncertainty: bootstrap that resamples
each team's matches, then re-pools. Descriptive only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["match_id", "team_id", "period", "bin_in_period"]
EDGES = [0, 15, 30, 45, 60, 75, 1000]
NB = len(EDGES) - 1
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


def summarise_all(tot: np.ndarray, w: np.ndarray, idx: list[tuple[int, int]]) -> np.ndarray:
    """Returns (n_metrics, 3): [level value, trailing - level, leading - level]."""
    out = np.full((len(idx), 3), np.nan)
    for k, (ni, di) in enumerate(idx):
        den = tot[..., di]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(den > 0, tot[..., ni] / den, np.nan)
        lvl = r[1]
        ok = ~np.isnan(lvl)
        if (w * ok).sum() == 0:
            continue
        lv = np.nan_to_num(lvl)
        out[k, 0] = (w * ok * lv).sum() / (w * ok).sum()
        for j, s in ((1, 0), (2, 2)):
            m = ok & ~np.isnan(r[s])
            if (w * m).sum() > 0:
                out[k, j] = (w * m * (np.nan_to_num(r[s]) - lv)).sum() / (w * m).sum()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", default="La Liga")
    ap.add_argument("--season", default="2015/2016")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-state-min", type=float, default=100.0,
                    help="a team contributes to a trailing/leading estimate only with at least this many minutes")
    ap.add_argument("--grid", type=Path, default=Path("data/processed/grid/minute_grid.parquet"))
    ap.add_argument("--features", type=Path, default=Path("data/processed/features/bin_features.parquet"))
    ap.add_argument("--inv", type=Path, default=Path("data/processed/inventory/match_inventory.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/analysis"))
    a = ap.parse_args()

    grid = pd.read_parquet(a.grid)[KEYS + ["clock_minute", "score_diff_start", "player_diff",
                                           "competition_name", "season_name"]]
    df = pd.read_parquet(a.features).merge(grid, on=KEYS)
    df = df[(df.competition_name == a.competition) & (df.season_name == a.season)]
    n_all = len(df)
    df = df[df.player_diff.abs() <= 0.01].copy()  # drop bins where sides had different player counts
    print(f"{a.competition} {a.season}: {df.team_id.nunique()} teams, {df.match_id.nunique()} matches, "
          f"{len(df)} bins used of {n_all}")

    inv = pd.read_csv(a.inv)
    names = {**dict(zip(inv.home_team_id, inv.home_team_name)), **dict(zip(inv.away_team_id, inv.away_team_name))}

    df["state"] = np.select([df.score_diff_start < 0, df.score_diff_start == 0], ["trailing", "level"], "leading")
    cm = np.where(df.period == 1, np.minimum(df.clock_minute, 44.99), df.clock_minute)
    df["bucket"] = pd.cut(cm, EDGES, right=False, labels=False).astype(int)
    df["mins"] = df.duration_sec / 60
    df["prog"] = df.progressive_passes + df.progressive_carries
    df["box"] = df.box_entries_pass + df.box_entries_carry
    df["si"] = df.state.map({s: i for i, s in enumerate(STATES)})

    cols = sorted({c for pair in METRICS.values() for c in pair})
    col = {c: i for i, c in enumerate(cols)}
    idx = [(col[n], col[d]) for n, d in METRICS.values()]

    teams, arrays, weights, valid, rows_sample = [], {}, {}, {}, []
    for t, sub in df.groupby("team_id"):
        sub = sub.copy()
        matches = np.sort(sub.match_id.unique())
        sub["mi"] = sub.match_id.map({m: i for i, m in enumerate(matches)})
        g = sub.groupby(["mi", "si", "bucket"])[cols].sum()
        arr = np.zeros((len(matches), 3, NB, len(cols)))
        ix = g.index.to_frame().to_numpy()
        arr[ix[:, 0], ix[:, 1], ix[:, 2]] = g.to_numpy()
        full = arr.sum(0)
        state_min = full[:, :, col["mins"]].sum(1)
        teams.append(t)
        arrays[t], weights[t] = arr, full[1, :, col["mins"]]
        valid[t] = (state_min[0] >= a.min_state_min, state_min[2] >= a.min_state_min, state_min[1] > 0)
        rows_sample.append({"team": names.get(t, t), "matches": len(matches), "trailing_min": round(state_min[0]),
                            "level_min": round(state_min[1]), "leading_min": round(state_min[2])})
    print("\nSample per team (minutes in each state):")
    print(pd.DataFrame(rows_sample).sort_values("trailing_min").to_string(index=False))

    def team_estimate(t, tot):
        est = summarise_all(tot, weights[t], idx)
        if not valid[t][2]:
            est[:, :] = np.nan
            return est
        if not valid[t][0]:
            est[:, 1] = np.nan
        if not valid[t][1]:
            est[:, 2] = np.nan
        return est

    per_team = np.stack([team_estimate(t, arrays[t].sum(0)) for t in teams])  # (teams, metrics, 3)
    pooled = np.nanmean(per_team, axis=0)

    rng = np.random.default_rng(0)
    boots = np.empty((a.n_boot, len(METRICS), 3))
    for b in range(a.n_boot):
        est = []
        for t in teams:
            n = arrays[t].shape[0]
            counts = np.bincount(rng.integers(0, n, n), minlength=n)
            est.append(team_estimate(t, np.tensordot(counts, arrays[t], axes=(0, 0))))
        boots[b] = np.nanmean(np.stack(est), axis=0)
    lo, hi = np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)

    rows = []
    for k, m in enumerate(METRICS):
        row = {"metric": m, "level": round(pooled[k, 0], 3)}
        for j, label in ((1, "trailing"), (2, "leading")):
            d = per_team[:, k, j]
            ok = ~np.isnan(d)
            row[f"{label}_minus_level"] = round(pooled[k, j], 3)
            row[f"{label}_ci"] = f"[{lo[k, j]:.3f}, {hi[k, j]:.3f}]"
            row[f"{label}_teams_lower"] = f"{int((d[ok] < 0).sum())}/{int(ok.sum())}"
        rows.append(row)
    res = pd.DataFrame(rows)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out_dir / "score_state_pooled.csv", index=False)

    long = []
    for i, t in enumerate(teams):
        for k, m in enumerate(METRICS):
            long.append({"team_id": t, "team": names.get(t, t), "metric": m, "level": per_team[i, k, 0],
                         "trailing_minus_level": per_team[i, k, 1], "leading_minus_level": per_team[i, k, 2]})
    pd.DataFrame(long).to_csv(a.out_dir / "score_state_by_team.csv", index=False)

    print("\nPooled over teams (equal weight per team); 'teams_lower' = teams whose difference is negative:\n")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()