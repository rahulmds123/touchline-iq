"""Within-match player on/off effects on team style (La Liga 2015/16 by default).

For each qualifying player: bins where he is fully on (>=99%) vs fully off (<=1%) the pitch, only in
matches he played in. WLS with match fixed effects, score-state and match-stretch controls, standard
errors clustered by match. Empirical-Bayes shrinkage across players, per metric. Placebo: the on/off
pattern is circularly shifted within each match. Descriptive only, not causal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["match_id", "team_id", "period", "bin_in_period"]
EDGES = [0, 15, 30, 45, 60, 75, 1000]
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


def on_fraction(g: pd.DataFrame, iv: pd.DataFrame) -> np.ndarray:
    s, e = g.start_sec.to_numpy(), g.end_sec.to_numpy()
    a, b = iv.start_sec.to_numpy(), iv.end_sec.to_numpy()
    ov = np.clip(np.minimum(e[:, None], b[None, :]) - np.maximum(s[:, None], a[None, :]), 0, None).sum(1)
    return ov / (e - s)


def wls_cluster(X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray):
    """WLS; returns (coef on first column, cluster-robust se)."""
    sw = np.sqrt(w)
    Xs, ys = X * sw[:, None], y * sw
    bread = np.linalg.pinv(Xs.T @ Xs)
    beta = bread @ (Xs.T @ ys)
    resid = ys - Xs @ beta
    _, g = np.unique(groups, return_inverse=True)
    ng, (n, k) = g.max() + 1, X.shape
    if ng < 5 or n - k <= 0:
        return np.nan, np.nan
    S = np.zeros((ng, k))
    np.add.at(S, g, Xs * resid[:, None])
    V = ng / (ng - 1) * (n - 1) / (n - k) * bread @ (S.T @ S) @ bread
    return beta[0], float(np.sqrt(max(V[0, 0], 0)))


def shrink(b: np.ndarray, se: np.ndarray):
    """DerSimonian-Laird empirical Bayes: returns shrunk estimate, shrunk se, tau (sd of true effects)."""
    w = 1 / se**2
    mu = (w * b).sum() / w.sum()
    q = (w * (b - mu) ** 2).sum()
    tau2 = max(0.0, (q - (len(b) - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    B = tau2 / (tau2 + se**2)
    return mu + B * (b - mu), np.sqrt(B) * se, np.sqrt(tau2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", default="La Liga")
    ap.add_argument("--season", default="2015/2016")
    ap.add_argument("--min-on-min", type=float, default=300, help="min minutes on in the within-match sample")
    ap.add_argument("--min-off-min", type=float, default=300, help="min minutes off in the within-match sample")
    ap.add_argument("--n-placebo", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=Path, default=Path("data/processed/grid/minute_grid.parquet"))
    ap.add_argument("--features", type=Path, default=Path("data/processed/features/bin_features.parquet"))
    ap.add_argument("--presence", type=Path, default=Path("data/processed/presence/presence_intervals.parquet"))
    ap.add_argument("--minutes", type=Path, default=Path("data/processed/analysis/player_minutes.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/analysis"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    grid = pd.read_parquet(a.grid)[KEYS + ["start_sec", "end_sec", "clock_minute", "score_diff_start",
                                           "player_diff", "competition_name", "season_name"]]
    df = pd.read_parquet(a.features).merge(grid, on=KEYS)
    df = df[(df.competition_name == a.competition) & (df.season_name == a.season)]
    df = df[df.player_diff.abs() <= 0.01].copy()
    df["state"] = np.select([df.score_diff_start <= -2, df.score_diff_start == -1,
                             df.score_diff_start == 0, df.score_diff_start == 1], [0, 1, 2, 3], 4)
    cm = np.where(df.period == 1, np.minimum(df.clock_minute, 44.99), df.clock_minute)
    df["bucket"] = pd.cut(cm, EDGES, right=False, labels=False).astype(int)
    df["mins"] = df.duration_sec / 60
    df["prog"] = df.progressive_passes + df.progressive_carries
    df["box"] = df.box_entries_pass + df.box_entries_carry
    df = df.sort_values(["team_id", "match_id", "start_sec"])
    by_tm = {k: g.reset_index(drop=True) for k, g in df.groupby(["team_id", "match_id"], sort=False)}
    team_matches = df.groupby("team_id").match_id.unique().to_dict()

    q = pd.read_csv(a.minutes)
    q = q[q.qualifies_within.astype(bool)]
    iv = pd.read_parquet(a.presence)
    iv = iv[iv.player_id.isin(q.player_id)]
    iv_by = {k: g for k, g in iv.groupby(["player_id", "match_id"])}
    print(f"{a.competition} {a.season}: {len(q)} candidate players from player_minutes.csv")

    real, plc, skipped = [], [], []
    for r in q.itertuples():
        pieces = []
        for mid in team_matches.get(r.team_id, []):
            ivm = iv_by.get((r.player_id, mid))
            if ivm is None:
                continue  # match he did not play in: excluded (within-match design)
            g = by_tm[(r.team_id, mid)]
            f = on_fraction(g, ivm)
            on = np.where(f >= 0.99, 1, np.where(f <= 0.01, 0, -1))
            if (on == 1).sum() < 5 or (on == 0).sum() < 5:
                continue
            pieces.append(g[on >= 0].assign(on=on[on >= 0]))
        if not pieces:
            skipped.append((r.player_name, "no usable matches"))
            continue
        P = pd.concat(pieces, ignore_index=True)
        on_min, off_min = P.loc[P.on == 1, "mins"].sum(), P.loc[P.on == 0, "mins"].sum()
        if on_min < a.min_on_min or off_min < a.min_off_min:
            skipped.append((r.player_name, f"on {on_min:.0f} / off {off_min:.0f} min"))
            continue

        groups = pd.factorize(P.match_id)[0]
        controls = np.column_stack([
            np.ones(len(P)),
            pd.get_dummies(P.match_id, drop_first=True, dtype=float).to_numpy(),
            pd.get_dummies(P.state, dtype=float).drop(columns=[2], errors="ignore").to_numpy(),
            pd.get_dummies(P.bucket, drop_first=True, dtype=float).to_numpy(),
        ])
        on_vec = P.on.to_numpy(float)
        bounds = np.cumsum([0] + [len(p) for p in pieces])
        spans = list(zip(bounds[:-1], bounds[1:]))
        arrays = {m: (P[n].to_numpy(float), P[d].to_numpy(float)) for m, (n, d) in METRICS.items()}

        def run(on_arr):
            X = np.column_stack([on_arr, controls])
            out = {}
            for m, (num, den) in arrays.items():
                ok = den > 0
                out[m] = wls_cluster(X[ok], num[ok] / den[ok], den[ok], groups[ok]) if ok.sum() > X.shape[1] + 5 \
                    else (np.nan, np.nan)
            return out

        base = {m: (v[0], v[1]) for m, v in run(on_vec).items()}
        for m, (b, se) in base.items():
            real.append({"team_id": r.team_id, "team": r.team, "player_id": r.player_id,
                         "player": r.player_name, "metric": m, "effect": b, "se": se,
                         "matches": len(pieces), "on_min": round(on_min), "off_min": round(off_min)})
        for _ in range(a.n_placebo):
            shifted = np.concatenate([np.roll(on_vec[s:e], rng.integers(1, e - s)) for s, e in spans])
            for m, (b, se) in run(shifted).items():
                plc.append({"player_id": r.player_id, "metric": m, "effect": b, "se": se})

    res = pd.DataFrame(real).dropna(subset=["effect", "se"])
    res = res[res.se > 0]
    pl = pd.DataFrame(plc).dropna(subset=["effect", "se"])
    pl = pl[pl.se > 0]
    pl["z"] = pl.effect / pl.se
    res["z"] = res.effect / res.se
    res["shrunk"], res["shrunk_se"], res["tau"] = np.nan, np.nan, np.nan
    for m, sub in res.groupby("metric"):
        s, sse, tau = shrink(sub.effect.to_numpy(), sub.se.to_numpy())
        res.loc[sub.index, ["shrunk", "shrunk_se", "tau"]] = np.column_stack([s, sse, np.full(len(s), tau)])
    res["shrunk_z"] = res.shrunk / res.shrunk_se

    a.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out_dir / "player_onoff_effects.csv", index=False)
    pl.to_csv(a.out_dir / "player_onoff_placebo.csv", index=False)

    print(f"\nPlayers analysed: {res.player_id.nunique()} | skipped: {len(skipped)}")
    for name, why in skipped[:8]:
        print(f"  skipped {name}: {why}")
    print("\nCalibration and heterogeneity per metric:")
    print("  real%/placebo% = share of players with |z| > 1.96 (placebo expected near 5% if the SEs are honest)")
    print("  tau = spread of true player effects after removing noise; compare it with the median se\n")
    rows = []
    for m in METRICS:
        s, p = res[res.metric == m], pl[pl.metric == m]
        rows.append({"metric": m, "players": len(s), "median_se": round(s.se.median(), 4),
                     "tau": round(s.tau.iloc[0], 4) if len(s) else np.nan,
                     "real%": round(100 * (s.z.abs() > 1.96).mean(), 1),
                     "placebo%": round(100 * (p.z.abs() > 1.96).mean(), 1) if len(p) else np.nan})
    print(pd.DataFrame(rows).to_string(index=False))
    top = res.assign(az=res.shrunk_z.abs()).sort_values("az", ascending=False).head(15)
    print("\nStrongest shrunk effects (many comparisons, so read cautiously):")
    print(top[["player", "team", "metric", "effect", "shrunk", "shrunk_se", "on_min", "off_min"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()