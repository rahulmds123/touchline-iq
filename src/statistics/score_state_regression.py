"""Score-state style effects with five states and an opponent-strength control.

Cell level: (match, team, score state, 15-min bucket). Outcome: a rate or share per cell,
weighted by its denominator (minutes, passes, ...). Model: WLS with team fixed effects,
bucket fixed effects, score-state dummies (baseline = level) and, in model B, opponent
strength = opponent's season goal difference per match, excluding the current match.
Standard errors clustered by match. Descriptive only, not causal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

KEYS = ["match_id", "team_id", "period", "bin_in_period"]
EDGES = [0, 15, 30, 45, 60, 75, 1000]
STATE_ORDER = ["trail2+", "trail1", "level", "lead1", "lead2+"]
NON_BASE = [s for s in STATE_ORDER if s != "level"]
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


def state_label(d: pd.Series) -> np.ndarray:
    return np.select([d <= -2, d == -1, d == 0, d == 1], ["trail2+", "trail1", "level", "lead1"], "lead2+")


def fit(cells: pd.DataFrame, num: str, den: str, with_opp: bool):
    d = cells[cells[den] > 0].copy()
    d["y"] = d[num] / d[den]
    formula = "y ~ C(state, Treatment('level')) + C(bucket) + C(team_id)"
    if with_opp:
        formula += " + opp_strength"
    groups = pd.factorize(d["match_id"])[0]
    return smf.wls(formula, d, weights=d[den]).fit(cov_type="cluster", cov_kwds={"groups": groups})


def coef(model, state: str):
    key = f"C(state, Treatment('level'))[T.{state}]"
    if key not in model.params:
        return (np.nan, np.nan, np.nan)
    lo, hi = model.conf_int().loc[key]
    return (model.params[key], lo, hi)


def fmt(t) -> str:
    return "n/a" if np.isnan(t[0]) else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--competition", default="La Liga")
    ap.add_argument("--season", default="2015/2016")
    ap.add_argument("--grid", type=Path, default=Path("data/processed/grid/minute_grid.parquet"))
    ap.add_argument("--features", type=Path, default=Path("data/processed/features/bin_features.parquet"))
    ap.add_argument("--inv", type=Path, default=Path("data/processed/inventory/match_inventory.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed/analysis"))
    a = ap.parse_args()

    grid = pd.read_parquet(a.grid)[KEYS + ["clock_minute", "score_diff_start", "player_diff",
                                           "opponent_id", "competition_name", "season_name"]]
    df = pd.read_parquet(a.features).merge(grid, on=KEYS)
    df = df[(df.competition_name == a.competition) & (df.season_name == a.season)]
    n_all = len(df)
    df = df[df.player_diff.abs() <= 0.01].copy()  # drop bins where the sides had different player counts

    # Opponent strength: opponent's season goal difference per match, excluding this match
    inv = pd.read_csv(a.inv)
    inv = inv[(inv.competition_name == a.competition) & (inv.season_name == a.season)]
    long = pd.concat([
        pd.DataFrame({"match_id": inv.match_id, "team_id": inv.home_team_id, "gd": inv.home_score - inv.away_score}),
        pd.DataFrame({"match_id": inv.match_id, "team_id": inv.away_team_id, "gd": inv.away_score - inv.home_score}),
    ])
    tot = long.groupby("team_id").gd.agg(["sum", "count"])
    n_before = len(df)
    df = df.merge(long.rename(columns={"team_id": "opponent_id", "gd": "opp_gd_match"}),
                  on=["match_id", "opponent_id"])
    df["opp_strength"] = ((df.opponent_id.map(tot["sum"]) - df.opp_gd_match)
                          / (df.opponent_id.map(tot["count"]) - 1))
    print(f"{a.competition} {a.season}: {df.team_id.nunique()} teams, {df.match_id.nunique()} matches, "
          f"{len(df)} bins used of {n_all} (rows lost in strength merge: {n_before - len(df)})")

    df["state"] = state_label(df.score_diff_start)
    cm = np.where(df.period == 1, np.minimum(df.clock_minute, 44.99), df.clock_minute)
    df["bucket"] = pd.cut(cm, EDGES, right=False, labels=False).astype(int)
    df["mins"] = df.duration_sec / 60
    df["prog"] = df.progressive_passes + df.progressive_carries
    df["box"] = df.box_entries_pass + df.box_entries_carry

    print("\nData per score state (team-minutes; each match counts once per team):")
    print(df.groupby("state").agg(minutes=("mins", "sum"), matches=("match_id", "nunique"))
          .reindex(STATE_ORDER).round(0).to_string())

    agg_cols = sorted({c for pair in METRICS.values() for c in pair})
    cells = df.groupby(["match_id", "team_id", "opponent_id", "state", "bucket"], as_index=False).agg(
        {**{c: "sum" for c in agg_cols}, "opp_strength": "first"})

    res, long_rows = {}, []
    for metric, (num, den) in METRICS.items():
        ma, mb = fit(cells, num, den, False), fit(cells, num, den, True)
        for s in NON_BASE:
            res[(metric, "A", s)], res[(metric, "B", s)] = coef(ma, s), coef(mb, s)
            for model, t in (("A_no_opp_control", res[(metric, "A", s)]), ("B_with_opp_control", res[(metric, "B", s)])):
                long_rows.append({"metric": metric, "model": model, "state": s,
                                  "estimate": t[0], "ci_low": t[1], "ci_high": t[2]})
        lo, hi = mb.conf_int().loc["opp_strength"]
        res[(metric, "B", "opp")] = (mb.params["opp_strength"], lo, hi)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(long_rows).to_csv(a.out_dir / "score_state_regression.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nModel B (with opponent control): change vs level, 95% CI (clustered by match)\n")
    out = pd.DataFrame([{"metric": m, **{s: fmt(res[(m, "B", s)]) for s in NON_BASE},
                         "per +1 opp goal diff": fmt(res[(m, "B", "opp")])} for m in METRICS])
    print(out.to_string(index=False))

    print("\nShift in each estimate from adding the opponent control (B minus A):\n")
    shift = pd.DataFrame([{"metric": m, **{s: round(res[(m, "B", s)][0] - res[(m, "A", s)][0], 3) for s in NON_BASE}}
                          for m in METRICS])
    print(shift.to_string(index=False))


if __name__ == "__main__":
    main()