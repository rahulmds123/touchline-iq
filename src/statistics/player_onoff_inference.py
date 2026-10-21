"""Empirical-null inference for the player on/off results.

Reads player_onoff_effects.csv (real) and player_onoff_placebo.csv (shifted on/off pattern, so no
true effect). Each real z-score is compared with the pooled placebo |z| distribution to get an
empirical p-value; Benjamini-Hochberg then controls the false discovery rate across all tests.
Descriptive only: a surviving result is an association between a player being on the pitch and
team style, not a causal effect.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdr", type=float, default=0.10)
    ap.add_argument("--dir", type=Path, default=Path("data/processed/analysis"))
    a = ap.parse_args()

    real = pd.read_csv(a.dir / "player_onoff_effects.csv")
    null = pd.read_csv(a.dir / "player_onoff_placebo.csv")
    null_abs = np.sort(null.z.abs().to_numpy())
    n = len(null_abs)

    print(f"Real tests: {len(real)} | placebo draws: {n}")
    print("\nHow honest are the standard errors? 95th percentile of placebo |z| per metric")
    print("(should be about 1.96; larger means the usual cutoff is too lenient)\n")
    cal = null.assign(az=null.z.abs()).groupby("metric").az.agg(
        draws="size", p95=lambda s: s.quantile(0.95), p99=lambda s: s.quantile(0.99)).round(2)
    print(cal.to_string())

    count_ge = n - np.searchsorted(null_abs, real.z.abs().to_numpy(), side="left")
    real["p_emp"] = (1 + count_ge) / (1 + n)
    real["q"] = bh_qvalues(real.p_emp.to_numpy())
    real["survives"] = real.q <= a.fdr
    real.to_csv(a.dir / "player_onoff_inference.csv", index=False)

    print(f"\nPer metric: players, share with empirical p < 0.05 (chance alone gives 5%), survivors at FDR {a.fdr:.0%}\n")
    summ = real.groupby("metric").agg(
        players=("player", "size"),
        share_p_below_05=("p_emp", lambda s: round(100 * (s < 0.05).mean(), 1)),
        survivors=("survives", "sum")).reset_index()
    print(summ.to_string(index=False))
    print(f"\nTotal surviving results: {int(real.survives.sum())} of {len(real)}")

    top = real[real.survives].sort_values("p_emp").head(25)
    if len(top):
        print("\nSurviving results (smallest p first):")
        print(top[["player", "team", "metric", "effect", "shrunk", "z", "p_emp", "q", "on_min", "off_min"]]
              .round(4).to_string(index=False))
    else:
        print("\nNo result survives. The honest summary is that individual effects can't be told apart from chance.")


if __name__ == "__main__":
    main()