"""Diagnose grid anomalies: bins with >11 players, short periods, Barcelona score states."""
import pandas as pd

from src.preprocessing.presence import max_concurrent

g = pd.read_parquet("data/processed/grid/minute_grid.parquet")

bad = g[g.players_own > 11.01]
print(f"Bins >11.01: {len(bad)} in {bad.groupby(['match_id', 'team_id']).ngroups} team-matches")
print("Excess players (players_own - 11):")
print((bad.players_own - 11).describe(percentiles=[0.5, 0.9, 0.99]).round(3).to_string())
print("Bins with >= 30 s of a 12th player (players_own >= 11.5):", int((g.players_own >= 11.5).sum()))
worst = (
    bad.groupby(["match_id", "team_id"])
    .agg(n_bins=("players_own", "size"), max_players=("players_own", "max"))
    .sort_values("n_bins", ascending=False)
    .head(8)
)
print("\nWorst team-matches:")
print(worst.round(2).to_string())

iv = pd.read_parquet("data/processed/presence/presence_intervals.parquet")
peaks = {k: max_concurrent(x) for k, x in iv.groupby(["match_id", "team_id"])}
print("\nTeam-matches with peak >11 in presence intervals:", sum(v > 11 for v in peaks.values()))

n = g.groupby(["match_id", "period"]).bin_in_period.max() + 1
short = n[n < 44]
print(f"\nPeriods with <44 bins: {len(short)}")
print(short.head(10).to_string())

b = g[g.team_id == 217]
print(
    "\nBarcelona bins leading/level/trailing:",
    int((b.score_diff_start > 0).sum()),
    int((b.score_diff_start == 0).sum()),
    int((b.score_diff_start < 0).sum()),
)