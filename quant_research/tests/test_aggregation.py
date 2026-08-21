"""Item 1 verification for the vectorized profit matrix.

1. EQUIVALENCE: the matrix window_series([1,52]) matches the legacy record-list series
   on the current 88-symbol panel to < 1e-10.
2. SCALE: the matrix builds on a synthetic N=4000, T=1300, max_hold=52 panel without
   OOM; reports wall time and peak memory.

Runnable as a plain script:  python tests/test_aggregation.py
"""
from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategies.weekly_momentum import WeeklyMomentumStrategy


def _legacy_window_series(strat, weekly_ret, cohorts, a, b):
    recs = strat._holding_records_legacy(weekly_ret, cohorts)
    sub = recs[(recs["k"] >= a) & (recs["k"] <= b)]
    return sub.groupby("tau")["wl"].mean().sort_index()


def test_equivalence():
    from scripts.run_replication import build_weekly_panels, load_prices
    prices, _ = load_prices()                      # cached 88-symbol panel
    _, weekly_close, weekly_ret = build_weekly_panels(prices)
    strat = WeeklyMomentumStrategy(deciles=10, min_price=5.0, max_hold=52)
    cohorts = strat.form_cohorts(weekly_ret, weekly_close)

    pm = strat.profit_matrix(weekly_ret, cohorts)
    for a, b in [(1, 1), (2, 2), (4, 52), (1, 52), (27, 52)]:
        new = strat.window_series(pm, a, b)
        old = _legacy_window_series(strat, weekly_ret, cohorts, a, b)
        joined = pd.concat([new.rename("new"), old.rename("old")], axis=1)
        diff = (joined["new"] - joined["old"]).abs().max()
        assert diff < 1e-10, f"[{a},{b}] max abs diff {diff:.2e} exceeds 1e-10"
        print(f"  [{a},{b}] equivalence OK  (max abs diff {diff:.2e}, n={len(joined)})")
    print("EQUIVALENCE PASSED")


def test_scale(N=4000, T=1300, max_hold=52, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-05", periods=T, freq="W-WED")
    syms = [f"S{i:04d}" for i in range(N)]
    weekly_ret = pd.DataFrame(rng.normal(0, 0.03, size=(T, N)), index=idx, columns=syms)
    weekly_px = pd.DataFrame(50.0, index=idx, columns=syms)

    strat = WeeklyMomentumStrategy(deciles=10, min_price=5.0, max_hold=max_hold)
    cohorts = strat.form_cohorts(weekly_ret, weekly_px)

    tracemalloc.start()
    t0 = time.perf_counter()
    pm = strat.profit_matrix(weekly_ret, cohorts)
    _ = strat.backtest_windows(weekly_ret, cohorts, pm=pm)
    wall = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert pm.P.shape == (T, max_hold)
    print(f"SCALE PASSED  N={N} T={T} max_hold={max_hold} | "
          f"P{pm.P.shape} | wall {wall:.2f}s | peak {peak/1e6:.0f} MB")


if __name__ == "__main__":
    test_equivalence()
    test_scale()
    print("\nALL AGGREGATION TESTS PASSED")
