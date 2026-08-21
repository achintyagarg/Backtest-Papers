"""Shared replication pipeline for Gutierrez & Kelley (2008).

Both the notebook and headless verification import and call this module, so they execute
*identical* code. Prices are cached to ``datasets/raw/`` so repeated runs are instant.
"""
from __future__ import annotations

import sys
from pathlib import Path

# make the project root importable no matter where we're launched from
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")

import config
from data.downloader import MarketDataDownloader
from data.factors import compound_to_weekly, download_ff3_daily, factor_alphas
from data.providers import get_provider
from data.storage import DataStore
import statsmodels.api as sm

from data.transforms import (
    build_weekly_panels, daily_returns_wide, month_consistency, to_wide,
    week_consistency, weekly_gap_report,
)
from strategies.weekly_momentum import (
    DEFAULT_WINDOWS, WeeklyMomentumStrategy, hac_mean_tstat,
)

# Pre-formation event-week windows (paper Table IX). Weeks -1/-2 should be strongly
# negative; [-52,-4] should be ~flat. A significantly positive [-52,-4] would mean the
# expected-return model is misspecified.
PREFORMATION_WINDOWS = {
    "week-1": (-1, -1), "week-2": (-2, -2),
    "[-13,-4]": (-13, -4), "[-52,-4]": (-52, -4), "[-52,-1]": (-52, -1),
}
from universe.universe import DEFAULT_LIQUID, StaticUniverse


def load_prices(provider_name=None, symbols=None, start=None, end=None, use_cache=True):
    """Return (prices_long, DataStore). Downloads once, then reads the cache."""
    provider_name = provider_name or config.DATA_PROVIDER
    symbols = symbols or StaticUniverse(DEFAULT_LIQUID).get_symbols()
    start = start or config.START_DATE
    end = end or config.END_DATE

    store = DataStore(root=str(ROOT))
    raw_path = f"{config.RAW_DIR}/prices_{provider_name}.parquet"
    if use_cache and store.exists(raw_path):
        return store.load(raw_path), store

    provider = get_provider(provider_name)
    downloader = MarketDataDownloader(
        provider, batch_size=config.BATCH_SIZE,
        max_retries=config.MAX_RETRIES, pause=config.PAUSE_SECONDS,
    )
    prices = downloader.download(symbols, start, end)
    if not prices.empty:
        store.save(prices, raw_path)
    return prices, store


def build_strategy():
    return WeeklyMomentumStrategy(
        deciles=config.NUM_PORTFOLIOS,
        min_price=config.MIN_PRICE,
        max_hold=config.MAX_HOLDING_WEEKS,
    )


def run(provider_name=None, use_cache=True):
    """Full pipeline: prices -> weekly panels -> cohorts -> window table.

    Returns a dict of every intermediate object so the notebook can inspect/plot them.
    """
    prices, store = load_prices(provider_name, use_cache=use_cache)
    assert not prices.empty, "no price data -- try provider_name='fake' for an offline run"

    weekly_adj, weekly_close, weekly_ret = build_weekly_panels(
        prices, weekday=config.WEEKDAY,
    )

    strat = build_strategy()
    cohorts = strat.form_cohorts(weekly_ret, weekly_close)
    pm = strat.profit_matrix(weekly_ret, cohorts)
    windows = strat.backtest_windows(weekly_ret, cohorts, pm=pm,
                                     hac_lags_report=config.HAC_LAGS_REPORT)
    hac_robust = strat.hac_robustness(weekly_ret, cohorts,
                                      lags=config.HAC_ROBUSTNESS_LAGS, pm=pm)
    event_profile = strat.event_profile(weekly_ret, cohorts, pm=pm)
    formation_spread = strat.formation_spread(weekly_ret, cohorts)
    gap_report = weekly_gap_report(weekly_adj)
    factor_table = factor_alpha_table(strat, pm, weekly_ret.index)
    preformation = preformation_table(strat, weekly_ret, cohorts)
    table_x = table_x_four_week(strat, weekly_ret, weekly_close)
    table_ii = table_ii_less_extreme(strat, weekly_ret, weekly_close)
    table_xi = table_xi_consistency(prices, weekly_adj, weekly_ret)
    skip_day = skip_a_day_variant(strat, prices, weekly_ret, cohorts, pm)
    costs = cost_table(strat, pm)

    return {
        "prices": prices, "store": store,
        "weekly_adj": weekly_adj, "weekly_close": weekly_close, "weekly_ret": weekly_ret,
        "strategy": strat, "cohorts": cohorts, "pm": pm, "windows": windows,
        "hac_robustness": hac_robust, "event_profile": event_profile,
        "formation_spread": formation_spread, "gap_report": gap_report,
        "factor_alphas": factor_table, "preformation": preformation,
        "table_x": table_x, "table_ii": table_ii, "table_xi": table_xi,
        "skip_a_day": skip_day, "costs": costs,
    }


def cost_table(strat, pm, a=1, b=52):
    """[1,52] net of costs: spread held at 10 bps/side, short-leg borrow swept over
    config.BORROW_BPS_ANNUAL. Borrow, not spread, is what decides survival."""
    series = strat.window_series(pm, a, b)
    hold = b - a + 1
    gross = series.mean() * 1e4
    rows = []
    for borrow in config.BORROW_BPS_ANNUAL:
        net = strat.net_of_costs(series, hold, cost_bps_per_side=10.0,
                                 borrow_bps_annual=borrow)
        rows.append({
            "borrow_bps_annual": borrow,
            "gross_bps": gross,
            "net_bps_per_week": net.mean() * 1e4,
            "net_t_hac": hac_mean_tstat(net, min(config.MAX_HOLDING_WEEKS, hold)),
        })
    return pd.DataFrame(rows).set_index("borrow_bps_annual")


def skip_a_day_variant(strat, prices, weekly_ret, cohorts, pm):
    """Paper footnote 12: drop the first trading day between formation and the holding
    window. The skip-a-day week-1 return is the Wed-close / first-in-week-close return
    (excludes the first post-formation day). Report [1,1] and [1,52] both ways."""
    daily_adj = to_wide(prices, field="adj_close")
    g = daily_adj.resample(f"W-{config.WEEKDAY}")
    r1_skip = (g.last() / g.first() - 1.0).reindex(weekly_ret.index)

    from strategies.weekly_momentum import ProfitMatrix
    P_skip = pm.P.copy()
    P_skip[:, 0] = strat.event_week_column(weekly_ret, cohorts, 1, r1_skip)
    pm_skip = ProfitMatrix(P_skip, pm.weeks, pm.k_values, pm.missing_member_weeks)

    rows = []
    for label, (a, b) in {"[1,1]": (1, 1), "[1,52]": (1, 52)}.items():
        base = strat.window_series(pm, a, b)
        skip = strat.window_series(pm_skip, a, b)
        rows.append({
            "window": label,
            "base_bps": base.mean() * 1e4,
            "base_t_hac": hac_mean_tstat(base, min(config.MAX_HOLDING_WEEKS, b - a + 1)),
            "skipday_bps": skip.mean() * 1e4,
            "skipday_t_hac": hac_mean_tstat(skip, min(config.MAX_HOLDING_WEEKS, b - a + 1)),
        })
    return pd.DataFrame(rows).set_index("window")


def _fama_macbeth(dep_wide, regressors: dict, lags: int) -> dict:
    """Weekly cross-sectional OLS of ``dep`` on the regressors; report each slope's
    time-series mean and Newey-West (HAC) t (Fama-MacBeth). ``regressors`` maps name ->
    wide (week x symbol) frame; a constant is added per week."""
    names = list(regressors)
    series = {nm: [] for nm in names}
    idx = []
    for t in dep_wide.index:
        cols = {"y": dep_wide.loc[t], **{nm: regressors[nm].loc[t] for nm in names
                                         if t in regressors[nm].index}}
        if len(cols) < len(names) + 1:
            continue
        df = pd.DataFrame(cols).dropna()
        if len(df) < len(names) + 2:
            continue
        res = sm.OLS(df["y"].to_numpy(), sm.add_constant(df[names].to_numpy())).fit()
        for i, nm in enumerate(names):
            series[nm].append(res.params[i + 1])
        idx.append(t)
    out = {}
    for nm in names:
        s = pd.Series(series[nm], index=idx)
        out[nm] = {"mean_coef": s.mean(), "t_hac": hac_mean_tstat(s, lags), "n_weeks": len(s)}
    return out


def table_xi_consistency(prices, weekly_adj, weekly_ret):
    """Table XI as a REGRESSION (not a portfolio sort): weekly cross-sectional
    Fama-MacBeth of r[t+1] and r[t+1,t+52] on the consistency dummy, controlling for the
    corresponding formation return. The portfolio sort is a disguised formation-return
    sort (consistent WML cohorts have a ~27% formation spread vs 22%), so the control is
    essential. Reports the CONS slope with HAC t.
    """
    daily_ret = daily_returns_wide(prices)
    cons_week = week_consistency(daily_ret, weekly_ret.index, weekday=config.WEEKDAY)
    cons_month = month_consistency(weekly_ret, months=config.FORMATION_WEEKS)
    r_next = weekly_adj.shift(-1) / weekly_adj - 1.0                 # r[t+1]
    fwd52 = weekly_adj.shift(-52) / weekly_adj - 1.0                 # r[t+1,t+52]
    ctrl_week = weekly_ret                                           # r[t]
    ctrl_month = (1.0 + weekly_ret).rolling(config.FORMATION_WEEKS).apply(np.prod, raw=True) - 1.0

    rows = []
    specs = [
        ("r[t+1] ~ CONS_week",   r_next, "CONS_week",  cons_week,  ctrl_week,  4),
        ("r[t+1,t+52] ~ CONS_week",  fwd52, "CONS_week",  cons_week,  ctrl_week,  52),
        ("r[t+1] ~ CONS_month",  r_next, "CONS_month", cons_month, ctrl_month, 4),
        ("r[t+1,t+52] ~ CONS_month", fwd52, "CONS_month", cons_month, ctrl_month, 52),
    ]
    for label, dep, cons_name, cons, ctrl, lags in specs:
        fm = _fama_macbeth(dep, {cons_name: cons, "formation_ret": ctrl}, lags)
        rows.append({"spec": label,
                     "cons_coef": fm[cons_name]["mean_coef"],
                     "cons_t_hac": fm[cons_name]["t_hac"],
                     "ctrl_coef": fm["formation_ret"]["mean_coef"],
                     "n_weeks": fm[cons_name]["n_weeks"]})
    return pd.DataFrame(rows).set_index("spec")


def table_x_four_week(strat, weekly_ret, weekly_close):
    """Table X: rank on the 4-week compounded formation return r[t-3,t] instead of r[t].
    Paper reports [1,52] = +13.18 (t=3.78). ``config.FORMATION_WEEKS`` sets the window."""
    w = config.FORMATION_WEEKS
    signal = (1.0 + weekly_ret).rolling(w).apply(np.prod, raw=True) - 1.0
    cohorts = strat.form_cohorts(weekly_ret, weekly_close, signal=signal)
    pm = strat.profit_matrix(weekly_ret, cohorts)
    tbl = strat.backtest_windows(weekly_ret, cohorts, pm=pm,
                                 hac_lags_report=config.HAC_LAGS_REPORT)
    tbl.attrs["formation_spread"] = strat.formation_spread(signal, cohorts)
    return tbl


def table_ii_less_extreme(strat, weekly_ret, weekly_close):
    """Table II: (9-2),(8-3),(7-4),(6-5) decile spreads (plus the extreme (10-1)),
    reporting [1,52]. Milder spreads still yield detectable momentum in the paper."""
    rows = []
    for wr, lr in [(10, 1), (9, 2), (8, 3), (7, 4), (6, 5)]:
        cohorts = strat.form_cohorts(weekly_ret, weekly_close,
                                     winner_rank=wr, loser_rank=lr)
        pm = strat.profit_matrix(weekly_ret, cohorts)
        series = strat.window_series(pm, 1, 52)
        rows.append({
            "pair": f"({wr}-{lr})",
            "formation_spread": strat.formation_spread(weekly_ret, cohorts),
            "mean_bps_per_week": series.mean() * 1e4,
            "t_hac": hac_mean_tstat(series, config.MAX_HOLDING_WEEKS),
            "n_weeks": len(series),
        })
    return pd.DataFrame(rows).set_index("pair")


def _window_stat_table(strat, pm, windows):
    """mean bps/week + window-dependent HAC t for a set of event-week windows."""
    rows = []
    for label, (a, b) in windows.items():
        series = strat.window_series(pm, a, b)
        lags = min(config.MAX_HOLDING_WEEKS, b - a + 1)
        rows.append({"window": label, "weeks": f"{a}..{b}",
                     "mean_bps_per_week": series.mean() * 1e4,
                     "t_hac": hac_mean_tstat(series, lags), "n_weeks": len(series)})
    return pd.DataFrame(rows).set_index("window")


def preformation_table(strat, weekly_ret, cohorts):
    """Table IX: winner-minus-loser profit in the 52 weeks BEFORE formation."""
    pm_pre = strat.profit_matrix(weekly_ret, cohorts, k_min=-52, k_max=-1)
    tbl = _window_stat_table(strat, pm_pre, PREFORMATION_WINDOWS)
    flat = tbl.loc["[-52,-4]"]
    tbl.attrs["misspecified"] = bool(flat["mean_bps_per_week"] > 0 and abs(flat["t_hac"]) > 2)
    return tbl


def factor_alpha_table(strat, pm, weekly_index, windows=None):
    """raw / CAPM / FF3 alpha (bps/week) + HAC t for each holding window."""
    windows = windows or DEFAULT_WINDOWS
    ff_daily = download_ff3_daily(str(ROOT / config.RAW_DIR))
    factors_wk = compound_to_weekly(ff_daily[["Mkt-RF", "SMB", "HML"]], weekly_index,
                                    weekday=config.WEEKDAY)
    rows = []
    for label, (a, b) in windows.items():
        series = strat.window_series(pm, a, b)
        lags = min(config.MAX_HOLDING_WEEKS, b - a + 1)
        rows.append({"window": label, **factor_alphas(series, factors_wk, lags=lags)})
    return pd.DataFrame(rows).set_index("window")


if __name__ == "__main__":
    res = run()
    print(f"{res['prices']['symbol'].nunique()} symbols | "
          f"{len(res['cohorts'])} formation weeks | "
          f"formation (W-L) spread = {res['formation_spread']:.2%} | "
          f"survivor-rebalance events = {res['pm'].missing_member_weeks}\n")
    print(res["windows"].round(3).to_string())
    print("\nHAC t robustness across lags:")
    print(res["hac_robustness"].round(3).to_string())
    gap = res["gap_report"]
    print(f"\nWeekly gap report: {int(gap['bridged'].sum())} bridged (<=2wk), "
          f"{int(gap['dropped'].sum())} dropped (>2wk) across {len(gap)} symbols with gaps")
    if len(gap):
        print(gap.head(8).to_string())
    print("\nFactor alphas (bps/week) with HAC t:")
    print(res["factor_alphas"].round(3).to_string())
    pre = res["preformation"]
    print("\nTable IX -- pre-formation profits (bps/week):")
    print(pre.round(3).to_string())
    print(f"  [-52,-4] misspecification flag (sig. positive pre-drift): {pre.attrs['misspecified']}")
    tx = res["table_x"]
    print(f"\nTable X -- {config.FORMATION_WEEKS}-week formation r[t-3,t] "
          f"(formation spread {tx.attrs['formation_spread']:.2%}); paper [1,52]=+13.18 (t=3.78):")
    print(tx.round(3).to_string())
    print("\nTable II -- less-extreme decile pairs, [1,52]:")
    print(res["table_ii"].round(3).to_string())
    print("\nTable XI -- consistency (Fama-MacBeth, CONS slope w/ formation-return control):")
    print(res["table_xi"].round(4).to_string())
    print("\nSkip-a-day (footnote 12): [1,1] and [1,52] base vs skip-first-day:")
    print(res["skip_a_day"].round(3).to_string())
    print("\nItem 9 -- [1,52] net of costs (spread 10 bps/side, borrow swept):")
    print(res["costs"].round(3).to_string())
