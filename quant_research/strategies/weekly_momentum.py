"""Gutierrez & Kelley (2008), "The Long-Lasting Momentum in Weekly Returns".

Each week t, rank stocks by that single week's return; the top decile are winners, the
bottom decile losers (equal-weighted), after excluding stocks priced below $5 at the end
of week t. Cohorts are held over event weeks t+1 .. t+K and evaluated in *calendar time*:
in each calendar week tau, the profit is the equal-weighted average of the winner-minus-
loser returns across every cohort still within its holding window (overlapping portfolios).

Data note: the paper uses bid-ask quote midpoints Wed-to-Wed to remove bid-ask bounce.
With free trade-based adjusted closes we cannot; the week-1 reversal is therefore
overstated relative to the paper. The [t+2, t+52] window sidesteps the reversal weeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def hac_mean_tstat(series: pd.Series, lags: int) -> float:
    """Newey-West (HAC) t-statistic of a series' mean (regress on a constant).

    Overlapping-cohort profits are strongly positively autocorrelated, so the HAC
    standard error is *larger* than OLS and |t| must FALL relative to the naive t.
    ``lags <= 0`` returns the classical (nonrobust) OLS t as the baseline.
    """
    s = np.asarray(series.dropna(), dtype=float)
    if len(s) < 2:
        return float("nan")
    X = np.ones((len(s), 1))
    if lags and lags > 0:
        res = sm.OLS(s, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(lags)})
    else:
        res = sm.OLS(s, X).fit()
    return float(res.tvalues[0])

# Holding-period windows (event weeks, inclusive) mirroring the paper's key rows
# (Gutierrez & Kelley 2008, Tables I and VIII).
DEFAULT_WINDOWS = {
    "week1": (1, 1),        # short-run reversal (paper Table VIII: -132.13 bps)
    "week2": (2, 2),        # reversal continues
    "week3": (3, 3),        # reversal fading
    "[4,52]": (4, 52),      # the paper's central momentum window (Table VIII: +6.48, t=6.55)
    "[1,52]": (1, 52),      # headline long-lasting momentum (Table VIII: +2.49, t=2.47)
    "[27,52]": (27, 52),    # second half of the year (extra)
}


class ProfitMatrix:
    """Precomputed cohort x event-week profit matrix.

    ``P[f, j]`` is the equal-weighted winner-minus-loser return of the cohort formed in
    week ``weeks[f]``, measured in event week ``k_values[j]``. Rows span every week
    (NaN where no cohort was formed or no data exists). Every downstream statistic is a
    view on ``P``: event-time profile = column means; window ``[a,b]`` = anti-diagonal
    average. ``missing_member_weeks`` counts cohort members that vanished mid-holding
    (the survivor-rebalancing events that bias the short leg once the universe widens).
    """

    def __init__(self, P, weeks, k_values, missing_member_weeks):
        self.P = P
        self.weeks = weeks
        self.k_values = np.asarray(k_values)
        self.missing_member_weeks = missing_member_weeks

    def _col(self, k):
        return int(np.where(self.k_values == k)[0][0])


class WeeklyMomentumStrategy:
    def __init__(self, deciles=10, min_price=5.0, max_hold=52,
                 delisting_policy="survivors"):
        self.deciles = deciles
        self.min_price = min_price
        self.max_hold = max_hold
        # "survivors": a member that disappears mid-holding is dropped and the leg is
        # rebalanced into the survivors at no loss (current nanmean behavior). This
        # biases the SHORT leg downward when a loser delists toward zero -- the dominant
        # bias once the universe widens. Only this policy is implemented this pass; the
        # count of such events is reported so the bias is visible.
        if delisting_policy != "survivors":
            raise NotImplementedError(
                f"delisting_policy={delisting_policy!r} not implemented; "
                "only 'survivors' is available this pass"
            )
        self.delisting_policy = delisting_policy

    # ---- 1. form winner/loser cohorts each formation week -------------------
    def form_cohorts(self, weekly_returns: pd.DataFrame,
                     weekly_prices: pd.DataFrame | None = None,
                     signal: pd.DataFrame | None = None,
                     winner_rank: int | None = None,
                     loser_rank: int | None = None) -> dict:
        """Return {formation_week -> (winners, losers)}.

        Ranking uses ``signal`` (default: ``weekly_returns``, i.e. r[t]; pass a 4-week
        compounded signal for Table X). A stock is eligible in week t if it has a signal
        value and (when prices are supplied) closed at or above ``min_price``.

        With ``winner_rank``/``loser_rank`` unset the extreme top/bottom 1/deciles are
        taken (the base G&K portfolios) -- byte-for-byte the original logic. When both are
        set (Table II: (9-2),(8-3),...), full equal-count deciles are cut with ``qcut`` and
        those specific deciles are selected.
        """
        if signal is None:
            signal = weekly_returns
        cohorts = {}
        for t in signal.index:
            s = signal.loc[t].dropna()
            if weekly_prices is not None and t in weekly_prices.index:
                px = weekly_prices.loc[t].reindex(s.index)
                s = s[px >= self.min_price]
            if len(s) < self.deciles:
                continue
            ranks = s.rank(method="first")
            if winner_rank is None and loser_rank is None:
                edge = int(np.ceil(len(s) / self.deciles))
                winners = list(s.index[ranks > len(s) - edge])
                losers = list(s.index[ranks <= edge])
            else:
                dec = pd.qcut(ranks, self.deciles, labels=False) + 1   # 1..deciles
                winners = list(s.index[dec == winner_rank])
                losers = list(s.index[dec == loser_rank])
            cohorts[t] = (winners, losers)
        return cohorts

    # ---- costs: spread (per side) + short-leg borrow (annualized) -----------
    @staticmethod
    def net_of_costs(window_series: pd.Series, holding_len: int,
                     cost_bps_per_side: float = 10.0, borrow_bps_annual: float = 0.0,
                     weeks_per_year: int = 52) -> pd.Series:
        """Subtract per-week trading and borrow drag from a calendar-time profit series.

        Spread: entering and exiting a cohort each pays ``cost_bps_per_side`` on the
        long+short notional, amortized over the ``holding_len``-week hold ->
        ``2*cost/holding_len`` bps/week (paper footnote 9; ~0.4 bps/wk at 10 bps over 52
        weeks -- immaterial). Borrow: the short leg pays ``borrow_bps_annual`` on the
        continuously-held short notional -> ``borrow/weeks_per_year`` bps/week (this is
        the drag that actually bites).
        """
        spread = 2.0 * cost_bps_per_side / holding_len / 1e4
        borrow = borrow_bps_annual / weeks_per_year / 1e4
        return window_series - spread - borrow

    # ---- diagnostic: formation-week winner-minus-loser signal spread --------
    def formation_spread(self, signal: pd.DataFrame, cohorts: dict) -> float:
        """Mean formation-week signal spread between the winner and loser deciles.

        Reproduces the (winner-loser) formation return that drives Gutierrez & Kelley
        Table II: the paper's (10-1) spread is ~25%+, and even a (8-3) spread of 5.2%
        still yields detectable momentum. A small spread here is the primary explanation
        for a muted result.
        """
        diffs = []
        for t, (winners, losers) in cohorts.items():
            s = signal.loc[t]
            diffs.append(s[winners].mean() - s[losers].mean())
        return float(np.nanmean(diffs)) if diffs else float("nan")

    def _membership(self, weekly_returns: pd.DataFrame, cohorts: dict):
        """(Wind, Lind): (T, N) 0/1 winner and loser membership indicators by week."""
        weeks = weekly_returns.index
        cols = list(weekly_returns.columns)
        colpos = {c: i for i, c in enumerate(cols)}
        wpos = {w: i for i, w in enumerate(weeks)}
        Wind = np.zeros((len(weeks), len(cols)))
        Lind = np.zeros((len(weeks), len(cols)))
        for f, (winners, losers) in cohorts.items():
            i = wpos[f]
            for s in winners:
                Wind[i, colpos[s]] = 1.0
            for s in losers:
                Lind[i, colpos[s]] = 1.0
        return Wind, Lind

    def event_week_column(self, weekly_returns: pd.DataFrame, cohorts: dict,
                          k: int, returns_alt: pd.DataFrame) -> np.ndarray:
        """Recompute a single event-week-k profit column using an alternative returns
        panel (e.g. the skip-a-day week-1 return, paper footnote 12)."""
        Rv = returns_alt.reindex(columns=weekly_returns.columns).to_numpy(dtype=float)
        Rmask = (~np.isnan(Rv)).astype(np.float64)
        Rfilled = np.nan_to_num(Rv, nan=0.0)
        Wind, Lind = self._membership(weekly_returns, cohorts)
        T = len(weekly_returns)
        if k >= 0:
            a0, a1, r0, r1 = 0, T - k, k, T
        else:
            a0, a1, r0, r1 = -k, T, 0, T + k
        col = np.full(T, np.nan)
        ws = np.einsum("fn,fn->f", Wind[a0:a1], Rfilled[r0:r1])
        wc = np.einsum("fn,fn->f", Wind[a0:a1], Rmask[r0:r1])
        ls = np.einsum("fn,fn->f", Lind[a0:a1], Rfilled[r0:r1])
        lc = np.einsum("fn,fn->f", Lind[a0:a1], Rmask[r0:r1])
        with np.errstate(invalid="ignore", divide="ignore"):
            col[a0:a1] = np.where(wc > 0, ws / wc, np.nan) - np.where(lc > 0, ls / lc, np.nan)
        return col

    # ---- 2. vectorized cohort x event-week profit matrix --------------------
    def profit_matrix(self, weekly_returns: pd.DataFrame, cohorts: dict,
                      k_min: int = 1, k_max: int | None = None) -> ProfitMatrix:
        """Build the profit matrix ``P`` (rows=weeks, cols=event weeks k_min..k_max).

        Vectorized over the N names via ``einsum`` (loops only over the ~52 event weeks);
        never materializes per-stock-per-week records, so it scales to a 4000-name panel.
        Reproduces the nanmean-per-cohort semantics of the legacy record list exactly.
        Negative ``k`` is supported (pre-formation event weeks, paper Table IX).
        """
        if k_max is None:
            k_max = self.max_hold
        weeks = weekly_returns.index
        T = len(weeks)
        cols = list(weekly_returns.columns)
        colpos = {c: i for i, c in enumerate(cols)}
        N = len(cols)

        R = weekly_returns.to_numpy(dtype=float)
        Rmask = (~np.isnan(R)).astype(np.float64)
        Rfilled = np.nan_to_num(R, nan=0.0)

        Wind, Lind = self._membership(weekly_returns, cohorts)
        win_size = Wind.sum(axis=1)
        los_size = Lind.sum(axis=1)

        k_values = list(range(k_min, k_max + 1))
        P = np.full((T, len(k_values)), np.nan)
        missing = 0.0
        for j, k in enumerate(k_values):
            # align each cohort row f with returns at calendar week f+k
            if k >= 0:
                a0, a1, r0, r1 = 0, T - k, k, T
            else:
                a0, a1, r0, r1 = -k, T, 0, T + k
            if a1 <= a0:
                continue
            Wsub, Lsub = Wind[a0:a1], Lind[a0:a1]
            Rf, Rm = Rfilled[r0:r1], Rmask[r0:r1]
            ws = np.einsum("fn,fn->f", Wsub, Rf)
            wc = np.einsum("fn,fn->f", Wsub, Rm)
            ls = np.einsum("fn,fn->f", Lsub, Rf)
            lc = np.einsum("fn,fn->f", Lsub, Rm)
            with np.errstate(invalid="ignore", divide="ignore"):
                wm = np.where(wc > 0, ws / wc, np.nan)
                lm = np.where(lc > 0, ls / lc, np.nan)
            P[a0:a1, j] = wm - lm
            if k > 0:  # count survivor-rebalancing events during the holding window
                valid = win_size[a0:a1] > 0
                missing += float(np.sum((win_size[a0:a1] - wc)[valid])
                                 + np.sum((los_size[a0:a1] - lc)[valid]))

        return ProfitMatrix(P, weeks, k_values, int(missing))

    def window_series(self, pm: ProfitMatrix, a: int, b: int) -> pd.Series:
        """Calendar-time profit series for event-week window [a, b]: anti-diagonal average
        over event weeks k in [a, b] (mean across live cohorts each week). Supports
        negative k (pre-formation event weeks, paper Table IX): profit at calendar week c
        is the average over k of ``P[c - k, k]``."""
        T = len(pm.weeks)
        stack = []
        for k in range(a, b + 1):
            if k not in pm.k_values:
                continue
            j = pm._col(k)
            v = np.full(T, np.nan)
            if k >= 0:            # v[c] = P[c-k, j]  (shift down by k)
                if k < T:
                    v[k:] = pm.P[:T - k, j]
            else:                 # v[c] = P[c+|k|, j]  (shift up by |k|)
                kk = -k
                if kk < T:
                    v[:T - kk] = pm.P[kk:, j]
            stack.append(v)
        if not stack:
            return pd.Series(dtype=float)
        with np.errstate(invalid="ignore"):
            s = np.nanmean(np.vstack(stack), axis=0)
        return pd.Series(s, index=pm.weeks).dropna()

    # ---- 3a. holding-window performance table -------------------------------
    def backtest_windows(self, weekly_returns: pd.DataFrame, cohorts: dict,
                         windows: dict | None = None,
                         pm: ProfitMatrix | None = None,
                         hac_lags_report: int = 13) -> pd.DataFrame:
        """Calendar-time mean profit per holding window with OLS and HAC t-stats.

        Headline HAC lag is window-dependent, ``min(max_hold, window_length)``: a 52-week
        window inherits autocorrelation out to lag 51, so a lag-13 headline understates its
        SE. The lag-``hac_lags_report`` t is shown alongside for comparability with
        Gutierrez & Kelley (who use 13). Paper Table VIII: week1 -132.13; [4,52] +6.48
        (t=6.55); [1,52] +2.49 (t=2.47).
        """
        windows = windows or DEFAULT_WINDOWS
        if pm is None:
            pm = self.profit_matrix(weekly_returns, cohorts)

        rows = []
        for label, (a, b) in windows.items():
            series = self.window_series(pm, a, b)
            n = len(series)
            mu = series.mean()
            sd = series.std(ddof=1)
            hac_lag = min(self.max_hold, b - a + 1)
            rows.append({
                "window": label,
                "weeks_after": f"{a}-{b}",
                "mean_bps_per_week": mu * 1e4,
                "t_ols": mu / (sd / np.sqrt(n)) if (sd > 0 and n > 1) else np.nan,
                "t_hac": hac_mean_tstat(series, hac_lag),
                "hac_lag": hac_lag,
                f"t_hac{hac_lags_report}": hac_mean_tstat(series, hac_lags_report),
                "n_weeks": n,
            })
        return pd.DataFrame(rows).set_index("window")

    def hac_robustness(self, weekly_returns: pd.DataFrame, cohorts: dict,
                       windows: dict | None = None, lags=(0, 6, 13, 26, 52),
                       pm: ProfitMatrix | None = None) -> pd.DataFrame:
        """HAC t of each window's mean across a set of lag lengths (Andrews 1991
        bandwidth-sensitivity check)."""
        windows = windows or DEFAULT_WINDOWS
        if pm is None:
            pm = self.profit_matrix(weekly_returns, cohorts)
        out = {}
        for label, (a, b) in windows.items():
            series = self.window_series(pm, a, b)
            out[label] = {f"lag{L}": hac_mean_tstat(series, L) for L in lags}
        return pd.DataFrame(out).T

    # ---- 3b. event-time profile (Figure 1) ----------------------------------
    def event_profile(self, weekly_returns: pd.DataFrame, cohorts: dict,
                      pm: ProfitMatrix | None = None) -> pd.DataFrame:
        """Average winner-minus-loser profit at each event week k, and its cumulative sum."""
        if pm is None:
            pm = self.profit_matrix(weekly_returns, cohorts)
        with np.errstate(invalid="ignore"):
            mean_k = np.nanmean(pm.P, axis=0)
        out = pd.DataFrame({"mean_profit": mean_k}, index=pm.k_values)
        out["cumulative"] = out["mean_profit"].cumsum()
        out.index.name = "event_week"
        return out

    # ---- legacy record-list aggregation, kept only for the equivalence test --
    def _holding_records_legacy(self, weekly_returns: pd.DataFrame, cohorts: dict) -> pd.DataFrame:
        """Original per-cohort record list. Retained solely so tests can prove the
        vectorized profit_matrix reproduces it; do not use in production paths."""
        weeks = list(weekly_returns.index)
        pos = {w: i for i, w in enumerate(weeks)}
        tau_all, k_all, wl_all = [], [], []
        for f, (winners, losers) in cohorts.items():
            i = pos[f]
            taus = weeks[i + 1: i + 1 + self.max_hold]
            if not taus:
                continue
            wr = weekly_returns.loc[taus, winners].mean(axis=1)
            lr = weekly_returns.loc[taus, losers].mean(axis=1)
            wl = (wr - lr).to_numpy()
            for k, (tau, val) in enumerate(zip(taus, wl), start=1):
                if not np.isnan(val):
                    tau_all.append(tau)
                    k_all.append(k)
                    wl_all.append(val)
        return pd.DataFrame({"tau": tau_all, "k": k_all, "wl": wl_all})
