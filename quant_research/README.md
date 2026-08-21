# quant_research

A small, provider-swappable market-data layer feeding a weekly-momentum backtest of
**Gutierrez & Kelley (2008), "The Long-Lasting Momentum in Weekly Returns"**
([SSRN 938474](https://ssrn.com/abstract=938474)).

The whole point of the layout is one question: *can I acquire data once, store it,
transform it, and feed it into strategies without rewriting the data layer — and switch
vendors with a single config change?*

## Data flow

```
WHERE DATA COMES FROM   ->  data/providers/   (yahoo, alpaca, stooq, fake)
HOW IT'S DOWNLOADED     ->  data/downloader.py (batching, retries, throttling)
HOW IT'S STORED         ->  data/storage.py    (Parquet save/load)
HOW IT'S TRANSFORMED    ->  data/transforms.py (daily -> weekly -> returns)
WHAT STOCKS EXIST       ->  universe/universe.py
WHAT THE STRATEGY DOES  ->  strategies/weekly_momentum.py
```

Every provider normalizes its vendor output to one **canonical long/tidy schema**
(`date, symbol, open, high, low, close, adj_close, volume`, defined in
`data/providers/base.py`). That shared shape is what makes providers interchangeable.

## Switching data providers

Change one value in `config.py`:

```python
DATA_PROVIDER = "yahoo"   # -> "alpaca" | "stooq" | "fake"
```

`data.providers.get_provider(name)` resolves the string to a class (lazy imports, so a
missing optional dependency never breaks the others).

- **yahoo** — free, no key (`yfinance`).
- **stooq** — free, no key (direct CSV endpoint). Note: Stooq sometimes serves an anti-bot
  page instead of data; the provider skips such symbols gracefully.
- **alpaca** — needs an account; put `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY` in a local
  `.env` (copy `.env.example`). Keys are read from the environment, never from `config.py`.
- **fake** — deterministic synthetic data, no network/keys; used for offline dev and tests.

## Setup

```bash
pip install -e .            # or: pip install -r requirements.txt
```

Then open `notebooks/weekly_momentum.ipynb` and Run All. The notebook also adds the project
root to `sys.path`, so it works even without the editable install.

## The strategy

Wednesday-to-Wednesday weekly returns → rank into deciles → long the top decile (winners),
short the bottom (losers), equal-weighted, after dropping stocks under \$5 at formation.
Cohorts are evaluated in **calendar time with overlapping portfolios**: each week's profit
averages the winner-minus-loser return across every cohort still inside its holding window.
Reported windows: `[1,1] [1,4] [2,52] [1,52] [27,52]`, plus the event-time cumulative-profit
curve (the paper's Figure 1). The signature result is a brief week-1 **reversal** followed by
**long-lasting momentum** over weeks [t+1, t+52].

### Data caveat

The paper uses **bid-ask quote midpoints** Wed-to-Wed to strip out bid-ask bounce. Free
vendors give only trade-based adjusted closes, so this replication uses adjusted-close
weekly returns. That **overstates the week-1 reversal** relative to the paper; the
`[2,52]` window sidesteps the reversal weeks. Treat magnitudes as indicative, not exact.

## Not built yet (on purpose)

execution / signals / features / analytics / risk / portfolio / a point-in-time
(survivorship-free) universe / transaction costs / CAPM & FF3 alphas / YAML configs. These
get added only when a second strategy or a real need forces the abstraction — not before.
