"""All the knobs in one place. API keys are NOT here -- those live in .env."""

# ----------------------------- Sample window -----------------------------
START_DATE = "2000-01-01"
END_DATE = "2025-12-31"

# ----------------------------- Data source -------------------------------
DATA_PROVIDER = "yahoo"      # yahoo | alpaca | stooq | fake  (see data.providers.get_provider)
BATCH_SIZE = 100             # symbols per download batch
MAX_RETRIES = 3             # retries per failed batch
PAUSE_SECONDS = 1.0          # throttle between batches (respect free-tier rate limits)

# ----------------------------- Strategy ----------------------------------
WEEKDAY = "WED"             # Wednesday-to-Wednesday weekly returns
MIN_PRICE = 5.0             # exclude stocks priced below $5 at end of formation week
NUM_PORTFOLIOS = 10          # deciles
WINNER_DECILE = 10           # long the top decile
LOSER_DECILE = 1            # short the bottom decile
MAX_HOLDING_WEEKS = 52       # evaluate holding windows up to one year

# ----------------------------- Inference ---------------------------------
HAC_LAGS_REPORT = 13         # lag-13 HAC t reported alongside the window-dependent headline
HAC_ROBUSTNESS_LAGS = [0, 6, 13, 26, 52]   # Andrews-style bandwidth sensitivity block

# ----------------------------- Variants / costs --------------------------
FORMATION_WEEKS = 4          # Table X variant only: rank on r[t-3,t] (base run stays 1-week)
COST_BPS_PER_SIDE = [5, 10, 25]     # round-trip spread cost, per side
BORROW_BPS_ANNUAL = [0, 50, 200]    # short-leg borrow cost, annualized bps

# ----------------------------- Storage -----------------------------------
RAW_DIR = "datasets/raw"
PROCESSED_DIR = "datasets/processed"
