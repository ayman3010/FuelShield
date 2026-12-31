# Shared settings and helper functions for every step of the FuelShield pipeline.
#
# Everything that more than one script needs lives here, so that a change (a new sample, another
# hedging budget, another risk level) is made in one place only:
#   1. folders of the project
#   2. global constants (calendar, sample splits, airline problem, Monte Carlo, benchmarks)
#   3. the choice of shock distribution (NIG by default, Student-t with --student-t)
#   4. functions used by several scripts (price loaders, NGARCH variance update, tail mean)
#
# Naming convention used in all scripts: CONSTANTS are in capitals, variables are nouns
# (hedge_ratio, call_price), functions start with a verb (load_uso_prices, simulate_terminal_prices).

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# 1. Folders
# ---------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"

# ---------------------------------------------------------------------------------------------
# 2. Global constants
# ---------------------------------------------------------------------------------------------
# Calendar
TRADING_DAYS_PER_YEAR = 252          # used only to annualise daily variances
USO_REVERSE_SPLIT = pd.Timestamp("2020-04-29")   # first day USO trades after its 1-for-8 reverse split

# Sample splits, by option expiry year
LAST_TRAIN_YEAR = 2016               # train: expiries up to this year
LAST_VALIDATION_YEAR = 2018          # validation: expiries after training, up to this year; test: later
SPLITS = ["train", "validation", "test"]

# The airline's problem
GALLONS = 1_000_000                  # jet fuel bought each month (cancels out of every reported ratio)
HEDGE_BUDGET = 0.01                  # maximum net option premium, as a fraction of the fuel budget
CVAR_LEVEL = 0.95                    # confidence level of the CVaR the policy minimises
BASIS_WINDOW = 60                    # trading days in the moving average of log(jet / USO)

# Monte Carlo and reproducibility
N_PATHS = 10_000                     # simulated joint paths per monthly cycle
SEED = 2026                          # base random seed of every script

# Strategies compared in the backtest (column names of backtest_monthly.csv)
STRATEGIES = ["no hedge", "calls only", "fixed collar", "network collar"]
FIXED_COLLAR_CALL = 1.05             # benchmark collar: call strike / USO price at the decision date
FIXED_COLLAR_PUT = 0.95              # benchmark collar: put strike / USO price at the decision date

# ---------------------------------------------------------------------------------------------
# 3. Shock distribution, chosen on the command line
# ---------------------------------------------------------------------------------------------
SHOCKS = "t" if "--student-t" in sys.argv else "nig"
SUFFIX = "_student" if SHOCKS == "t" else ""     # appended to every output file of the Student-t run


# ---------------------------------------------------------------------------------------------
# 4. Shared functions
# ---------------------------------------------------------------------------------------------
def load_uso_prices() -> pd.DataFrame:
    """Load the daily USO prices from OptionMetrics and adjust them for the 2020 reverse split.

    Returns one row per trading day, sorted by date, with
        uso_close     raw closing price
        cfadj         OptionMetrics cumulative adjustment factor
        om_return     daily simple return reported by OptionMetrics
        split_factor  cfadj divided by its latest value (8 before the reverse split, 1 after)
        uso_adj       closing price in post-split units, continuous across the split
    """
    uso = pd.read_csv(RAW / "uso_prices.csv", parse_dates=["date"])
    uso = uso[["date", "close", "cfadj", "return"]].sort_values("date")
    uso["split_factor"] = uso["cfadj"] / uso["cfadj"].iloc[-1]
    uso["uso_adj"] = uso["close"] * uso["cfadj"] / uso["cfadj"].iloc[-1]
    return uso.rename(columns={"close": "uso_close", "return": "om_return"})


def load_jet_prices() -> pd.DataFrame:
    """Load the daily US Gulf Coast jet-fuel spot price from FRED (series DJFUELUSGULF).

    Days without a published price (holidays, FRED gaps) are dropped, not filled.
    Returns the columns date and jet (dollars per gallon), sorted by date.
    """
    jet = pd.read_csv(RAW / "jetfuel_fred_response.csv", parse_dates=["observation_date"])
    jet = jet.rename(columns={"observation_date": "date", "DJFUELUSGULF": "jet"})
    jet["jet"] = pd.to_numeric(jet["jet"], errors="coerce")
    return jet.dropna(subset=["jet"]).sort_values("date")


def assign_split(expiry: pd.Timestamp) -> str:
    """Return the sample (train, validation or test) of a cycle from its expiry date."""
    if expiry.year <= LAST_TRAIN_YEAR:
        return "train"
    if expiry.year <= LAST_VALIDATION_YEAR:
        return "validation"
    return "test"


def update_variance(omega: float, alpha: float, beta: float, theta: float, variance, shock):
    """NGARCH(1,1) variance update: h(t+1) = omega + alpha * h(t) * (z(t) - theta)^2 + beta * h(t).

    variance and shock are h(t) and z(t); they can be scalars or arrays (one entry per path).
    This is the only place where the recursion is written: the estimation, the daily filter and
    the simulator all call it.
    """
    return omega + alpha * variance * (shock - theta) ** 2 + beta * variance


def annualise_volatility(daily_variance):
    """Convert a daily variance into an annualised volatility (a standard deviation)."""
    return np.sqrt(TRADING_DAYS_PER_YEAR * daily_variance)


def compute_tail_mean(values: np.ndarray, level: float) -> float:
    """Empirical CVaR: mean of the worst (1 - level) share of the values, at least one value.

    values are overruns (larger = worse), so the worst ones are the largest.
    """
    n_tail = max(1, int(round((1 - level) * len(values))))
    return float(np.sort(values)[-n_tail:].mean())
