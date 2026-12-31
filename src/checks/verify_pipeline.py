# Verification of the pipeline: checks that the code computes what it should.
# Run after the pipeline, from the repository root:   python3 src/checks/verify_pipeline.py
# Input:  the files in data/processed/ (the option check is skipped without options_clean.csv)
# Output: one PASS / FAIL line per check; the script exits with an error if any check fails.
#
# Each check compares the code with an answer known in advance:
# 1. CVaR: the tail mean of a large standard normal sample against its closed form.
# 2. NIG shocks: the standardisation gives mean 0 and variance 1, and the table of the
#    distribution function used by the simulator reproduces these moments.
# 3. NGARCH filter: returns generated with known variances are filtered back to the same variances.
# 4. Simulator: the mean and the variance of simulated multi-day log returns against the closed
#    form implied by the NGARCH recursion.
# 5. Overrun: limit cases (no hedge, zero hedge ratio, strikes never reached), monotonicity in the
#    USO price, option price interpolation, and the hedging-budget constraint.
# 6. Saved decisions: every decision of the network respects its ranges and the hedging budget.
# 7. Option quotes: put-call parity bounds for American options at the decision dates.
# 8. USO returns: our split-adjusted returns against the returns reported by OptionMetrics.

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, norminvgauss

SRC = Path(__file__).resolve().parents[1]
for folder in [SRC, SRC / "models", SRC / "cleaning", SRC / "evaluation"]:
    sys.path.insert(0, str(folder))
from common import (CVAR_LEVEL, GALLONS, HEDGE_BUDGET, PROCESSED, SEED, TRADING_DAYS_PER_YEAR,  # noqa: E402
                    compute_tail_mean, load_jet_prices, load_uso_prices, update_variance)
from backtest import execute_position, compute_real_overrun
from daily_panel import build_panel, compute_return_gap  # noqa: E402
from ngarch import (ASSETS, build_nig_table, compute_persistence, filter_variance,  # noqa: E402
                    standardise_nig)
from policy import (CALL_RANGE, PUT_RANGE, build_collar, build_no_hedge, compute_cvar,  # noqa: E402
                    compute_overrun, interpolate_price)
from simulator import VARIANCE_PARAMS, build_shock_tables, simulate_terminal_prices  # noqa: E402

N_SAMPLE = 1_000_000                 # sample size of the Monte Carlo checks on distributions
N_CHECK_PATHS = 200_000              # simulated paths of the simulator check
N_CHECK_DAYS = 21                    # horizon of the simulator check, about one month
N_FILTER_DAYS = 500                  # length of the artificial return series of the filter check
CVAR_TOLERANCE = 0.01                # absolute error allowed on the CVaR of a standard normal
MOMENT_TOLERANCE = 0.02              # absolute error allowed on a simulated mean or variance of shocks
VARIANCE_TOLERANCE = 0.03            # relative error allowed on the simulated return variance
EXACT_TOLERANCE = 1e-9               # error allowed where the answer is exact
SAVED_TOLERANCE = 1e-6               # error allowed on values saved with 6 decimals
RETURN_TOLERANCE = 1e-3              # largest gap allowed with the OptionMetrics daily return: one cent on
                                     # the lowest USO close (the only gap above 1e-6 is 9.2e-4 on 2019-08-13)
RETURN_ROUNDING = 1e-5               # gaps below this are rounding of the 2-decimal closing prices
MAX_INTEREST_RATE = 0.06             # upper bound on the one-month interest rate over the sample
PARITY_TOLERANCE = 0.005             # slack on the parity bounds, as a fraction of the USO price
                                     # (quotes and closing price are not recorded at the same second)
MAX_PARITY_VIOLATIONS = 0.02         # largest accepted share of call-put pairs outside the bounds

results = []                         # (name, passed) of every check, filled by record()


def record(name: str, passed: bool, detail: str) -> None:
    """Print the outcome of one check and remember it."""
    results.append((name, bool(passed)))
    print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")


def check_cvar(rng: np.random.Generator) -> None:
    """Check 1. For Z ~ N(0,1): CVaR_level = pdf(quantile_level) / (1 - level)."""
    sample = rng.standard_normal(N_SAMPLE)
    closed_form = norm.pdf(norm.ppf(CVAR_LEVEL)) / (1 - CVAR_LEVEL)
    numpy_cvar = compute_tail_mean(sample, CVAR_LEVEL)
    torch_cvar = compute_cvar(torch.tensor(sample)).item()
    record("CVaR of a normal sample (numpy)", abs(numpy_cvar - closed_form) < CVAR_TOLERANCE,
           f"{numpy_cvar:.4f} against closed form {closed_form:.4f}")
    record("CVaR, torch and numpy versions agree", abs(torch_cvar - numpy_cvar) < EXACT_TOLERANCE,
           f"difference {abs(torch_cvar - numpy_cvar):.1e}")


def check_nig_shocks(params: dict, rng: np.random.Generator) -> None:
    """Check 2. Standardised NIG shocks have mean 0 and variance 1, exactly and through the table."""
    for asset in ASSETS:
        a, b = params[asset]["a"], params[asset]["b"]
        loc, scale = standardise_nig(a, b)
        mean, variance = (float(m) for m in norminvgauss.stats(a, b, loc=loc, scale=scale, moments="mv"))
        record(f"NIG standardisation, {asset}", abs(mean) < EXACT_TOLERANCE and abs(variance - 1) < EXACT_TOLERANCE,
               f"mean {mean:.1e}, variance {variance:.10f}")
        grid, cdf = build_nig_table(a, b)
        shocks = np.interp(norm.cdf(rng.standard_normal(N_SAMPLE)), cdf, grid)
        record(f"NIG table sampling, {asset}",
               abs(shocks.mean()) < MOMENT_TOLERANCE and abs(shocks.var() - 1) < MOMENT_TOLERANCE,
               f"sample mean {shocks.mean():+.4f}, sample variance {shocks.var():.4f}")


def check_filter(params: dict, rng: np.random.Generator) -> None:
    """Check 3. Generate returns from the recursion with known variances, then filter them back."""
    p = params["uso"]
    variance_params = [p[name] for name in VARIANCE_PARAMS]
    shocks = rng.standard_normal(N_FILTER_DAYS)
    variances = np.empty(N_FILTER_DAYS)
    variances[0] = p["h0"]
    for day in range(N_FILTER_DAYS - 1):
        variances[day + 1] = update_variance(*variance_params, variances[day], shocks[day])
    returns = p["mu"] + np.sqrt(variances) * shocks
    filtered_variances, filtered_shocks = filter_variance(np.array([p["mu"]] + variance_params), returns, p["h0"])
    error = max(np.abs(filtered_variances / variances - 1).max(), np.abs(filtered_shocks - shocks).max())
    record("NGARCH filter recovers known variances and shocks", error < EXACT_TOLERANCE, f"largest error {error:.1e}")


def check_simulator(params: dict) -> None:
    """Check 4. Simulated n-day log returns against the closed form of the NGARCH model.

    E[h(t+1+k)] = omega (1 - p^k) / (1 - p) + p^k h(t+1), with p the persistence. Daily shocks are
    uncorrelated, so Var(sum of returns) = sum of the expected variances and E(sum) = n mu.
    """
    start_prices = {"uso": 70.0, "jet": 2.0}
    start_variances = {asset: params[asset]["omega"] / (1 - compute_persistence(
        params[asset]["alpha"], params[asset]["beta"], params[asset]["theta"])) for asset in ASSETS}
    rng = np.random.default_rng(SEED)
    terminal = dict(zip(ASSETS, simulate_terminal_prices(
        params, build_shock_tables(params), start_variances["uso"], start_variances["jet"],
        start_prices["uso"], start_prices["jet"], N_CHECK_DAYS, N_CHECK_PATHS, rng)))
    for asset in ASSETS:
        p = params[asset]
        persistence = compute_persistence(p["alpha"], p["beta"], p["theta"])
        steps = np.arange(N_CHECK_DAYS)
        expected_variances = (p["omega"] * (1 - persistence ** steps) / (1 - persistence)
                              + persistence ** steps * start_variances[asset])
        log_returns = np.log(terminal[asset] / start_prices[asset])
        variance_error = log_returns.var() / expected_variances.sum() - 1
        mean_error = (log_returns.mean() - N_CHECK_DAYS * p["mu"]) / np.sqrt(expected_variances.sum() / N_CHECK_PATHS)
        record(f"simulator variance of {N_CHECK_DAYS}-day log return, {asset}", abs(variance_error) < VARIANCE_TOLERANCE,
               f"relative error {variance_error:+.2%} "
               f"(annualised volatility {np.sqrt(TRADING_DAYS_PER_YEAR * log_returns.var() / N_CHECK_DAYS):.1%})")
        record(f"simulator mean of {N_CHECK_DAYS}-day log return, {asset}", abs(mean_error) < 4,
               f"{mean_error:+.2f} standard errors from n x mu")
    record("simulated prices are positive", min(terminal["uso"].min(), terminal["jet"].min()) > 0, "all paths")


def build_test_cycle() -> dict:
    """An artificial month with round numbers, used to check the overrun in cases solved by hand."""
    strikes = torch.tensor([30.0, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0])
    return {"row": {"uso_t": 50.0, "jet_t": 2.0},
            "uso_T": torch.linspace(20.0, 90.0, 141), "jet_T": torch.linspace(1.0, 3.5, 141),
            "calls": (strikes, torch.tensor([20.5, 11.0, 7.0, 4.0, 2.0, 1.0, 0.2])),
            "puts": (strikes, torch.tensor([0.1, 0.8, 1.8, 3.6, 6.5, 10.4, 20.1]))}


def check_overrun() -> None:
    """Check 5. Limit cases and theoretical properties of the overrun and of the collar."""
    cycle = build_test_cycle()
    one = torch.tensor(1.0)
    jet_change = cycle["jet_T"] / cycle["row"]["jet_t"] - 1

    no_hedge = compute_overrun(cycle, build_no_hedge())
    record("no hedge: overrun = jet-fuel change", (no_hedge - jet_change).abs().max() < EXACT_TOLERANCE, "exact")

    zero_ratio = compute_overrun(cycle, build_collar(cycle, torch.tensor(0.0), torch.tensor(1.05), torch.tensor(0.95)))
    record("zero hedge ratio = no hedge", (zero_ratio - no_hedge).abs().max() < EXACT_TOLERANCE, "exact")

    # Strikes never reached by the simulated prices: only the premium remains
    never_paid = {"shares": one, "k_c": torch.tensor(1e6), "k_p": torch.tensor(0.0), "net_premium": torch.tensor(3.0)}
    premium_only = compute_overrun(cycle, never_paid) - jet_change
    expected = 3.0 / (GALLONS * cycle["row"]["jet_t"])
    record("strikes never reached: overrun = jet-fuel change + premium", (premium_only - expected).abs().max() < EXACT_TOLERANCE, "exact")

    # With jet fuel fixed, a collar's overrun cannot increase when USO ends higher
    flat_jet = dict(cycle, jet_T=torch.full_like(cycle["jet_T"], 2.0))
    collar = build_collar(cycle, one, torch.tensor(1.10), torch.tensor(0.90))
    record("collar overrun is non-increasing in the USO price", (compute_overrun(flat_jet, collar).diff() <= EXACT_TOLERANCE).all(), "141 USO prices")

    at_listed = interpolate_price(torch.tensor(55.0), *cycle["calls"]).item()
    halfway = interpolate_price(torch.tensor(52.5), *cycle["calls"]).item()
    record("interpolation returns listed prices and midpoints", abs(at_listed - 2.0) < EXACT_TOLERANCE and abs(halfway - 3.0) < EXACT_TOLERANCE,
           f"call at 55: {at_listed:.2f}, at 52.5: {halfway:.2f}")

    # At-the-money call against a far put costs about 7.7% of the fuel value: the budget must bind
    expensive = build_collar(cycle, one, torch.tensor(1.0), torch.tensor(0.60))
    budget = HEDGE_BUDGET * GALLONS * cycle["row"]["jet_t"]
    record("hedging budget binds on an expensive collar", abs(expensive["net_premium"].item() - budget) < 1e-6 * budget,
           f"net premium {expensive['net_premium'].item() / budget:.6f} x budget")
    cheap = build_collar(cycle, one, torch.tensor(1.10), torch.tensor(0.90))
    record("a collar within the budget is not scaled", abs(cheap["shares"].item() * 50.0 / (GALLONS * 2.0) - 1) < EXACT_TOLERANCE,
           "shares x USO = fuel value")


def check_listed_execution() -> None:
    """One split-crossing cycle with a $32 put just outside the permitted range."""
    quotes = pd.DataFrame({"bid": [1., 2., 4.], "ask": [1.2, 2.2, 4.2]}, index=[28., 32., 36.])
    cycle = {"row": {"uso_t": 33.68, "jet_t": 1., "t": pd.Timestamp("2020-04-17"),
                     "T": pd.Timestamp("2020-05-15")}, "split_factor": 8., "quotes": {"C": quotes, "P": quotes}}
    quotes["mid"] = (quotes["bid"] + quotes["ask"]) / 2
    order = {"requested_ratio": 1., "k_c": 34., "k_p": 31.996}
    missing_put = execute_position(cycle, order, put_range=(.50, .60))
    record("unavailable listed hedge is skipped",
           missing_put["shares"] == 0 and not missing_put.get("budget_binds", False),
           "no eligible put, no position")
    single_quote = interpolate_price(torch.tensor(33.), torch.tensor([32.]), torch.tensor([2.]))
    record("one listed strike has its quoted price", single_quote.item() == 2., "single quote of 2.00")
    record("one observation has a finite empirical CVaR",
           compute_cvar(torch.tensor([.25])).item() == .25, "one loss of 25%")
    midpoint = execute_position(cycle, order)
    record("listed midpoint premium", abs(float(midpoint["net_premium"]) - 3 * float(midpoint["shares"])) < EXACT_TOLERANCE, "3.00 debit")
    trade = execute_position(cycle, order, use_spread=True)
    record("listed strikes respect the cap", trade["k_c"] == 36 and trade["k_p"] == 28, "call 36, put 28")
    # $3.20 debit per adjusted share x 12.5 adjusted shares per opening contract.
    contracts = int(HEDGE_BUDGET * GALLONS / (3.2 * 12.5))
    record("bid/ask and whole lots", trade["shares"] == 12.5 * contracts
           and abs(float(trade["net_premium"]) - 40 * contracts) < EXACT_TOLERANCE, f"{contracts} lots")
    expected = contracts * (40 + 28 * 12.5 - (12 * 22.39 + 8.18)) / GALLONS
    actual = compute_real_overrun(cycle, trade, 22.39, 1.)
    record("OCC split deliverable", abs(actual - expected) < EXACT_TOLERANCE, f"overrun {actual:.6f}")


def check_saved_decisions() -> None:
    """Check 6. The decisions saved by policy.py respect the ranges and the hedging budget."""
    decisions = pd.read_csv(PROCESSED / "policy_decisions.csv")
    record("saved hedge ratios are in [0, 1]", decisions["h_raw"].between(0, 1).all() and decisions["h_effective"].between(0, 1 + SAVED_TOLERANCE).all(),
           f"{len(decisions)} months")
    in_ranges = (decisions["k_c_ratio"].between(*CALL_RANGE) & decisions["k_p_ratio"].between(*PUT_RANGE)).all()
    record("saved strikes are inside their ranges", in_ranges, f"calls {CALL_RANGE}, puts {PUT_RANGE}")
    record("saved net premiums respect the hedging budget", (decisions["net_premium_pct"] <= HEDGE_BUDGET + SAVED_TOLERANCE).all(),
           f"largest {decisions['net_premium_pct'].max():.4%} of the fuel budget")


def check_put_call_parity() -> None:
    """Check 7. American options on an asset without dividends: S - K <= C - P <= S - K exp(-r T).

    The bounds are tested with the prices at which they could be traded against us: the lower bound
    with the call ask and the put bid, the upper bound with the call bid and the put ask.
    """
    path = PROCESSED / "options_clean.csv"
    if not path.exists():
        print("  SKIP  put-call parity: data/processed/options_clean.csv is not available")
        return
    cycles = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t", "T"])
    opt = pd.read_csv(path, parse_dates=["date", "exdate"], usecols=["date", "exdate", "dte", "cp", "strike", "bid", "ask"])
    opt = opt[pd.MultiIndex.from_frame(opt[["date", "exdate"]]).isin(pd.MultiIndex.from_frame(cycles[["t", "T"]]))]
    quotes = opt.pivot_table(index=["date", "exdate", "dte", "strike"], columns="cp", values=["bid", "ask"]).dropna()
    quotes.columns = [f"{side}_{cp}" for side, cp in quotes.columns]
    quotes = quotes.reset_index().merge(cycles[["t", "T", "uso_t"]], left_on=["date", "exdate"], right_on=["t", "T"])
    spot, strike = quotes["uso_t"], quotes["strike"]
    discounted_strike = strike * np.exp(-MAX_INTEREST_RATE * quotes["dte"] / 365)
    slack = PARITY_TOLERANCE * spot
    below = quotes["ask_C"] - quotes["bid_P"] < spot - strike - slack
    above = quotes["bid_C"] - quotes["ask_P"] > spot - discounted_strike + slack
    share = (below | above).mean()
    record("put-call parity bounds at the decision dates", share < MAX_PARITY_VIOLATIONS,
           f"{share:.2%} of {len(quotes):,} call-put pairs outside the bounds")


def check_uso_returns() -> None:
    """Check 8. Reproduction of a published number: the OptionMetrics daily return of USO."""
    uso = load_uso_prices()
    gap = compute_return_gap(uso, build_panel(uso, load_jet_prices()))
    record("USO returns match OptionMetrics", gap.max() < RETURN_TOLERANCE,
           f"largest gap {gap.max():.1e}; {(gap > RETURN_ROUNDING).sum()} of {len(gap):,} days differ by more than rounding")


def main() -> None:
    params = json.loads((PROCESSED / "ngarch_params.json").read_text())
    rng = np.random.default_rng(SEED)
    print("Verification of the FuelShield pipeline")
    check_cvar(rng)
    if params["shocks"] == "nig":
        check_nig_shocks(params, rng)
    check_filter(params, rng)
    check_simulator(params)
    check_overrun()
    check_saved_decisions()
    check_listed_execution()
    check_put_call_parity()
    check_uso_returns()
    failed = [name for name, passed in results if not passed]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    if failed:
        raise SystemExit("Failed: " + "; ".join(failed))


if __name__ == "__main__":
    main()
