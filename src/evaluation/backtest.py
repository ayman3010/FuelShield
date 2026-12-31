# Step 7: out-of-sample test on real data. Applies the frozen network and three benchmarks to the
# real test months and compares the real budget overruns.
# Input:  data/processed/policy.pt, data/processed/monthly_inputs.csv,
#         data/processed/monthly_decisions.csv, data/processed/simulations.npz,
#         data/processed/options_clean.csv
# Output: data/processed/backtest_monthly.csv, data/processed/backtest_summary.csv,
#         figures/backtest_results.png
#
# 1. Loads the trained network exactly as saved in step 6 (weights and input standardisation from
#    the training months). Nothing is re-estimated or re-trained.
# 2. Builds four strategies, at listed midpoints (call ask and put bid in the sensitivity check), whole lots, a common 1% premium cap
#    and the same rule that scales contracts down when the budget is exceeded:
#      no hedge      : no options
#      calls only    : at-the-money calls covering 100% of the fuel value
#      fixed collar  : put at 0.95 x USO_t, call at 1.05 x USO_t, covering 100% of the fuel value
#      network collar: hedge ratio and strikes chosen each month by the network
# 3. Computes each strategy's real overrun every month with the real USO and jet-fuel prices at T,
#    as a fraction of the fuel budget: jet_T / jet_t - 1 - collar payoff + net premium.
# 4. Computes the metrics on the test months: 95% CVaR (average of the 4 worst of 80 months), 90%
#    CVaR (worst 8), mean overrun, standard deviation, share of months over budget, worst month and
#    average net premium.
# 5. Block bootstrap: resamples the test months 10,000 times in blocks of 6 consecutive months (bad
#    months come in clusters), with the same draws for every strategy. Gives a 90% confidence
#    interval for each CVaR and the share of resamples where the network beats each benchmark.
# 6. Compares the CVaR the simulator predicted for the network in the test months with the CVaR
#    that actually happened, to see whether the simulator was too optimistic.
# 7. Lists the worst real months for the unhedged airline and what each strategy paid in them.
# 8. Saves the monthly results, the summary table and a figure.
#
# Run with --student-t to test the network trained on the Student-t simulations (policy.py
# --student-t): inputs and outputs then carry the suffix _student. The benchmarks do not depend on
# the simulator, so only the network collar and its predicted CVaR change.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "models"))
from common import (USO_REVERSE_SPLIT, CVAR_LEVEL, FIGURES, FIXED_COLLAR_CALL, FIXED_COLLAR_PUT, GALLONS,  # noqa: E402
                    HEDGE_BUDGET, PROCESSED, SEED, STRATEGIES, SUFFIX, compute_tail_mean)
from policy import (CALL_RANGE, PUT_RANGE, Policy, build_collar, build_no_hedge, compute_cvar, compute_overrun,  # noqa: E402
                    interpolate_price, load_cycles)

SECOND_CVAR_LEVEL = 0.90             # second, less extreme tail reported next to CVAR_LEVEL
N_BOOTSTRAP = 10_000                 # block-bootstrap resamples of the test months
BLOCK_LENGTH = 6                     # consecutive months per bootstrap block
CI_PERCENTILES = (5, 95)             # bounds of the 90% bootstrap confidence interval
N_WORST_MONTHS = 6                   # worst unhedged months listed at the end
COLORS = {"no hedge": "#9aa5b1", "calls only": "#7b61a8", "fixed collar": "#2f9e8f", "network collar": "#c26a1b"}


def build_calls_only(cycle: dict, call_moneyness: float = 1.0, hedge_ratio: float = 1.0) -> dict:
    """Calls without a put: by default at-the-money calls on 100% of the fuel value (the benchmark).

    The number of calls is cut when their premium exceeds the hedging budget.
    """
    uso_t, jet_t = cycle["row"]["uso_t"], cycle["row"]["jet_t"]
    k_c = (torch.tensor(call_moneyness) * uso_t).clamp(cycle["calls"][0][0], cycle["calls"][0][-1])
    call = interpolate_price(k_c, *cycle["calls"])
    shares = torch.tensor(hedge_ratio) * GALLONS * jet_t / uso_t
    shares = torch.minimum(shares, HEDGE_BUDGET * GALLONS * jet_t / call)
    return {"requested_ratio": hedge_ratio, "k_c": k_c, "k_p": torch.tensor(0.0), "call": call, "shares": shares, "net_premium": shares * call}


def execute_position(cycle: dict, target: dict, *, use_spread=False, call_range=CALL_RANGE, put_range=PUT_RANGE) -> dict:
    """Map a continuous policy target to listed strikes and whole opening contracts."""
    if "requested_ratio" not in target:
        return build_no_hedge()
    spot = cycle["row"]["uso_t"]
    budget = GALLONS * cycle["row"]["jet_t"]
    has_put = float(target["k_p"]) > 0
    strikes, prices = {}, {}
    for side, field, bounds, quote in [("C", "k_c", call_range, "ask"), ("P", "k_p", put_range, "bid")]:
        if side == "P" and not has_put:
            strikes[field], prices[side] = 0.0, 0.0
            continue
        chain = cycle["quotes"][side]
        if has_put and bounds is not None:
            chain = chain.loc[(chain.index >= bounds[0] * spot) & (chain.index <= bounds[1] * spot)]
        if chain.empty:
            return build_no_hedge()
        # Ascending strike order gives the lower strike on an exact tie.
        strike = chain.index[np.argmin(abs(chain.index - float(target[field])))]
        strikes[field], prices[side] = strike, chain.loc[strike, quote if use_spread else "mid"]
    debit = prices["C"] - prices["P"]
    shares = float(target["requested_ratio"]) * budget / spot
    budget_binds = shares * debit > HEDGE_BUDGET * budget
    if debit > 0:
        shares = min(shares, HEDGE_BUDGET * budget / debit)
    lot = 100.0 / cycle["split_factor"]
    shares = np.floor(shares / lot) * lot
    return {**{field: torch.tensor(k) for field, k in strikes.items()},
            "shares": torch.tensor(shares), "net_premium": torch.tensor(shares * debit), "budget_binds": budget_binds}


def compute_real_overrun(cycle: dict, collar: dict, uso_T: float, jet_T: float) -> float:
    """Overrun of a position with the prices that really occurred at T (a single scenario)."""
    # OCC memo 46961: each pre-split contract delivered 12 new shares plus $8.18.
    if cycle["row"]["t"] < USO_REVERSE_SPLIT <= cycle["row"]["T"]:
        uso_T = (12 * uso_T + 8.18) / 12.5
    realised = dict(cycle, uso_T=torch.tensor([uso_T]), jet_T=torch.tensor([jet_T]))
    return compute_overrun(realised, collar).item()


def draw_block_indices(n_months: int, rng: np.random.Generator) -> np.ndarray:
    """One block-bootstrap resample: indices of n_months months drawn in blocks of BLOCK_LENGTH.

    Blocks start at random months and wrap around the end of the sample (circular bootstrap).
    """
    starts = rng.integers(0, n_months, size=int(np.ceil(n_months / BLOCK_LENGTH)))
    return np.concatenate([(start + np.arange(BLOCK_LENGTH)) % n_months for start in starts])[:n_months]


def run_strategies(policy: Policy, saved: dict, test_cycles: list, outcomes: pd.DataFrame, *, use_spread=False) -> pd.DataFrame:
    """Apply the four strategies to every test month and return their real overruns and premiums."""
    features = np.array([[cycle["row"][name] for name in saved["features"]] for cycle in test_cycles])
    x = torch.tensor((features - saved["mean"]) / saved["std"])
    one = torch.tensor(1.0)
    rows = []
    with torch.no_grad():
        hedge_ratio, call_moneyness, put_moneyness = policy(x)
        for i, cycle in enumerate(test_cycles):
            outcome = outcomes.loc[cycle["row"]["t"]]
            jet_t = cycle["row"]["jet_t"]
            positions = {
                "no hedge": build_no_hedge(),
                "calls only": build_calls_only(cycle),
                "fixed collar": build_collar(cycle, one, torch.tensor(FIXED_COLLAR_CALL), torch.tensor(FIXED_COLLAR_PUT)),
                "network collar": build_collar(cycle, hedge_ratio[i], call_moneyness[i], put_moneyness[i]),
            }
            positions = {name: execute_position(cycle, target, use_spread=use_spread) for name, target in positions.items()}
            row = {"t": cycle["row"]["t"], "T": cycle["row"]["T"], "jet_change": outcome["out_jet_T"] / jet_t - 1}
            for name, position in positions.items():
                row[name] = compute_real_overrun(cycle, position, outcome["out_uso_T"], outcome["out_jet_T"])
                if name != "no hedge":
                    row[f"{name} call strike"] = float(position["k_c"])
                    row[f"{name} put strike"] = float(position["k_p"])
                    row[f"{name} opening contracts"] = round(float(position["shares"]) * cycle["split_factor"] / 100)
                row[f"{name} premium"] = position["net_premium"].item() / (GALLONS * jet_t)
            # Step 6: what the simulator expected for the network collar in this month
            row["network predicted cvar"] = compute_cvar(compute_overrun(cycle, positions["network collar"])).item()
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(monthly: pd.DataFrame) -> pd.DataFrame:
    """Risk metrics of each strategy on the test months, with block-bootstrap confidence intervals."""
    overruns = monthly[STRATEGIES].to_numpy()          # months x strategies
    n_months = len(monthly)
    summary = []
    for s, name in enumerate(STRATEGIES):
        values = overruns[:, s]
        summary.append({"strategy": name, f"CVaR {CVAR_LEVEL:.0%}": compute_tail_mean(values, CVAR_LEVEL),
                        f"CVaR {SECOND_CVAR_LEVEL:.0%}": compute_tail_mean(values, SECOND_CVAR_LEVEL),
                        "mean overrun": values.mean(), "std": values.std(), "months over budget": (values > 0).mean(),
                        "worst month": values.max(), "avg net premium": monthly[f"{name} premium"].mean()})
    summary = pd.DataFrame(summary).set_index("strategy")

    # Step 5: block bootstrap, with the same resampled months for every strategy
    rng = np.random.default_rng(SEED)
    bootstrap_cvar = np.empty((N_BOOTSTRAP, len(STRATEGIES)))
    for b in range(N_BOOTSTRAP):
        resampled = overruns[draw_block_indices(n_months, rng)]
        for s in range(len(STRATEGIES)):
            bootstrap_cvar[b, s] = compute_tail_mean(resampled[:, s], CVAR_LEVEL)
    network = STRATEGIES.index("network collar")
    for s, name in enumerate(STRATEGIES):
        summary.loc[name, f"CVaR {CVAR_LEVEL:.0%} CI low"] = np.percentile(bootstrap_cvar[:, s], CI_PERCENTILES[0])
        summary.loc[name, f"CVaR {CVAR_LEVEL:.0%} CI high"] = np.percentile(bootstrap_cvar[:, s], CI_PERCENTILES[1])
        summary.loc[name, "network beats it"] = (
            np.nan if s == network else (bootstrap_cvar[:, network] < bootstrap_cvar[:, s]).mean())
    delta = bootstrap_cvar[:, network] - bootstrap_cvar[:, STRATEGIES.index("fixed collar")]
    summary.loc["network collar", ["paired delta low", "paired delta high"]] = np.percentile(delta, CI_PERCENTILES)
    return summary


def plot_results(monthly: pd.DataFrame, summary: pd.DataFrame) -> Path:
    """Left: monthly overrun, no hedge against network collar. Right: realised CVaR by strategy."""
    FIGURES.mkdir(exist_ok=True)
    fig, (ax_time, ax_bar) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for name in ["no hedge", "network collar"]:
        ax_time.plot(monthly["T"], monthly[name], color=COLORS[name], lw=1.4 if name == "network collar" else 1,
                     label=name, marker="o", ms=2.5)
    ax_time.axhline(0, color="#1f2933", lw=0.8)
    ax_time.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax_time.set_ylabel("Real overrun, % of fuel budget")
    ax_time.set_title("Monthly overrun in the test period", fontsize=10)
    ax_time.legend(frameon=False, fontsize=8)
    positions = np.arange(len(STRATEGIES))
    cvars = summary[f"CVaR {CVAR_LEVEL:.0%}"].to_numpy()
    ax_bar.bar(positions, cvars, color=[COLORS[name] for name in STRATEGIES])
    for position, value in zip(positions, cvars):
        ax_bar.text(position, value + 0.005, f"{value:.1%}", ha="center", fontsize=9)
    ax_bar.set_xticks(positions, STRATEGIES, fontsize=8)
    ax_bar.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax_bar.set_title(f"{CVAR_LEVEL:.0%} CVaR of real overrun (lower is better)", fontsize=10)
    for ax in (ax_time, ax_bar):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIGURES / f"backtest_results{SUFFIX}.png"
    fig.savefig(path, dpi=200)
    return path


def main() -> None:
    # Step 1: the network exactly as saved
    saved = torch.load(PROCESSED / f"policy{SUFFIX}.pt", weights_only=False)
    policy = Policy(saved["hidden"], len(saved["features"]))
    policy.load_state_dict(saved["state_dict"])
    policy.eval()

    _, cycles = load_cycles()
    outcomes = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t"]).set_index("t")
    test_cycles = [cycle for cycle in cycles if cycle["row"]["split"] == "test"]

    # Steps 2-5
    monthly = run_strategies(policy, saved, test_cycles, outcomes)
    print(f"Test months: {len(monthly)}   ({monthly['t'].min().date()} -> {monthly['T'].max().date()})\n")
    spread = run_strategies(policy, saved, test_cycles, outcomes, use_spread=True)
    summarise(spread).to_csv(PROCESSED / f"backtest_bidask_summary{SUFFIX}.csv")
    summary = summarise(monthly)

    percent_columns = [column for column in summary.columns if column != "network beats it"]
    shown = summary.copy()
    for column in percent_columns:
        shown[column] = shown[column].map(lambda value: f"{value:.2%}")
    shown["network beats it"] = summary["network beats it"].map(lambda share: "" if np.isnan(share) else f"{share:.0%}")
    print("Real overruns in the test months, % of the fuel budget (positive = over budget):")
    print(shown.T.to_string())

    # Step 6
    predicted = monthly["network predicted cvar"].mean()
    realised = summary.loc["network collar", f"CVaR {CVAR_LEVEL:.0%}"]
    print(f"\nNetwork collar: CVaR {CVAR_LEVEL:.0%} predicted by the simulator (average over test months) "
          f"{predicted:.2%}   realised {realised:.2%}")

    # Step 7
    worst = monthly.nlargest(N_WORST_MONTHS, "no hedge")
    print("\nWorst real months for the unhedged airline (overrun, % of fuel budget):")
    print(worst[["t", "T", "jet_change"] + STRATEGIES].to_string(
        index=False, formatters={column: "{:.1%}".format for column in ["jet_change"] + STRATEGIES}))

    # Step 8
    monthly.to_csv(PROCESSED / f"backtest_monthly{SUFFIX}.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    summary.to_csv(PROCESSED / f"backtest_summary{SUFFIX}.csv", float_format="%.6f")
    figure_path = plot_results(monthly, summary)
    print(f"\nSaved backtest_monthly{SUFFIX}.csv, backtest_summary{SUFFIX}.csv and {figure_path}")


if __name__ == "__main__":
    main()
