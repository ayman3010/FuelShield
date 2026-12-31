# Step 5: Monte Carlo market simulator. For every monthly cycle, simulates 10,000 joint paths of
# USO and jet fuel from the decision date t to the expiry T under the real-world measure P.
# Input:  data/processed/ngarch_params.json, data/processed/ngarch_daily.csv,
#         data/processed/monthly_decisions.csv, data/raw/uso_prices.csv
# Output: data/processed/simulations.npz, data/processed/monthly_inputs.csv,
#         figures/simulator_calibration.png
#
# 1. Loads the NGARCH parameters estimated on the training period. They stay frozen for every
#    cycle, including validation and test.
# 2. Computes the starting variances: h(t+1) for each asset, from the variance and shock observed
#    on day t. This is the volatility the airline can measure at the decision date.
# 3. Counts the number of trading days between t and T from the USO trading calendar (the exchange
#    calendar is known in advance, so this is not look-ahead).
# 4. Draws the daily shocks: correlated normals with correlation rho (the Gaussian copula), each
#    mapped to the fitted NIG of its asset (standardised to variance 1) through a fine table of its
#    distribution function. rho is the basis risk.
# 5. Runs the NGARCH recursion day by day: return = mu + sqrt(h) * z, then the variance is updated
#    with the same equation as in the estimation. Prices are rebuilt as S_T = S_t * exp(sum of
#    returns), so they can never be negative.
# 6. Keeps only the prices at T (USO_T and jet_T), which is all the collar payoff and the fuel bill
#    need. Every cycle uses its own fixed random seed so results are reproducible.
# 7. Saves the network inputs for every cycle: NGARCH volatilities of USO and jet fuel (annualised),
#    at-the-money implied volatility, and basis deviation.
# 8. Checks the simulator against reality: for every cycle, where the realised jet-fuel and USO
#    prices fall in the simulated distribution (the PIT). If the simulator is right, the realised
#    price lands above the simulated 95th percentile in 5% of months, and the PIT is uniform.
#
# Run with --student-t to simulate with the Student-t shocks of ngarch.py --student-t: inputs and
# outputs then carry the suffix _student and the NIG files are left untouched.

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (FIGURES, N_PATHS, PROCESSED, SEED, SPLITS, SUFFIX,  # noqa: E402
                    annualise_volatility, load_uso_prices, update_variance)
from ngarch import build_nig_table  # noqa: E402

VARIANCE_PARAMS = ["omega", "alpha", "beta", "theta"]   # arguments of update_variance, in order
TAIL = 0.05              # each tail of the calibration check: below 5%, above 95%
N_PIT_BINS = 10          # bars of the PIT histogram


def build_shock_tables(params: dict) -> dict:
    """Tabulate the NIG distribution function of each asset once, before any simulation.

    Returns {asset index: (grid, cdf)}. Empty for Student-t shocks, which need no table.
    """
    return {i: build_nig_table(p["a"], p["b"]) for i, p in enumerate([params["uso"], params["jet"]]) if "a" in p}


def simulate_terminal_prices(params: dict, shock_tables: dict, h_uso: float, h_jet: float, uso_t: float,
                             jet_t: float, n_days: int, n_paths: int, rng: np.random.Generator) -> tuple:
    """Simulate the USO and jet-fuel prices n_days ahead under P.

    h_uso and h_jet are the variances of the first simulated day, uso_t and jet_t the prices at
    the decision date. Returns two arrays of n_paths terminal prices; path k of USO and path k of
    jet fuel belong to the same scenario.
    """
    asset_params = [params["uso"], params["jet"]]
    rho = params["rho"]
    h = np.array([np.full(n_paths, h_uso), np.full(n_paths, h_jet)])
    log_return = np.zeros((2, n_paths))
    z = np.empty((2, n_paths))
    for _ in range(n_days):
        # Correlated standard normals: the Gaussian copula
        normal_uso = rng.standard_normal(n_paths)
        normal_jet = rho * normal_uso + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
        # Each normal is mapped to a shock of its asset: z = F^-1(Phi(x))
        for i, (p, normal) in enumerate(zip(asset_params, [normal_uso, normal_jet])):
            if i in shock_tables:
                grid, cdf = shock_tables[i]
                z[i] = np.interp(norm.cdf(normal), cdf, grid)
            else:
                nu = p["nu"]
                z[i] = student_t.ppf(norm.cdf(normal), df=nu) * np.sqrt((nu - 2) / nu)
        # Return of the day, then variance of the next day
        for i, p in enumerate(asset_params):
            log_return[i] += p["mu"] + np.sqrt(h[i]) * z[i]
            h[i] = update_variance(*(p[name] for name in VARIANCE_PARAMS), h[i], z[i])
    return uso_t * np.exp(log_return[0]), jet_t * np.exp(log_return[1])


def compute_pit(simulated: np.ndarray, realised: np.ndarray) -> np.ndarray:
    """Probability integral transform: share of a cycle's simulated prices below the realised price."""
    return (simulated < realised[:, None]).mean(axis=1)


def plot_calibration(pit_jet: np.ndarray, cycles: pd.DataFrame) -> Path:
    """Histogram of the jet-fuel PIT, training cycles against validation and test cycles."""
    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    panels = [("Training cycles", cycles["split"] == "train"),
              ("Validation and test cycles", cycles["split"] != "train")]
    for ax, (label, in_panel) in zip(axes, panels):
        ax.hist(pit_jet[in_panel.to_numpy()], bins=N_PIT_BINS, range=(0, 1), color="#c26a1b", alpha=0.85,
                edgecolor="white")
        ax.axhline(in_panel.sum() / N_PIT_BINS, color="#1f2933", ls="--", lw=1)   # uniform reference
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Percentile of realised jet-fuel price in simulated distribution")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Number of months")
    fig.tight_layout()
    path = FIGURES / f"simulator_calibration{SUFFIX}.png"
    fig.savefig(path, dpi=200)
    return path


def main() -> None:
    params = json.loads((PROCESSED / f"ngarch_params{SUFFIX}.json").read_text())
    daily = pd.read_csv(PROCESSED / f"ngarch_daily{SUFFIX}.csv", parse_dates=["date"]).set_index("date")
    cycles = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t", "T"])
    trading_days = load_uso_prices()["date"]
    shock_tables = build_shock_tables(params)

    # Steps 2-6: simulate every cycle from its decision date t to its expiry T
    n_cycles = len(cycles)
    sim_uso = np.empty((n_cycles, N_PATHS), dtype=np.float32)
    sim_jet = np.empty((n_cycles, N_PATHS), dtype=np.float32)
    inputs = []
    for k, cycle in cycles.iterrows():
        # Variance of day t+1, known at t from the variance and the shock of day t
        state = daily.loc[daily.index <= cycle["t"]].iloc[-1]
        h_uso = update_variance(*(params["uso"][name] for name in VARIANCE_PARAMS), state["h_uso"], state["z_uso"])
        h_jet = update_variance(*(params["jet"][name] for name in VARIANCE_PARAMS), state["h_jet"], state["z_jet"])
        n_days = int(((trading_days > cycle["t"]) & (trading_days <= cycle["T"])).sum())
        rng = np.random.default_rng(SEED + k)   # one seed per cycle: reproducible and independent
        sim_uso[k], sim_jet[k] = simulate_terminal_prices(params, shock_tables, h_uso, h_jet, cycle["uso_t"],
                                                          cycle["jet_t"], n_days, N_PATHS, rng)
        # Step 7: the network inputs of this cycle
        inputs.append({"t": cycle["t"], "T": cycle["T"], "split": cycle["split"], "n_trading_days": n_days,
                       "uso_t": cycle["uso_t"], "jet_t": cycle["jet_t"],
                       "sigma_uso": annualise_volatility(h_uso), "sigma_jet": annualise_volatility(h_jet),
                       "atm_iv": cycle["atm_iv"], "basis_dev": cycle["basis_dev"]})

    inputs = pd.DataFrame(inputs)
    np.savez_compressed(PROCESSED / f"simulations{SUFFIX}.npz", uso_T=sim_uso, jet_T=sim_jet,
                        t=cycles["t"].dt.strftime("%Y-%m-%d").to_numpy(),
                        T=cycles["T"].dt.strftime("%Y-%m-%d").to_numpy())
    inputs.to_csv(PROCESSED / f"monthly_inputs{SUFFIX}.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")

    # Step 8: compare the simulated distributions with what happened
    pit_uso = compute_pit(sim_uso, cycles["out_uso_T"].to_numpy())
    pit_jet = compute_pit(sim_jet, cycles["out_jet_T"].to_numpy())
    simulated_correlation = np.mean([np.corrcoef(np.log(sim_uso[k]), np.log(sim_jet[k]))[0, 1]
                                     for k in range(n_cycles)])
    realised_log_returns = np.log(cycles[["out_uso_T", "out_jet_T"]].to_numpy() / cycles[["uso_t", "jet_t"]].to_numpy())

    print(f"Simulated {n_cycles} cycles x {N_PATHS:,} paths  (trading days per cycle: "
          f"{inputs['n_trading_days'].min()}-{inputs['n_trading_days'].max()})\n")
    print("Network inputs at t (annualised volatilities):")
    print(inputs[["sigma_uso", "sigma_jet", "atm_iv", "basis_dev"]].describe().round(3).to_string())
    print(f"\nCorrelation of one-month log returns: simulated {simulated_correlation:.3f}   "
          f"realised {np.corrcoef(realised_log_returns.T)[0, 1]:.3f}\n")

    print("Calibration: where the realised price falls in the simulated distribution")
    print("  (ideal: 5% above the 95th percentile, 5% below the 5th, 90% inside, mean PIT 0.50)")
    rows = []
    for split in SPLITS:
        in_split = (cycles["split"] == split).to_numpy()
        for name, pit in [("jet fuel", pit_jet), ("USO", pit_uso)]:
            rows.append({"split": split, "asset": name, "months": int(in_split.sum()),
                         "above 95th": f"{(pit[in_split] > 1 - TAIL).mean():.1%}",
                         "below 5th": f"{(pit[in_split] < TAIL).mean():.1%}",
                         "inside 90%": f"{((pit[in_split] >= TAIL) & (pit[in_split] <= 1 - TAIL)).mean():.1%}",
                         "mean PIT": round(float(pit[in_split].mean()), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    figure_path = plot_calibration(pit_jet, cycles)
    print(f"\nSaved simulations{SUFFIX}.npz, monthly_inputs{SUFFIX}.csv and {figure_path}")


if __name__ == "__main__":
    main()
