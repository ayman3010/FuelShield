# Step 8: what are the state variables and the random seed worth?
# Input:  data/processed/monthly_inputs.csv, data/processed/simulations.npz,
#         data/processed/monthly_decisions.csv, data/processed/options_clean.csv
# Output: data/processed/ablation_runs.csv (one row per run),
#         data/processed/ablation_summary.csv (one row per configuration)
#
# The backtest (step 7) evaluates one network. This script puts that result in context:
# 1. Constant strategies, with no state variable. Every constant collar on a grid of hedge ratios
#    and strikes (inside the ranges allowed to the network) is evaluated on the simulated paths of
#    the training months, and the one with the lowest average CVaR is kept. Same for calls only.
#    These are the best decisions a hedger can make without looking at the market.
# 2. Networks on subsets of the state variables: all five, and each one removed in turn.
# 3. Every network is trained with several random seeds, with the hidden size selected in step 6.
# 4. Each strategy is scored like the network of step 7: simulated CVaR (training and validation
#    months) and real overruns on the test months.
# 5. The runs are independent, so they are executed in parallel, one processor thread each.
#
# The test months are used only to report results, never to choose a strategy.

import itertools
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parents[1]
for folder in [SRC, SRC / "models", SRC / "evaluation"]:
    sys.path.insert(0, str(folder))
from backtest import SECOND_CVAR_LEVEL, build_calls_only, compute_real_overrun, execute_position  # noqa: E402
from common import CVAR_LEVEL, PROCESSED, SEED, SPLITS, SUFFIX, compute_tail_mean  # noqa: E402
from policy import (CALL_RANGE, FEATURES, PUT_RANGE, build_collar, compute_cvar,  # noqa: E402
                    compute_overrun, load_cycles, train_policy)

N_SEEDS = 5                          # seeds per network configuration: SEED, SEED + 1, ...
N_WORKERS = 6                        # runs executed at the same time
# Grid of constant strategies (moneyness = strike / USO price at the decision date)
GRID_HEDGE_RATIOS = [0.6, 0.8, 1.0]
GRID_CALL_MONEYNESS = np.round(np.arange(CALL_RANGE[0], 1.1001, 0.01), 2)
GRID_PUT_MONEYNESS = [0.80, 0.85, 0.90, PUT_RANGE[1]]

shared = {}                          # data loaded once in the parent process and inherited by the workers


def load_shared_data() -> None:
    """Load the cycles, the standardised inputs and the realised outcomes into `shared`."""
    _, cycles = load_cycles()
    split = np.array([cycle["row"]["split"] for cycle in cycles])
    features = np.array([[cycle["row"][name] for name in FEATURES] for cycle in cycles])
    mean, std = features[split == "train"].mean(axis=0), features[split == "train"].std(axis=0)
    shared["cycles"] = {name: [cycle for cycle, s in zip(cycles, split) if s == name] for name in SPLITS}
    shared["x"] = {name: torch.tensor(((features - mean) / std)[split == name]) for name in SPLITS}
    shared["outcomes"] = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t"]).set_index("t")
    shared["hidden"] = torch.load(PROCESSED / f"policy{SUFFIX}.pt", weights_only=False)["hidden"]


def score_positions(build_position) -> dict:
    """Score a strategy given as a function (split, month index) -> option position.

    Returns the average simulated CVaR on training and validation months and the statistics of
    the real overrun on the test months.
    """
    scores = {}
    with torch.no_grad():
        for name in ["train", "validation"]:
            simulated = [compute_cvar(compute_overrun(cycle, build_position(name, i))).item()
                         for i, cycle in enumerate(shared["cycles"][name])]
            scores[f"sim_cvar_{name}"] = float(np.mean(simulated))
        real = []
        for i, cycle in enumerate(shared["cycles"]["test"]):
            outcome = shared["outcomes"].loc[cycle["row"]["t"]]
            position = execute_position(cycle, build_position("test", i))
            real.append(compute_real_overrun(cycle, position, outcome["out_uso_T"], outcome["out_jet_T"]))
    real = np.array(real)
    scores.update({"real_cvar": compute_tail_mean(real, CVAR_LEVEL),
                   "real_cvar_second": compute_tail_mean(real, SECOND_CVAR_LEVEL),
                   "real_mean": real.mean(), "real_worst": real.max()})
    return scores


def run_constant_collar(decision: tuple) -> dict:
    """Score one constant collar: the same hedge ratio and strikes every month."""
    hedge_ratio, call_moneyness, put_moneyness = (torch.tensor(float(value)) for value in decision)
    scores = score_positions(lambda name, i: build_collar(shared["cycles"][name][i], hedge_ratio, call_moneyness, put_moneyness))
    return {"configuration": "constant collar", "hedge_ratio": decision[0], "call_moneyness": decision[1],
            "put_moneyness": decision[2], **scores}


def run_constant_calls(decision: tuple) -> dict:
    """Score one constant calls-only strategy."""
    hedge_ratio, call_moneyness = decision
    scores = score_positions(lambda name, i: build_calls_only(shared["cycles"][name][i], call_moneyness, hedge_ratio))
    return {"configuration": "constant calls only", "hedge_ratio": hedge_ratio, "call_moneyness": call_moneyness, **scores}


def run_network(job: tuple) -> dict:
    """Train the network on a subset of the state variables with one seed, then score it."""
    label, feature_names, seed = job
    columns = [FEATURES.index(name) for name in feature_names]
    x = {name: shared["x"][name][:, columns] for name in SPLITS}
    policy, _, best_epoch, _ = train_policy(shared["hidden"], x["train"], shared["cycles"]["train"],
                                            x["validation"], shared["cycles"]["validation"], seed=seed)
    with torch.no_grad():
        decisions = {name: policy(x[name]) for name in SPLITS}

    def build_position(name: str, i: int) -> dict:
        hedge_ratio, call_moneyness, put_moneyness = decisions[name]
        return build_collar(shared["cycles"][name][i], hedge_ratio[i], call_moneyness[i], put_moneyness[i])

    test_hedge, test_call, test_put = (choice.numpy() for choice in decisions["test"])
    return {"configuration": label, "seed": seed, "best_epoch": best_epoch, "hedge_ratio": float(np.median(test_hedge)),
            "call_moneyness": float(np.median(test_call)), "put_moneyness": float(np.median(test_put)),
            **score_positions(build_position)}


def run_job(job: tuple) -> dict:
    """Dispatch one job to its function (the pool needs a single entry point)."""
    kind, argument = job
    return {"collar": run_constant_collar, "calls": run_constant_calls, "network": run_network}[kind](argument)


def main() -> None:
    torch.set_num_threads(1)          # one thread per run; the runs themselves are in parallel
    load_shared_data()

    network_configurations = [("network, all five state variables", FEATURES)]
    network_configurations += [(f"network without {removed}", [name for name in FEATURES if name != removed])
                               for removed in FEATURES]
    seeds = [SEED + k for k in range(N_SEEDS)]
    jobs = [("network", (label, names, seed)) for label, names in network_configurations for seed in seeds]
    jobs += [("collar", decision) for decision in itertools.product(GRID_HEDGE_RATIOS, GRID_CALL_MONEYNESS, GRID_PUT_MONEYNESS)]
    jobs += [("calls", decision) for decision in itertools.product(GRID_HEDGE_RATIOS, np.round(np.arange(*CALL_RANGE, 0.01), 2))]
    print(f"{len(jobs)} runs on {N_WORKERS} workers ({len(network_configurations)} network configurations x {N_SEEDS} seeds, "
          f"hidden size {shared['hidden']})")

    # Workers are forked, so they inherit `shared` without reloading the option file
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as pool:
        runs = pd.DataFrame(pool.map(run_job, jobs, chunksize=1))
    runs.to_csv(PROCESSED / f"ablation_runs{SUFFIX}.csv", index=False, float_format="%.6f")

    # Constant strategies: keep the one with the lowest simulated CVaR on the training months
    score_columns = ["sim_cvar_train", "sim_cvar_validation", "real_cvar", "real_cvar_second", "real_mean", "real_worst"]
    decision_columns = ["hedge_ratio", "call_moneyness", "put_moneyness"]
    summary = []
    for label in ["constant calls only", "constant collar"]:
        candidates = runs[runs["configuration"] == label]
        best = candidates.loc[candidates["sim_cvar_train"].idxmin()]
        summary.append({"configuration": f"best {label}", "runs": len(candidates), **best[decision_columns + score_columns],
                        "real_cvar_min": best["real_cvar"], "real_cvar_max": best["real_cvar"]})
    # Networks: average over the seeds, with the range of the realised CVaR
    for label, _ in network_configurations:
        trained = runs[runs["configuration"] == label]
        summary.append({"configuration": label, "runs": len(trained), **trained[decision_columns + score_columns].mean(),
                        "real_cvar_min": trained["real_cvar"].min(), "real_cvar_max": trained["real_cvar"].max()})
    summary = pd.DataFrame(summary).set_index("configuration")
    summary.to_csv(PROCESSED / f"ablation_summary{SUFFIX}.csv", float_format="%.6f")

    shown = summary.copy()
    for column in score_columns + ["real_cvar_min", "real_cvar_max"]:
        shown[column] = shown[column].map(lambda value: f"{value:.2%}")
    print(f"\nCVaR level {CVAR_LEVEL:.0%} (second level {SECOND_CVAR_LEVEL:.0%}); overruns in % of the fuel budget.")
    print("Constant strategies are selected on sim_cvar_train; network rows are averages over seeds.\n")
    print(shown.round(3).T.to_string())
    print("\nNetwork with all five state variables, by seed:")
    full = runs[runs["configuration"] == network_configurations[0][0]]
    full = full.astype({"seed": int, "best_epoch": int})
    print(full[["seed", "best_epoch", "sim_cvar_train", "sim_cvar_validation", "real_cvar", "real_worst"]].to_string(
        index=False, formatters={column: "{:.2%}".format for column in score_columns}))
    print(f"\nSaved ablation_runs{SUFFIX}.csv and ablation_summary{SUFFIX}.csv")


if __name__ == "__main__":
    main()
