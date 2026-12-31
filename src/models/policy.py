# Step 6: train the neural-network hedging policy on the simulated paths.
# Input:  data/processed/monthly_inputs.csv, data/processed/simulations.npz,
#         data/processed/options_clean.csv
# Output: data/processed/policy.pt, data/processed/policy_decisions.csv,
#         figures/policy_training.png
#
# 1. Loads, for every monthly cycle, the 5 network inputs (USO and jet-fuel NGARCH volatilities,
#    at-the-money implied volatility, basis deviation and 25-delta option skew), the 10,000 simulated (USO_T, jet_T), and
#    the real call and put mid prices at t for the expiry T. The 3 first cycles have no basis
#    deviation (60-day warm-up) and are dropped.
# 2. Standardises the inputs with the mean and standard deviation of the training months only.
# 3. The network (5 inputs -> 2 hidden layers -> 3 outputs) returns:
#      hedge ratio in [0, 1]: the collar covers this share of the dollar value of next month's fuel
#      call moneyness = call strike / USO_t in [1.00, 1.25]
#      put moneyness  = put strike  / USO_t in [0.70, 0.95]. The cap at 0.95 keeps a band between the two
#          strikes: with a pure CVaR objective the network otherwise sets both strikes at USO_t,
#          which turns the collar into a forward and gives away all savings when fuel falls.
# 4. Prices the call and the put at the chosen strikes by linear interpolation of the real mid
#    prices between listed strikes (clipped to the listed range).
# 5. Enforces the hedging budget: if the net premium n x (call - put) exceeds 1% of the fuel
#    budget, the number of contracts is scaled down until it fits. A zero-cost collar always fits.
# 6. Computes the overrun on every simulated path, as a fraction of the fuel budget Q x jet_t:
#      jet_T / jet_t - 1  - collar payoff  + net premium, all per dollar of fuel budget
#    (Q cancels out, so results do not depend on the airline's size).
# 7. Loss = 95% CVaR of the overrun = average of the 500 worst of the 10,000 paths, averaged over
#    the training months. Trained with Adam on all training months at once.
# 8. Early stopping: keeps the weights with the lowest CVaR on the validation months' simulated
#    paths.
# 9. Uses the fixed width of 32 for the full model and feature-removal comparisons.
# 10. Saves the selected network and its decision (hedge ratio, strikes, contracts, net premium) for every
#     cycle, for the out-of-sample test in the next step.
#
# Run with --student-t to train on the Student-t simulations (simulator.py --student-t): inputs and
# outputs then carry the suffix _student and the NIG network is left untouched.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CVAR_LEVEL, FIGURES, GALLONS, HEDGE_BUDGET, PROCESSED, SEED, SPLITS,  # noqa: E402
                    SUFFIX)

FEATURES = ["sigma_uso", "sigma_jet", "atm_iv", "basis_dev", "rr25"]   # network inputs (state variables)
N_OUTPUTS = 3                        # hedge ratio, call moneyness, put moneyness
CALL_RANGE = (1.00, 1.25)            # allowed call strike / USO price at the decision date
PUT_RANGE = (0.70, 0.95)             # allowed put strike / USO price at the decision date
HIDDEN_SIZE = 32                      # frozen width of both hidden layers
EPOCHS = 1500
LEARNING_RATE = 3e-3
VALIDATION_EVERY = 10                # epochs between two evaluations on the validation months

torch.set_default_dtype(torch.float64)


class Policy(nn.Module):
    """Feed-forward network: standardised state variables -> collar of the month."""

    def __init__(self, hidden: int, n_inputs: int = len(FEATURES)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_inputs, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, N_OUTPUTS))

    def forward(self, x: torch.Tensor) -> tuple:
        """Return (hedge ratio, call moneyness, put moneyness), one value per month in x."""
        out = torch.sigmoid(self.net(x))   # each output in (0, 1), then rescaled to its range
        hedge_ratio = out[:, 0]
        call_moneyness = CALL_RANGE[0] + (CALL_RANGE[1] - CALL_RANGE[0]) * out[:, 1]
        put_moneyness = PUT_RANGE[0] + (PUT_RANGE[1] - PUT_RANGE[0]) * out[:, 2]
        return hedge_ratio, call_moneyness, put_moneyness


def interpolate_price(strike: torch.Tensor, listed_strikes: torch.Tensor, listed_prices: torch.Tensor) -> torch.Tensor:
    """Option mid price at a strike, by linear interpolation between the two nearest listed strikes.

    A strike outside the listed range is priced at the nearest listed strike (build_collar never
    asks for one). The result is
    differentiable in the strike, so the network can learn the strikes by gradient descent.
    """
    if len(listed_strikes) == 1:
        return listed_prices[0]
    clamped = strike.clamp(listed_strikes[0], listed_strikes[-1])
    upper = torch.searchsorted(listed_strikes, clamped.detach().reshape(1)).clamp(1, len(listed_strikes) - 1)
    strike_low, strike_high = listed_strikes[upper - 1], listed_strikes[upper]
    price_low, price_high = listed_prices[upper - 1], listed_prices[upper]
    return (price_low + (price_high - price_low) * (clamped - strike_low) / (strike_high - strike_low)).squeeze()


def load_cycles() -> tuple:
    """Load everything the policy needs for each monthly cycle.

    Returns (inputs, cycles). inputs is the table of network inputs. cycles is a list with one
    dictionary per usable month:
        row     the month's line of inputs (dates, prices at t, state variables, split)
        uso_T   simulated USO prices at T (one per path)
        jet_T   simulated jet-fuel prices at T (same paths)
        calls   (listed strikes, mid prices) of the calls quoted at t for expiry T
        puts    (listed strikes, mid prices) of the puts quoted at t for expiry T
    Months with a missing state variable are dropped.
    """
    inputs = pd.read_csv(PROCESSED / f"monthly_inputs{SUFFIX}.csv", parse_dates=["t", "T"])
    with np.load(PROCESSED / f"simulations{SUFFIX}.npz") as archive:
        uso_paths, jet_paths = archive["uso_T"], archive["jet_T"]
    if uso_paths.shape != jet_paths.shape or len(uso_paths) != len(inputs):
        raise ValueError("Simulation paths and monthly inputs have inconsistent dimensions")
    opt = pd.read_csv(PROCESSED / "options_clean.csv", parse_dates=["date", "exdate"],
                      usecols=["date", "exdate", "cp", "strike", "mid", "bid", "ask", "split_factor", "iv", "delta"])
    # Keep only the option chains quoted on a decision date t for its expiry T
    decision_chains = pd.MultiIndex.from_frame(inputs[["t", "T"]])
    opt = opt[pd.MultiIndex.from_frame(opt[["date", "exdate"]]).isin(decision_chains)]
    chains = {key: chain for key, chain in opt.groupby(["date", "exdate"])}

    # Risk reversal uses only the opening chain for the hedge expiry.
    def iv_at_delta(side, target):
        valid = side.dropna(subset=["iv", "delta"]).sort_values("delta")
        if valid.empty or not valid.delta.min() <= target <= valid.delta.max():
            return np.nan
        return float(np.interp(target, valid.delta, valid.iv))

    skew = {}
    for key, chain in chains.items():
        skew[key] = iv_at_delta(chain[chain.cp == "C"], .25) - iv_at_delta(chain[chain.cp == "P"], -.25)
    inputs["rr25"] = [skew.get(key, np.nan) for key in zip(inputs.t, inputs["T"])]
    cycles = []
    for k, row in inputs.iterrows():
        if row[FEATURES].isna().any():
            continue
        chain = chains[(row["t"], row["T"])]
        sides = {}
        quotes = {}
        for cp in ["C", "P"]:
            side = chain[chain["cp"] == cp].groupby("strike")["mid"].mean().sort_index()
            quotes[cp] = chain[chain["cp"] == cp].groupby("strike")[["mid", "ask", "bid"]].mean().sort_index()
            sides[cp] = (torch.tensor(side.index.to_numpy()), torch.tensor(side.to_numpy()))
        cycles.append({"row": row, "quotes": quotes, "split_factor": float(chain["split_factor"].iloc[0]), "uso_T": torch.tensor(uso_paths[k].astype(np.float64)),
                       "jet_T": torch.tensor(jet_paths[k].astype(np.float64)),
                       "calls": sides["C"], "puts": sides["P"]})
    return inputs, cycles


def build_collar(cycle: dict, hedge_ratio, call_moneyness, put_moneyness) -> dict:
    """Turn a decision (hedge ratio, two moneyness levels) into a priced collar within the budget.

    Returns the strikes k_c and k_p, the mid prices call and put, the number of USO shares covered
    (shares, the same for calls and puts) and the net premium paid, in dollars.
    A strike outside the listed strikes is moved to the nearest listed one, so the strike that is
    priced is always the strike that is paid at expiry.
    """
    uso_t, jet_t = cycle["row"]["uso_t"], cycle["row"]["jet_t"]
    k_c = (call_moneyness * uso_t).clamp(cycle["calls"][0][0], cycle["calls"][0][-1])
    k_p = (put_moneyness * uso_t).clamp(cycle["puts"][0][0], cycle["puts"][0][-1])
    call = interpolate_price(k_c, *cycle["calls"])
    put = interpolate_price(k_p, *cycle["puts"])
    # The collar covers hedge_ratio x the dollar value of the fuel: shares x USO_t = ratio x Q x jet_t
    shares = hedge_ratio * GALLONS * jet_t / uso_t
    net_premium = shares * (call - put)
    # Hedging budget: scale the number of contracts down when the net premium is too high
    budget = HEDGE_BUDGET * GALLONS * jet_t
    scale = torch.where(net_premium > budget, budget / net_premium.clamp(min=1e-12), torch.ones_like(net_premium))
    shares = shares * scale
    return {"requested_ratio": hedge_ratio, "k_c": k_c, "k_p": k_p, "call": call, "put": put, "shares": shares, "net_premium": shares * (call - put)}


def build_no_hedge() -> dict:
    """The empty position: no options, no premium."""
    zero = torch.tensor(0.0)
    return {"shares": zero, "k_c": zero, "k_p": zero, "net_premium": zero}


def compute_overrun(cycle: dict, collar: dict) -> torch.Tensor:
    """Budget overrun on every path, as a fraction of the fuel budget Q x jet_t.

    overrun = [Q (jet_T - jet_t) - collar payoff + net premium] / (Q jet_t); positive = over budget.
    """
    uso_T, jet_T = cycle["uso_T"], cycle["jet_T"]
    jet_t = cycle["row"]["jet_t"]
    payoff = collar["shares"] * (torch.relu(uso_T - collar["k_c"]) - torch.relu(collar["k_p"] - uso_T))
    return (GALLONS * (jet_T - jet_t) - payoff + collar["net_premium"]) / (GALLONS * jet_t)


def compute_cvar(losses: torch.Tensor) -> torch.Tensor:
    """Empirical CVaR at CVAR_LEVEL: mean of the worst (1 - level) share of the losses."""
    n_tail = max(1, int(round((1 - CVAR_LEVEL) * len(losses))))
    return torch.topk(losses, n_tail).values.mean()


def compute_mean_cvar(policy: Policy, x: torch.Tensor, cycles: list) -> torch.Tensor:
    """Training loss: simulated CVaR of the policy's collar, averaged over the months.

    The loop is over months because every month has its own list of strikes; the 10,000 paths of
    a month are handled as one vector.
    """
    hedge_ratio, call_moneyness, put_moneyness = policy(x)
    monthly_cvar = [compute_cvar(compute_overrun(cycle, build_collar(cycle, hedge_ratio[i], call_moneyness[i],
                                                                     put_moneyness[i])))
                    for i, cycle in enumerate(cycles)]
    return torch.stack(monthly_cvar).mean()


def train_policy(hidden: int, x_train, cycles_train, x_validation, cycles_validation, seed: int = SEED) -> tuple:
    """Train one network and keep the weights with the lowest validation CVaR (early stopping).

    The number of inputs is the number of columns of x_train, so the same function trains the
    network on any subset of the state variables.

    Returns (policy, best validation CVaR, epoch of the best weights, history), where history is
    a list of (epoch, training CVaR, validation CVaR).
    """
    torch.manual_seed(seed)
    policy = Policy(hidden, x_train.shape[1])
    optimiser = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    best_cvar, best_weights, best_epoch = np.inf, None, 0
    history = []
    for epoch in range(EPOCHS):
        optimiser.zero_grad()
        loss = compute_mean_cvar(policy, x_train, cycles_train)
        loss.backward()
        optimiser.step()
        if epoch % VALIDATION_EVERY == 0:
            with torch.no_grad():
                validation_cvar = compute_mean_cvar(policy, x_validation, cycles_validation).item()
            history.append((epoch, loss.item(), validation_cvar))
            if validation_cvar < best_cvar:
                best_weights = {name: weight.clone() for name, weight in policy.state_dict().items()}
                best_cvar, best_epoch = validation_cvar, epoch
    policy.load_state_dict(best_weights)
    return policy, best_cvar, best_epoch, history


def plot_training(history: list, no_hedge_cvar: dict) -> Path:
    """Plot the simulated CVaR on training and validation months during training."""
    FIGURES.mkdir(exist_ok=True)
    epochs, train_cvar, validation_cvar = zip(*history)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(epochs, train_cvar, label="training months", color="#2f6fb3")
    ax.plot(epochs, validation_cvar, label="validation months", color="#c26a1b")
    ax.axhline(no_hedge_cvar["train"], color="#2f6fb3", ls=":", lw=1, label="no hedge, training")
    ax.axhline(no_hedge_cvar["validation"], color="#c26a1b", ls=":", lw=1, label="no hedge, validation")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Simulated {CVAR_LEVEL:.0%} CVaR of overrun")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIGURES / f"policy_training{SUFFIX}.png"
    fig.savefig(path, dpi=200)
    return path


def main() -> None:
    torch.set_num_threads(1)
    inputs, cycles = load_cycles()
    split = np.array([cycle["row"]["split"] for cycle in cycles])
    features = np.array([[cycle["row"][name] for name in FEATURES] for cycle in cycles])

    # Step 2: standardise with training statistics only
    mean, std = features[split == "train"].mean(axis=0), features[split == "train"].std(axis=0)
    x_all = torch.tensor((features - mean) / std)

    months = {name: np.where(split == name)[0] for name in SPLITS}
    x_train, x_validation = x_all[months["train"]], x_all[months["validation"]]
    cycles_train = [cycles[i] for i in months["train"]]
    cycles_validation = [cycles[i] for i in months["validation"]]
    print(f"Months: train {len(months['train'])}, validation {len(months['validation'])}, test {len(months['test'])}\n")

    # Reference: simulated CVaR without any hedge, by sample
    no_hedge_cvar = {name: np.mean([compute_cvar(compute_overrun(cycles[i], build_no_hedge())).item()
                                    for i in months[name]]) for name in SPLITS}

    hidden = HIDDEN_SIZE
    policy, validation_cvar, epoch, history = train_policy(
        hidden, x_train, cycles_train, x_validation, cycles_validation
    )
    print(f"Fixed width {hidden}: best validation CVaR {validation_cvar:.2%} at epoch {epoch}")

    # Step 10: the selected network's decision for every cycle
    rows = []
    with torch.no_grad():
        hedge_ratio, call_moneyness, put_moneyness = policy(x_all)
        for i, cycle in enumerate(cycles):
            collar = build_collar(cycle, hedge_ratio[i], call_moneyness[i], put_moneyness[i])
            simulated_cvar = compute_cvar(compute_overrun(cycle, collar)).item()
            fuel_budget = GALLONS * cycle["row"]["jet_t"]
            rows.append({"t": cycle["row"]["t"], "T": cycle["row"]["T"], "split": cycle["row"]["split"],
                         "h_raw": hedge_ratio[i].item(),
                         "h_effective": collar["shares"].item() * cycle["row"]["uso_t"] / fuel_budget,
                         "k_c_ratio": collar["k_c"].item() / cycle["row"]["uso_t"],
                         "k_p_ratio": collar["k_p"].item() / cycle["row"]["uso_t"],
                         "k_c": collar["k_c"].item(), "k_p": collar["k_p"].item(), "call_mid": collar["call"].item(),
                         "put_mid": collar["put"].item(), "shares": collar["shares"].item(),
                         "net_premium": collar["net_premium"].item(),
                         "net_premium_pct": collar["net_premium"].item() / fuel_budget,
                         "sim_cvar_policy": simulated_cvar})
    decisions = pd.DataFrame(rows)

    print(f"Simulated {CVAR_LEVEL:.0%} CVaR of the overrun (% of fuel budget), average over months:")
    for name in SPLITS:
        in_split = decisions["split"] == name
        print(f"  {name:10s}  no hedge {no_hedge_cvar[name]:6.2%}   "
              f"policy {decisions.loc[in_split, 'sim_cvar_policy'].mean():6.2%}")
    print("\nWhat the policy chooses (all months):")
    print(decisions[["h_raw", "h_effective", "k_c_ratio", "k_p_ratio", "net_premium_pct"]].describe().round(3).to_string())
    print("\nCorrelation of each choice with each input:")
    choices = ["h_effective", "k_c_ratio", "k_p_ratio"]
    correlations = pd.DataFrame(features, columns=FEATURES).join(decisions[choices]).corr()
    print(correlations.loc[FEATURES, choices].round(2).to_string())

    torch.save({"state_dict": policy.state_dict(), "hidden": hidden, "features": FEATURES,
                "mean": mean, "std": std}, PROCESSED / f"policy{SUFFIX}.pt")
    decisions.to_csv(PROCESSED / f"policy_decisions{SUFFIX}.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    figure_path = plot_training(history, no_hedge_cvar)
    print(f"\nSaved policy{SUFFIX}.pt, policy_decisions{SUFFIX}.csv and {figure_path}")


if __name__ == "__main__":
    main()
