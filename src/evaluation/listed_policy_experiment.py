"""Exploratory executable-collar policy. Run from the repository root.

Fit a small network to simulated CVaR differences against the fixed collar.
Choose a switching threshold using validation simulations. Historical outcomes
are loaded only after decisions are frozen. The original test period is reused.
"""
from pathlib import Path
import itertools
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

SRC = Path(__file__).resolve().parents[1]
for folder in [SRC, SRC / "models", SRC / "evaluation"]:
    sys.path.insert(0, str(folder))
from backtest import compute_real_overrun, draw_block_indices, execute_position
from common import CVAR_LEVEL, FIXED_COLLAR_CALL, FIXED_COLLAR_PUT, GALLONS, PROCESSED, SEED, compute_tail_mean
from policy import FEATURES, compute_cvar, compute_overrun, load_cycles

FIXED = (1., FIXED_COLLAR_CALL, FIXED_COLLAR_PUT)
ACTIONS = [FIXED] + [a for a in itertools.product([.75, 1.], [1., 1.025, 1.05, 1.075, 1.10],
                                                  [.85, .90, .95]) if a != FIXED]
THRESHOLDS = [0., .005, .01, np.inf]


def action_data(cycle):
    row = cycle["row"]
    spot, budget = row["uso_t"], GALLONS * row["jet_t"]
    inputs, risks, trades = [], [], []
    for ratio, call, put in ACTIONS:
        trade = execute_position(cycle, {"requested_ratio": ratio, "k_c": call*spot, "k_p": put*spot})
        inputs.append([row[f] for f in FEATURES] +
                      [float(trade["k_c"])/spot, float(trade["k_p"])/spot,
                       float(trade["shares"])*spot/budget, float(trade["net_premium"])/budget])
        risks.append(float(compute_cvar(compute_overrun(cycle, trade))))
        trades.append(trade)
    return inputs, risks, trades


def choose(scores, threshold):
    # Scores are monthly risk differences from the fixed action, in budget fractions.
    best = scores.argmin(axis=1)
    return np.where(scores[:, 0] - scores[np.arange(len(scores)), best] > threshold, best, 0)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    _, cycles = load_cycles()
    inputs, risks, trades = zip(*(action_data(c) for c in cycles))
    x, risks = np.array(inputs), np.array(risks)
    splits = np.array([c["row"]["split"] for c in cycles])
    train, val, test = (splits == name for name in ["train", "validation", "test"])
    mean, std = x[train].mean(axis=(0, 1)), x[train].std(axis=(0, 1))
    x = torch.tensor((x-mean)/np.where(std > 0, std, 1.))
    # Fit within-month risk differences, assigning every training month equal weight.
    y = torch.tensor(100*(risks[train]-risks[train, :1]))
    net = nn.Sequential(nn.Linear(x.shape[-1], 16), nn.Tanh(), nn.Linear(16, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=.01)
    for _ in range(600):
        scores = net(x[train]).squeeze(-1)
        loss = (scores - scores[:, :1] - y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scores = net(x).detach().numpy().squeeze(-1)/100
    def validation_risk(threshold):
        selected = choose(scores[val], threshold)
        return risks[val][np.arange(sum(val)), selected].mean()
    threshold = min(reversed(THRESHOLDS), key=validation_risk)
    selections = {"fixed": np.zeros(test.sum(), dtype=int),
                  "network": choose(scores[test], threshold),
                  "direct scenario minimum": risks[test].argmin(axis=1)}
    print("Threshold", threshold, "validation simulated mean CVaR by threshold",
          {k: round(validation_risk(k)*100, 3) for k in THRESHOLDS})
    outcomes = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t"]).set_index("t")
    losses = {}
    for label, selected in selections.items():
        values = []
        for index, action in zip(np.flatnonzero(test), selected):
            cycle = cycles[index]
            outcome = outcomes.loc[cycle["row"]["t"]]
            values.append(compute_real_overrun(cycle, trades[index][action], outcome.out_uso_T, outcome.out_jet_T))
        losses[label] = np.array(values)
    reference = pd.read_csv(PROCESSED / "backtest_monthly.csv")
    dates = pd.DatetimeIndex([cycles[i]["row"]["t"] for i in np.flatnonzero(test)])
    assert dates.equals(pd.DatetimeIndex(pd.to_datetime(reference["t"])))
    np.testing.assert_allclose(losses["fixed"], reference["fixed collar"], atol=5.1e-7)
    rng = np.random.default_rng(SEED)
    indices = np.array([draw_block_indices(len(reference),rng) for _ in range(10000)])
    for label, values in losses.items():
        n_tail = round((1-CVAR_LEVEL)*len(values))
        def bootstrap_cvar(series):
            return np.sort(series[indices], axis=1)[:, -n_tail:].mean(axis=1)
        gap = bootstrap_cvar(values)-bootstrap_cvar(losses["fixed"])
        print(label, "95% CVaR", round(100*compute_tail_mean(values,CVAR_LEVEL),3),
              "paired 90% interval (points)", np.round(100*np.percentile(gap,[5,95]),3),
              "months with different realised loss", int((abs(values-losses["fixed"])>1e-9).sum()))

    tail = pd.DataFrame(losses, index=dates)
    selected = set(tail.nlargest(n_tail, "fixed").index) | set(tail.nlargest(n_tail, "network").index)
    print("Realised losses in the union of fixed and network tail months (%)")
    print((100 * tail.loc[sorted(selected)]).round(3).to_string())


if __name__ == "__main__":
    main()
