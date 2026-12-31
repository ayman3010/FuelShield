"""Reprice the two frozen collar policies under alternative strike rules on all test months."""
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
for folder in (SRC, SRC / "models", SRC / "evaluation"):
    sys.path.insert(0, str(folder))
from backtest import compute_real_overrun, execute_position
from common import CVAR_LEVEL, FIXED_COLLAR_CALL, FIXED_COLLAR_PUT, GALLONS, PROCESSED, compute_tail_mean
from policy import CALL_RANGE, PUT_RANGE, load_cycles

RULES = {
    "strict": (CALL_RANGE, PUT_RANGE),
    "put cap +0.005": (CALL_RANGE, (PUT_RANGE[0], PUT_RANGE[1] + .005)),
    "all bounds +/-0.005": ((CALL_RANGE[0]-.005, CALL_RANGE[1]+.005), (PUT_RANGE[0]-.005, PUT_RANGE[1]+.005)),
    "nearest put only": (CALL_RANGE, None),
    "nearest both legs": (None, None),
}


def main():
    _, cycles = load_cycles()
    decisions = pd.read_csv(PROCESSED / "policy_decisions.csv", parse_dates=["t"]).set_index("t")
    outcomes = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t"]).set_index("t")
    baseline = pd.read_csv(PROCESSED / "backtest_monthly.csv", parse_dates=["t"]).set_index("t")
    rows = []
    for cycle in cycles:
        row = cycle["row"]
        if row["split"] != "test":
            continue
        t, spot, budget = row["t"], row["uso_t"], GALLONS * row["jet_t"]
        policy, outcome = decisions.loc[t], outcomes.loc[t]
        for name, ratio, call, put in [
            ("fixed collar", 1., FIXED_COLLAR_CALL*spot, FIXED_COLLAR_PUT*spot),
            ("network collar", policy.h_raw, policy.k_c, policy.k_p),
        ]:
            for rule, (calls, puts) in RULES.items():
                target = {"requested_ratio": ratio, "k_c": call, "k_p": put}
                trade = execute_position(cycle, target, call_range=calls, put_range=puts)
                kc, kp = float(trade["k_c"]), float(trade["k_p"])
                loss = compute_real_overrun(cycle, trade, outcome.out_uso_T, outcome.out_jet_T)
                if rule == "strict":
                    assert abs(loss - baseline.loc[t,name]) < 1e-6
                rows.append(dict(t=t, strategy=name, rule=rule, put=kp, call=kc, loss=loss,
                                 coverage=float(trade["shares"])*spot/budget,
                                 binds=trade.get("budget_binds", False)))
    trades = pd.DataFrame(rows)
    trades.to_csv(PROCESSED / "strike_sensitivity.csv", index=False)
    # Report the put-only sensitivity, keeping the call bounds identical in all three rows.
    labels = {"strict": "Hard 95\\% cap", "put cap +0.005": "95.5\\% cap",
              "nearest put only": "Nearest listed put"}
    lines = []
    unhedged = compute_tail_mean(baseline["no hedge"].to_numpy(), CVAR_LEVEL)
    for rule, label in labels.items():
        subset = trades[trades.rule == rule]
        fixed, network = (compute_tail_mean(subset.loc[subset.strategy == name, "loss"].to_numpy(), CVAR_LEVEL)
                          for name in ("fixed collar", "network collar"))
        lines.append(f"{label} & {100*fixed:.2f} & {100*network:.2f} & {100*(unhedged-fixed):.2f}" + r" \\")
    output = SRC.parent / "report/generated/strike_rules.tex"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    for (rule, name), group in trades.groupby(["rule","strategy"], sort=False):
        april = group.loc[group.t == "2020-04-17"].iloc[0]
        print(rule, name, "CVaR/April loss/April coverage/mean coverage/binding months/April call/put",
              [round(100*x,3) for x in (compute_tail_mean(group.loss.to_numpy(),CVAR_LEVEL),
               april.loss, april.coverage, group.coverage.mean())], group.binds.sum(), april.call, april.put)
        only_april = baseline[name].copy()
        only_april.loc[april.t] = april.loss
        print("CVaR if only April changes", round(100*compute_tail_mean(only_april.to_numpy(),CVAR_LEVEL),3))


if __name__ == "__main__":
    main()
