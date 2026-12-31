"""Validate saved monthly joint simulations; no model refit or option data needed.

Run: python3 src/evaluation/validate_simulator.py [--student-t]
Dependencies: numpy, pandas, matplotlib. Only numeric NPZ arrays are loaded.

Steps:
1. Loads the saved cycles, network inputs and simulations and checks that they are consistent.
2. Marginal coverage: where each realised price falls in its simulated distribution (quantile
   band, PIT), by sample split, with Wilson intervals for the upper-tail frequency.
3. Figures: predictive intervals and PIT histograms on the test months.
4. Joint diagnostics: the spread between the jet-fuel and USO log returns, and the frequency of
   months where jet fuel rises more than USO (basis risk).
5. Calendar-period coverage and point-forecast scores (RMSE, MAE, CRPS) against a no-change forecast.
6. Writes the tables, the figures and reports/simulator_validation/README.md.
"""

import argparse
from datetime import datetime
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FIGURES, PROCESSED, REPORTS, ROOT, SPLITS  # noqa: E402

ASSETS = [("uso", "USO", "#2772a5"), ("jet", "Jet fuel", "#bd681d")]  # (key, label, colour)
QUANTILES = [0.05, 0.5, 0.95]  # lower bound, median and upper bound of the predictive band
WILSON_Z = 1.959963984540054  # normal quantile of a 95% Wilson interval
MIN_PATHS = 100  # fewest simulated paths per cycle accepted
PRICE_COLUMNS = ["uso_t", "jet_t", "out_uso_T", "out_jet_T"]
N_PIT_BINS = 10  # bars of the PIT histogram
OUTPERFORMANCE_THRESHOLD = 0.10  # stress event: jet-fuel return exceeds USO return by 10 points
N_EXTREME_SPREADS = 5  # largest realised spreads listed in the report
DATE_FORMAT = "%Y-%m-%d"
# Calendar groups are descriptive; they are not inferred crisis regimes.
CALENDAR_GROUPS = [
    ("2019", ["2019"]),
    ("2020", ["2020"]),
    ("2021", ["2021"]),
    ("2022-2023", ["2022", "2023"]),
    ("2024-2025", ["2024", "2025"]),
]


def make_markdown_table(headers, rows):
    """Format a list of rows as a Markdown table."""
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def compute_wilson_interval(n_events, n_trials):
    """Wilson 95% confidence interval for a frequency (n_events out of n_trials independent trials)."""
    rate = n_events / n_trials
    denominator = 1 + WILSON_Z**2 / n_trials
    center = (rate + WILSON_Z**2 / (2 * n_trials)) / denominator
    radius = WILSON_Z * np.sqrt(rate * (1 - rate) / n_trials + WILSON_Z**2 / (4 * n_trials**2)) / denominator
    return center - radius, center + radius


def save_figure(fig, directory, name, note):
    """Add the explanatory note under the figure and save it as PNG and PDF."""
    fig.text(0.075, 0.018, note, fontsize=8, va="bottom", color="#414952")
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    for extension in ["png", "pdf"]:
        fig.savefig(directory / f"{name}.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def load_and_check_inputs(paths):
    """Load the cycles and the simulations and stop if they are inconsistent.

    paths = [monthly_decisions.csv, monthly_inputs.csv, simulations.npz].
    Returns (cycles, sims), sims being {asset key: array of cycles x paths terminal prices}.
    """
    cycles = pd.read_csv(paths[0])
    inputs = pd.read_csv(paths[1])
    if len(cycles) != len(inputs) or not cycles[["t", "T", "split"]].equals(inputs[["t", "T", "split"]]):
        raise ValueError("Decision and simulator-input rows are not aligned")
    if cycles["T"].duplicated().any() or cycles[["t", "T", "split"]].isna().any().any():
        raise ValueError("Duplicate or missing cycle dates/splits")
    for column in ["t", "T"]:
        for value in cycles[column]:
            datetime.strptime(value, DATE_FORMAT)  # raises if a date is malformed
    if not cycles["T"].is_monotonic_increasing or (cycles.t >= cycles["T"]).any():
        raise ValueError("Invalid chronological cycle ordering")
    archive = np.load(paths[2], allow_pickle=False)
    sims = {asset: archive[asset + "_T"].astype(float) for asset, _, _ in ASSETS}
    shape = sims["uso"].shape
    if len(shape) != 2 or shape[0] != len(cycles) or sims["jet"].shape != shape or shape[1] < MIN_PATHS:
        raise ValueError("Invalid simulation dimensions")
    for prices in sims.values():
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Invalid terminal price")
    if not np.isfinite(cycles[PRICE_COLUMNS]).all().all():
        raise ValueError("Non-finite observed prices")
    if (cycles[PRICE_COLUMNS] <= 0).any().any():
        raise ValueError("Non-positive observed prices")
    return cycles, sims


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-t", action="store_true")
    args = parser.parse_args()
    suffix = "_student" if args.student_t else ""
    paths = [
        PROCESSED / "monthly_decisions.csv",
        PROCESSED / f"monthly_inputs{suffix}.csv",
        PROCESSED / f"simulations{suffix}.npz",
    ]
    # Step 1: load and check
    cycles, sims = load_and_check_inputs(paths)
    n_paths = sims["uso"].shape[1]
    is_test = (cycles.split == "test").to_numpy()
    n_test = int(is_test.sum())
    if not n_test:
        raise ValueError("No test cycles")
    dates = mdates.date2num([datetime.strptime(expiry, DATE_FORMAT) for expiry in cycles.loc[is_test, "T"]])
    report_dir = REPORTS / f"simulator_validation{suffix}"
    figure_dir = FIGURES / f"simulator_validation{suffix}"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Step 2: marginal coverage of each asset, by split and by month
    rows = []
    coverage = []
    stats = {}
    ratios = {}
    realised = {}
    for asset, label, color in ASSETS:
        x = sims[asset]
        observed = cycles["out_" + asset + "_T"].to_numpy()
        initial = cycles[asset + "_t"].to_numpy()
        q = np.quantile(x, QUANTILES, axis=1)
        pit = (x < observed[:, None]).mean(axis=1)
        ratios[asset] = x / initial[:, None]
        realised[asset] = observed / initial
        stats[asset] = (q, pit)
        for split in SPLITS:
            in_split = (cycles.split == split).to_numpy()
            n_months = int(in_split.sum())
            if not n_months:
                continue
            covered = (observed >= q[0]) & (observed <= q[2])
            above = observed > q[2]
            below = observed < q[0]
            lo, hi = compute_wilson_interval(int(above[in_split].sum()), n_months)
            coverage.append(
                dict(
                    asset=label,
                    split=split,
                    months=n_months,
                    covered90=int(covered[in_split].sum()),
                    coverage90=covered[in_split].mean(),
                    above95=int(above[in_split].sum()),
                    above95_rate=above[in_split].mean(),
                    below05=int(below[in_split].sum()),
                    below05_rate=below[in_split].mean(),
                    mean_PIT=pit[in_split].mean(),
                    upper_rate_Wilson95_low=lo,
                    upper_rate_Wilson95_high=hi,
                )
            )
        for i in range(len(cycles)):
            rows.append(
                dict(
                    asset=label,
                    t=cycles.loc[i, "t"],
                    T=cycles.loc[i, "T"],
                    split=cycles.loc[i, "split"],
                    initial_price=initial[i],
                    actual_terminal=observed[i],
                    q05=q[0, i],
                    q50=q[1, i],
                    q95=q[2, i],
                    PIT=pit[i],
                    above95=bool(observed[i] > q[2, i]),
                    below05=bool(observed[i] < q[0, i]),
                )
            )
    detail = pd.DataFrame(rows)
    coverage_table_data = pd.DataFrame(coverage)
    detail.to_csv(report_dir / "monthly_diagnostics.csv", index=False, float_format="%.8g")
    coverage_table_data.to_csv(report_dir / "coverage_summary.csv", index=False, float_format="%.8g")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    period = f"{cycles.loc[is_test,'T'].iloc[0][:7]} to {cycles.loc[is_test,'T'].iloc[-1][:7]}"
    note = (
        f"Source: saved simulations.npz, monthly_decisions.csv and monthly_inputs.csv; {n_test} test cycles, {period}.\n"
        f"{n_paths:,} joint terminal draws per cycle. Bands are pointwise predictive intervals, not confidence intervals.\n"
        "USO is in split-adjusted units. These checks assess saved forecasts, not tradability or full path calibration."
    )
    # Step 3: figures of the marginal forecasts on the test months
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    fig.suptitle("Do actual terminal prices fall inside the forecast range?", fontsize=15)
    for ax, (asset, label, color) in zip(axes, ASSETS):
        q, pit = stats[asset]
        y = cycles["out_" + asset + "_T"].to_numpy()
        ax.fill_between(
            dates,
            q[0, is_test],
            q[2, is_test],
            color=color,
            alpha=0.19,
            label="Predicted 5th-95th percentile",
        )
        ax.plot(dates, q[1, is_test], color=color, lw=1.3, label="Predicted median")
        ax.plot(dates, y[is_test], color="#222222", lw=1, marker="o", ms=2.5, label="Actual terminal price")
        bad = (y[is_test] > q[2, is_test]) | (y[is_test] < q[0, is_test])
        ax.scatter(
            dates[bad],
            y[is_test][bad],
            s=36,
            facecolors="none",
            edgecolors="#b32732",
            zorder=5,
            label="Outside 90% range",
        )
        ax.set_ylabel(label + (" (adjusted $/share)" if asset == "uso" else " ($/gallon)"))
        ax.grid(alpha=0.15)
        ax.legend(frameon=False, ncol=2, fontsize=8)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Option expiry date")
    save_figure(fig, figure_dir, "predictive_intervals", note)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle("Forecast percentiles of realised test prices (PIT)", fontsize=15)
    for ax, (asset, label, color) in zip(axes, ASSETS):
        ax.hist(
            stats[asset][1][is_test], bins=np.linspace(0, 1, N_PIT_BINS + 1), color=color, edgecolor="white"
        )
        ax.axhline(n_test / N_PIT_BINS, color="#222222", ls="--", lw=1, label="Uniform reference")
        ax.set_title(label)
        ax.set_xlabel("Fraction of simulated prices below actual price")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Number of months")
    save_figure(
        fig,
        figure_dir,
        "pit_calibration",
        note
        + "\nA roughly flat histogram is desirable; small samples and temporal dependence limit interpretation.",
    )
    # Step 4: joint behaviour of jet fuel and USO (basis risk)
    spread = np.log(ratios["jet"]) - np.log(ratios["uso"])
    actual_spread = np.log(realised["jet"]) - np.log(realised["uso"])
    spread_quantiles = np.quantile(spread, QUANTILES, axis=1)
    joint_events = [
        (
            "Jet rises, USO does not",
            (ratios["jet"] > 1) & (ratios["uso"] <= 1),
            (realised["jet"] > 1) & (realised["uso"] <= 1),
        ),
        (
            "Jet return exceeds USO by >10pp",
            (ratios["jet"] - ratios["uso"]) > OUTPERFORMANCE_THRESHOLD,
            (realised["jet"] - realised["uso"]) > OUTPERFORMANCE_THRESHOLD,
        ),
    ]
    joint = []
    for name, sim_event, actual_event in joint_events:
        probs = sim_event.mean(axis=1)
        joint.append(
            [
                name,
                int(actual_event[is_test].sum()),
                float(probs[is_test].sum()),
                float(probs[is_test].mean()),
            ]
        )
    basis_rows = []
    for i in np.where(is_test)[0]:
        basis_rows.append(
            dict(
                t=cycles.loc[i, "t"],
                T=cycles.loc[i, "T"],
                jet_return=realised["jet"][i] - 1,
                uso_return=realised["uso"][i] - 1,
                actual_log_spread=actual_spread[i],
                log_spread_q05=spread_quantiles[0, i],
                log_spread_q50=spread_quantiles[1, i],
                log_spread_q95=spread_quantiles[2, i],
                log_spread_PIT=(spread[i] < actual_spread[i]).mean(),
                prob_jet_up_uso_nonpositive=joint_events[0][1][i].mean(),
                prob_jet_outperformance_gt10pp=joint_events[1][1][i].mean(),
            )
        )
    basis = pd.DataFrame(basis_rows)
    basis.to_csv(report_dir / "joint_diagnostics.csv", index=False, float_format="%.8g")
    # Step 5: coverage by calendar period, then point-forecast scores
    period_rows = []
    for name, years in CALENDAR_GROUPS:
        group = is_test & cycles["T"].str[:4].isin(years).to_numpy()
        for asset, label, _ in ASSETS:
            q, _ = stats[asset]
            y = cycles["out_" + asset + "_T"].to_numpy()
            if group.sum():
                period_rows.append(
                    [
                        name,
                        label,
                        int(group.sum()),
                        f"{((y>=q[0])&(y<=q[2]))[group].mean():.2%}",
                        f"{(y>q[2])[group].mean():.2%}",
                    ]
                )
    forecast_rows = []
    for asset, label, _ in ASSETS:
        x = ratios[asset][is_test]
        y = realised[asset][is_test]
        mean = x.mean(axis=1)
        median = np.median(x, axis=1)
        # Empirical CRPS = E|X-y| - 0.5 E|X-X'|; all prices scaled by initial price.
        ordered = np.sort(x, axis=1)
        weights = (2 * np.arange(1, n_paths + 1) - n_paths - 1) / (n_paths * n_paths)
        crps = np.abs(x - y[:, None]).mean(axis=1) - ordered @ weights
        forecast_rows.append(
            [
                label,
                f"{np.sqrt(np.mean((mean-y)**2)):.4f}",
                f"{np.sqrt(np.mean((1-y)**2)):.4f}",
                f"{np.abs(median-y).mean():.4f}",
                f"{np.abs(1-y).mean():.4f}",
                f"{crps.mean():.4f}",
            ]
        )
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    fig.suptitle("Joint risk: when jet fuel and USO move differently", fontsize=15)
    axes[0].fill_between(
        dates,
        spread_quantiles[0, is_test],
        spread_quantiles[2, is_test],
        color="#75549b",
        alpha=0.20,
        label="Predicted 5th-95th percentile",
    )
    axes[0].plot(dates, spread_quantiles[1, is_test], color="#75549b", label="Predicted median")
    axes[0].plot(
        dates,
        actual_spread[is_test],
        color="#222222",
        marker="o",
        ms=2.5,
        lw=1,
        label="Actual log-return spread",
    )
    axes[0].set_ylabel("Jet log return minus USO log return")
    axes[0].legend(frameon=False, ncol=2, fontsize=8)
    jet_return = realised["jet"][is_test] - 1
    uso_return = realised["uso"][is_test] - 1
    axes[1].plot(dates, jet_return, color=ASSETS[1][2], label="Jet-fuel simple return")
    axes[1].plot(dates, uso_return, color=ASSETS[0][2], label="USO simple return")
    axes[1].set_ylabel("Realised monthly simple return")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.axhline(0, color="#333333", lw=0.8)
        ax.grid(alpha=0.15)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Option expiry date")
    save_figure(
        fig,
        figure_dir,
        "joint_basis_risk",
        note
        + "\nThe log-return spread is a diagnostic proxy, not the collar payoff or an optimal hedge residual.",
    )
    # Step 6: Markdown tables and report
    link = f"../../figures/simulator_validation{suffix}"
    test_coverage = coverage_table_data[coverage_table_data.split == "test"]
    coverage_table = make_markdown_table(
        ["Asset", "Test months", "Inside 90% band", "Above 95th", "Below 5th", "Mean PIT"],
        [
            [
                r.asset,
                r.months,
                f"{r.covered90}/{r.months} ({r.coverage90:.2%})",
                f"{r.above95}/{r.months} ({r.above95_rate:.2%})",
                f"{r.below05}/{r.months} ({r.below05_rate:.2%})",
                f"{r.mean_PIT:.3f}",
            ]
            for r in test_coverage.itertuples(index=False)
        ],
    )
    joint_table = make_markdown_table(
        [
            "Event",
            "Observed test months",
            "Sum of monthly forecast probabilities",
            "Mean forecast probability",
        ],
        [[name, count, f"{expected:.2f}", f"{rate:.2%}"] for name, count, expected, rate in joint],
    )
    extreme = basis.nlargest(N_EXTREME_SPREADS, "actual_log_spread")
    extreme_table = make_markdown_table(
        ["Decision", "Expiry", "Jet return", "USO return", "Spread percentile"],
        [
            [r.t, r.T, f"{r.jet_return:.2%}", f"{r.uso_return:.2%}", f"{r.log_spread_PIT:.2%}"]
            for r in extreme.itertuples(index=False)
        ],
    )
    periods_table = make_markdown_table(
        ["Expiry years", "Asset", "Months", "Inside 90% band", "Above 95th"], period_rows
    )
    forecasts_table = make_markdown_table(
        [
            "Asset",
            "Mean forecast RMSE",
            "No-change RMSE",
            "Median forecast MAE",
            "No-change MAE",
            "Distribution CRPS",
        ],
        forecast_rows,
    )
    spread_coverage = ((actual_spread >= spread_quantiles[0]) & (actual_spread <= spread_quantiles[2]))[
        is_test
    ].mean()
    # Show every marginal upper-tail miss; not a hand-picked crisis list.
    exceptions = detail[(detail.split == "test") & detail.above95]
    exceptions_table = make_markdown_table(
        ["Asset", "Decision", "Expiry", "Actual", "Forecast 95th", "PIT"],
        [
            [r.asset, r.t, r.T, f"{r.actual_terminal:.3f}", f"{r.q95:.3f}", f"{r.PIT:.4f}"]
            for r in exceptions.itertuples(index=False)
        ],
    )
    hashes = "\n".join(
        f"- `{p.relative_to(ROOT)}`: `{hashlib.sha256(p.read_bytes()).hexdigest()}`" for p in paths
    )
    text = f"""# Simulator validation: saved NIG forecasts

This diagnostic addition checks Ali's saved forecasts. It does not refit NGARCH, retrain the NN,
change the price model or the test split, or verify option execution. This is a snapshot assessment,
not proof that the simulator is correct.

## Reproduce

```bash
python3 src/evaluation/validate_simulator.py{' --student-t' if args.student_t else ''}
```

Dependencies: numpy, pandas, matplotlib. No PyTorch or raw option chain is required.
The optional Student-t mode needs the corresponding saved `_student` simulation and input files.
All three figures have PDF copies for slides. CSV tables retain exact diagnostic values.

## 1. Marginal predictive coverage

{coverage_table}

Ideal references: 90% inside the band; 5% above and 5% below; mean PIT 0.5.
These are diagnostics, not acceptance thresholds. An accurate overall coverage can conceal an
imbalanced upper and lower tail, changing market conditions, or incorrect dependence.

![Predictive intervals]({link}/predictive_intervals.png)

The band describes each month's conditional future-price distribution. It is not a confidence band
for a mean, and should not be interpreted as simultaneous 90% coverage of the entire time series.

![PIT]({link}/pit_calibration.png)

PIT is the fraction of that month's simulated prices below its realised price. A PIT near one
means the actual price was unusually high relative to the forecast; near zero means unusually low.
A roughly uniform histogram is desirable but does not establish independent, calibrated forecasts.
With only {n_test} test months, inferential power is limited. The coverage CSV includes approximate
Wilson 95% intervals for upper-tail frequencies, assuming independent months; dependence is not accounted for.

### Calendar-period checks

{periods_table}

These are calendar groups for inspecting variation, not causal labels or a formal crisis classification.
Small denominators make tail frequencies particularly noisy.

### Point forecasts and a basic benchmark

{forecasts_table}

Prices are divided by each month's initial price before scoring, so all scores are dimensionless
(0.01 is one percent of initial price). Lower scores are better. No-change means predicting the
terminal price equals its initial price. RMSE evaluates the simulated mean; MAE evaluates the median.
CRPS assesses the whole empirical predictive distribution. The no-change degenerate-distribution
CRPS equals its MAE, but this is a weak uncertainty benchmark, not a competing volatility model.
Point-forecast gains are small or absent; reasonable coverage does not imply strong price prediction.
No significance claim is made from these score differences.

### All test upper-tail misses

{exceptions_table}

These months are selected mechanically (actual terminal price exceeds the forecast 95th percentile).
Dates alone do not establish causes. Prices use the respective series' units, not a common dollar scale.

## 2. Joint movements and basis-risk proxy

![Joint diagnostics]({link}/joint_basis_risk.png)

The upper panel examines log(Jet_T/Jet_t) minus log(USO_T/USO_t). Its 90% predictive band covers
{spread_coverage:.2%} of the realised test values. This spread is a simple dependence diagnostic;
it is not the actual option payoff, a delta hedge, or a complete multivariate goodness-of-fit test.

{joint_table}

The 10-percentage-point event is an explicitly chosen descriptive stress threshold, not a fitted
parameter or significance test. Each forecast probability is calculated from paired simulations
within the same month. The expected count is the sum of those probabilities, not a probability
of observing the realised count. Zero simulated events does not establish an impossible event.
These checks cannot prove that all relevant joint tails are captured.

### Five largest realised positive log-return spreads

{extreme_table}

Selection is based on the realised log-return spread, not on whether the model performed well.
The last column is the fraction of paired simulated spreads below the realised spread for that month.
Values above 95% identify upper-tail divergence outside the central 90% band; they do not imply a zero
forecast probability. The April-May 2020 backtest uses the OCC-adjusted option deliverable.

## 3. Review conclusions and limitations

- Assess coverage and tail imbalance for both assets; a plausible jet-fuel marginal does not
  validate the USO hedge or their crisis dependence.
- Inspect the joint-diagnostics CSV for realised fuel/USO divergence and its forecast probability.
- This uses one set of saved simulations. It does not measure parameter uncertainty, training-seed
  sensitivity, or convergence across independently generated scenario sets.
- Only terminal draws are saved. Intramonth path shapes, barrier events, early assignment, and
  any full-path goodness-of-fit claims are outside the available evidence.
- NIG use alone is not a proof of finite multi-step price moments; parameter-domain and numerical
  tail-grid assumptions require separate review.
- FRED release timing and closing quote availability remain assumptions of the hedge evaluation.
- This test period has already informed model discussions. Describe revisions transparently;
  this is not a newly untouched holdout.

## Source integrity

Rows are matched in order to monthly_decisions.csv. The script verifies shape, positivity,
chronology and matching dates/splits in monthly_inputs.csv. It reads only numeric NPZ arrays:
the embedded object-typed NPZ date arrays are not unpickled or independently checked.
Therefore date alignment within the NPZ remains a producer-side assumption.

{hashes}
"""
    (report_dir / "README.md").write_text(text, encoding="utf-8")
    print(coverage_table)
    print(joint_table)
    print("Spread coverage", spread_coverage)
    print("Saved", report_dir.relative_to(ROOT), "and", figure_dir.relative_to(ROOT))


if __name__ == "__main__":
    main()
