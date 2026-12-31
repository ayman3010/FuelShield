"""Compare saved realised strategies without loading options or retraining.

Run from the repository root:
    python3 src/evaluation/plot_strategy_comparison.py
    python3 src/evaluation/plot_strategy_comparison.py --student-t

Requires numpy, pandas and matplotlib. Existing inputs are read only.

Steps:
1. Loads the saved monthly backtest and checks its columns, dates and values.
2. Figure 1: monthly overrun of the four strategies on identical axes.
3. Figure 2: network collar against fixed collar, month by month.
4. Figure 3: stress months, the union of each strategy's three worst months.
5. Recomputes the summary metrics and checks them against backtest_summary.csv.
6. Writes reports/strategy_comparison/README.md.
"""

import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (CVAR_LEVEL, FIGURES, PROCESSED, REPORTS, ROOT, STRATEGIES,  # noqa: E402
                    compute_tail_mean)

# Display label, colour and line style of each strategy, in the order of STRATEGIES
LABELS = ["No hedge", "ATM calls only", "Fixed collar", "NN collar"]
COLORS = ["#626b73", "#7851a9", "#168274", "#ce6600"]
STYLES = ["--", "-.", ":", "-"]
SECOND_CVAR_LEVEL = 0.90             # second tail level reported next to CVAR_LEVEL
N_WORST_PER_STRATEGY = 3             # worst months of each strategy shown as stress months
SUMMARY_TOLERANCE = 2e-6             # largest accepted gap with backtest_summary.csv (6 decimals saved)
DATE_FORMAT = "%Y-%m-%d"


def load_monthly(path):
    """Load the saved monthly backtest and stop if a column, a date or a value is invalid."""
    df = pd.read_csv(path)
    required = ["t", "T"] + STRATEGIES
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    for col in ["t", "T"]:
        for value in df[col]:
            datetime.strptime(str(value), DATE_FORMAT)
    if df["T"].duplicated().any() or df[required].isna().any().any():
        raise ValueError("Duplicate expiry dates or missing required values")
    if not np.isfinite(df[STRATEGIES].to_numpy(dtype=float)).all():
        raise ValueError("Strategy outcomes must be finite")
    if (df["t"] >= df["T"]).any():
        raise ValueError("Decision dates must precede expiry dates")
    return df.sort_values("T").reset_index(drop=True)


def save_figure(fig, directory, name, note):
    """Add the explanatory note under the figure and save it as PNG and PDF."""
    fig.text(0.07, 0.018, note, fontsize=8, color="#414952", va="bottom")
    fig.tight_layout(rect=(0, 0.085, 1, 0.94))
    for ext in ["png", "pdf"]:
        fig.savefig(directory / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def make_markdown_table(headers, rows):
    """Format a list of rows as a Markdown table."""
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-t", action="store_true")
    args = parser.parse_args()
    suffix = "_student" if args.student_t else ""
    source = PROCESSED / f"backtest_monthly{suffix}.csv"
    df = load_monthly(source)
    figure_dir = FIGURES / f"strategy_comparison{suffix}"
    report_dir = REPORTS / f"strategy_comparison{suffix}"
    figure_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)                                      # number of test months
    k = max(1, int(round((1 - CVAR_LEVEL) * n)))     # months in the CVaR tail
    period = f"{df['T'].min()[:7]} to {df['T'].max()[:7]}"
    dates = mdates.date2num([datetime.strptime(expiry, DATE_FORMAT) for expiry in df["T"]])
    common_note = (
        f"Source: data/processed/{source.name}; {n} monthly expiry cycles, {period}.\n"
        "Overrun = net fuel cost above the decision-date fuel budget / that budget; negative = under budget.\n"
        "Long calls at ask, short puts at bid; whole lots. Net premiums included."
    )
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Common scales make all four strategies directly comparable.
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    fig.suptitle("Monthly fuel-budget overruns: all four strategies", fontsize=16)
    for ax, strategy, label, color, style in zip(axes.flat, STRATEGIES, LABELS, COLORS, STYLES):
        ax.plot(dates, df[strategy], color=color, ls=style, lw=1.6, marker="o", ms=2.4)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_title(label)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(axis="y", alpha=0.18)
    for ax in axes[:, 0]:
        ax.set_ylabel("Net overrun / monthly fuel budget")
    for ax in axes[-1]:
        ax.set_xlabel("Option expiry date")
    save_figure(fig, figure_dir, "monthly_all_strategies", common_note)

    # Network collar against fixed collar: both series, then their monthly difference
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle("Does the NN improve on the fixed collar?", fontsize=16)
    for strategy, label, color in zip(STRATEGIES[-2:], LABELS[-2:], COLORS[-2:]):
        axes[0].plot(dates, df[strategy], color=color, lw=1.5, label=label)
    axes[0].legend(frameon=False)
    axes[0].set_ylabel("Net overrun / fuel budget")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    delta = 100 * (df["network collar"] - df["fixed collar"])
    axes[1].bar(dates, delta, width=18, color=np.where(delta < 0, COLORS[2], COLORS[3]))
    axes[1].set_ylabel("NN minus fixed\n(percentage points)")
    axes[1].set_xlabel("Option expiry date; negative difference = NN has lower overrun")
    for ax in axes:
        ax.axhline(0, color="#333333", lw=0.8)
        ax.grid(axis="y", alpha=0.18)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save_figure(fig, figure_dir, "nn_vs_fixed", common_note)

    # Apply the same outcome-based selection to every strategy; do not cherry-pick NN wins.
    selected = sorted(set().union(*(set(df[s].nlargest(N_WORST_PER_STRATEGY).index) for s in STRATEGIES)))
    key = df.loc[selected]
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.suptitle("Stress months: union of each strategy's three worst months", fontsize=14)
    positions = np.arange(len(key))
    for i, (strategy, label, color) in enumerate(zip(STRATEGIES, LABELS, COLORS)):
        bars = ax.bar(positions + (i - 1.5) * 0.19, key[strategy], width=0.18, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in key[strategy]], padding=3, fontsize=8)
    ax.set_xticks(positions, [f"{r.t}\nto {r.T}" for r in key.itertuples(index=False)])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("Net overrun / monthly fuel budget")
    ax.set_ylim(min(0, key[STRATEGIES].min().min()) - 0.02, key[STRATEGIES].max().max() + 0.12)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.legend(frameon=False, ncol=4, loc="upper left")
    ax.grid(axis="y", alpha=0.18)
    save_figure(fig, figure_dir, "stress_months", common_note + "\nSelection is descriptive, not a separate out-of-sample test. The April-May 2020 cycle crosses the USO reverse split.")

    # Summary metrics, recomputed from the monthly outcomes
    metrics = []
    for s, label in zip(STRATEGIES, LABELS):
        x = df[s].to_numpy()
        metrics.append([label, f"{compute_tail_mean(x, CVAR_LEVEL):.2%}", f"{compute_tail_mean(x, SECOND_CVAR_LEVEL):.2%}",
                        f"{x.mean():.2%}", f"{x.std():.2%}", f"{x.max():.2%}", f"{(x > 0).mean():.2%}"])
    # Cross-check against the summary saved by backtest.py
    summary = PROCESSED / f"backtest_summary{suffix}.csv"
    if summary.exists():
        reference = pd.read_csv(summary).set_index("strategy")
        for s in STRATEGIES:
            x = df[s].to_numpy()
            for col, value in [("CVaR 95%", compute_tail_mean(x, CVAR_LEVEL)), ("CVaR 90%", compute_tail_mean(x, SECOND_CVAR_LEVEL)),
                               ("mean overrun", x.mean()), ("std", x.std()), ("worst month", x.max())]:
                if not np.isclose(value, reference.loc[s, col], atol=SUMMARY_TOLERANCE, rtol=0):
                    raise ValueError(f"Saved summary mismatch for {s}: {col}")

    key_rows = [[f"{r['t']} to {r['T']}"] + [f"{r[s]:.2%}" for s in STRATEGIES]
                for _, r in key.iterrows()]
    wins = int((delta < 0).sum())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    figure_link = f"../../figures/strategy_comparison{suffix}"
    report = f"""# Four-strategy monthly comparison

This is a presentation and diagnostic addition to Ali's saved backtest. It does not retrain the NN,
change decisions, rerun option pricing, or alter the underlying backtest inputs.

## Reproduce

From the repository root:

```bash
python3 src/evaluation/plot_strategy_comparison.py{' --student-t' if args.student_t else ''}
```

Dependencies: numpy, pandas, matplotlib. PyTorch and the raw option chain are not needed.
The optional `--student-t` flag requires the corresponding saved `_student` backtest CSV.
PNG files are for quick review; matching PDF files are for slides. All original figures are preserved.

## Source and calculation checks

- Source: `data/processed/{source.name}`; {n} monthly expiry cycles, {period}.
- SHA-256 of input: `{digest}`.
- Outcomes are fractions of each month's decision-date fuel budget, not investment returns.
- Positive means over budget; negative means under budget. Equal weights are used across months.
- 95% CVaR follows the existing backtest: the mean of each strategy's worst {k} months.
- Standard deviation uses the population convention (`ddof=0`), matching `backtest.py`.
- If the saved summary exists, the script checks reconstructed metrics against it (tolerance 0.000002).

## All strategies, with identical axes

![Monthly outcomes]({figure_link}/monthly_all_strategies.png)

{make_markdown_table(['Strategy', '95% CVaR', '90% CVaR', 'Mean', 'Std. dev.', 'Worst month', 'Months over budget'], metrics)}

## NN versus fixed collar

![NN versus fixed collar]({figure_link}/nn_vs_fixed.png)

The NN has a lower overrun in {wins} of {n} months. This is a descriptive count, not a test of
tail-risk superiority. Negative bars mean NN overrun is lower than fixed-collar overrun in that month.
Budget savings and tail protection are different objectives: a higher negative-month outcome can
represent forgone savings even if extreme positive overruns are reduced.

## Stress months

Selection rule: take the three highest overruns for **each** strategy, combine those months, and
display the unique months chronologically. All selected months are retained, including NN failures.
These are outcome-selected examples, not a new test set or a causal analysis.

![Stress months]({figure_link}/stress_months.png)

{make_markdown_table(['Decision to expiry', *LABELS], key_rows)}

## Interpretation and limits

- Compare all four strategies in the same month before attributing protection to the NN.
- April-May 2020 illustrates that a cross-hedge can worsen a fuel-budget outcome. The backtest applies the OCC split deliverable.
- A lower pooled CVaR does not mean a strategy wins in every crisis month. Inspect both successful
  protection and additional losses from the sold-put side.
- Listed strikes and quoted spreads enter every option trade. Margin, early assignment, commissions and depth remain assumptions.
- With {n} months, the 95% tail contains only {k} observations per strategy. Small ranking differences
  are not evidence of statistically reliable superiority.
- Dates identify holding periods, not verified causes. Do not infer a war or policy effect from timing alone.
"""
    (report_dir / "README.md").write_text(report, encoding="utf-8")
    print(f"Checked {n} saved months; generated three PNG/PDF pairs and {report_dir.relative_to(ROOT)}/README.md")


if __name__ == "__main__":
    main()
