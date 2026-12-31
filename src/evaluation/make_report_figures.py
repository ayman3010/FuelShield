# Step 9: figures of the written report and of the slides.
# Input:  data/processed/daily_panel.csv, monthly_decisions.csv, monthly_inputs.csv,
#         ngarch_daily.csv, simulations.npz, policy_decisions.csv, backtest_monthly.csv
# Output: report/figures/*.pdf
#
# The other scripts draw working figures with a title and a source line inside the image. In the
# report the title and the note are written in LaTeX below each figure, so these versions have no
# title, are sized for the text width of the page, and use a font that stays legible in print.
# 1. prices.pdf       USO and jet-fuel prices over the whole sample, validation and test shaded
# 2. volatility.pdf   NGARCH annualised conditional volatilities
# 3. pit.pdf          calibration of the simulator on the test months (PIT histograms)
# 4. decisions.pdf    what the network chooses, against implied volatility and over time
# 5. overruns.pdf     real monthly overrun on the test months: no hedge, fixed collar, network
# 6. stress.pdf       the worst months of each strategy

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROCESSED, ROOT, STRATEGIES, annualise_volatility  # noqa: E402

OUTPUT = ROOT / "report" / "figures"
TEXT_WIDTH = 6.3                     # width of the text block in inches (A4 page, 2.5 cm margins)
FONT_SIZE = 9
N_PIT_BINS = 10
N_WORST_PER_STRATEGY = 3             # same rule as plot_strategy_comparison.py
YEARS_BETWEEN_TICKS = 4              # date ticks of the half-width panels

# One colour and one line style per entity, kept in every figure
ASSET_STYLES = {"uso": ("USO", "#2a78d6"), "jet": ("jet-fuel", "#eb6834")}
STRATEGY_STYLES = {"no hedge": ("No hedge", "#6b7280", "--"), "calls only": ("Calls only", "#6250d6", "-."),
                   "fixed collar": ("Fixed collar", "#12865d", ":"), "network collar": ("Network collar", "#eb6834", "-")}
INK = "#1f2933"                      # reference lines and annotations


def setup_style() -> None:
    """Common appearance of every figure: font size, light grid, no top and right spines."""
    plt.rcParams.update({"font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 1,
                         "xtick.labelsize": FONT_SIZE - 1, "ytick.labelsize": FONT_SIZE - 1,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
                         "legend.frameon": False, "pdf.fonttype": 42})


def save_figure(fig, name: str) -> None:
    """Save a figure as a PDF in report/figures/."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{name}.pdf")
    plt.close(fig)


def shade_samples(ax, cycles: pd.DataFrame, last_day: pd.Timestamp, with_labels: bool) -> None:
    """Shade the validation period (light) and the test period (darker)."""
    train_end = cycles.loc[cycles["split"] == "train", "T"].max()
    validation_end = cycles.loc[cycles["split"] == "validation", "T"].max()
    ax.axvspan(train_end, validation_end, color="grey", alpha=0.12, lw=0, label="Validation" if with_labels else None)
    ax.axvspan(validation_end, last_day, color="grey", alpha=0.25, lw=0, label="Test" if with_labels else None)


def plot_prices(panel: pd.DataFrame, cycles: pd.DataFrame) -> None:
    """Figure 1: the two price series, one panel each because their units differ."""
    fig, axes = plt.subplots(2, 1, figsize=(TEXT_WIDTH, 2.9), sharex=True)
    columns = {"uso": ("uso_adj", "USO (dollars per share)"), "jet": ("jet", "Jet fuel (dollars per gallon)")}
    for ax, (asset, (column, label)) in zip(axes, columns.items()):
        ax.plot(panel["date"], panel[column], color=ASSET_STYLES[asset][1], lw=0.9)
        shade_samples(ax, cycles, panel["date"].max(), with_labels=asset == "uso")
        ax.set_ylabel(label)
        ax.set_ylim(0, None)
    axes[0].legend(loc="upper right", ncol=2)
    save_figure(fig, "prices")


def plot_volatility(daily: pd.DataFrame, cycles: pd.DataFrame) -> None:
    """Figure 2: annualised conditional volatility of both assets."""
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.6))
    for asset, (label, color) in ASSET_STYLES.items():
        ax.plot(daily["date"], annualise_volatility(daily[f"h_{asset}"]), color=color, lw=0.8,
                label="Jet fuel" if asset == "jet" else label)
    shade_samples(ax, cycles, daily["date"].max(), with_labels=True)
    ax.set_ylabel("Annualised volatility")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", ncol=4)
    save_figure(fig, "volatility")


def plot_pit(cycles: pd.DataFrame, simulations) -> None:
    """Figure 3: histogram of the PIT of the realised price on the test months, per asset."""
    is_test = (cycles["split"] == "test").to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2), sharey=True)
    for ax, (asset, (label, color)) in zip(axes, ASSET_STYLES.items()):
        simulated = simulations[f"{asset}_T"][is_test]
        realised = cycles.loc[is_test, f"out_{asset}_T"].to_numpy()
        pit = (simulated < realised[:, None]).mean(axis=1)
        ax.hist(pit, bins=np.linspace(0, 1, N_PIT_BINS + 1), color=color, edgecolor="white", linewidth=1.5)
        ax.axhline(is_test.sum() / N_PIT_BINS, color=INK, ls="--", lw=1, label="Uniform")
        ax.set_xlabel(f"PIT of the realised {label} price")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Number of months")
    axes[0].legend(loc="upper left")
    save_figure(fig, "pit")


def plot_decisions(decisions: pd.DataFrame, inputs: pd.DataFrame) -> None:
    """Figure 4: the network's hedge ratio against implied volatility, and its strikes over time."""
    data = decisions.merge(inputs[["t", "atm_iv"]], on="t")
    fig, (ax_ratio, ax_strikes) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3))
    ax_ratio.scatter(data["atm_iv"], data["h_effective"], s=10, color=STRATEGY_STYLES["network collar"][1],
                     edgecolor="white", linewidth=0.3)
    ax_ratio.set_xlabel("At-the-money implied volatility")
    ax_ratio.set_ylabel("Hedge ratio after the budget")
    ax_ratio.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax_ratio.set_ylim(0, 1.05)
    ax_strikes.plot(data["t"], data["k_c_ratio"], color=INK, lw=0.9, label="Call")
    ax_strikes.plot(data["t"], data["k_p_ratio"], color=INK, lw=0.9, ls="--", label="Put")
    ax_strikes.set_ylabel("Strike / USO price")
    ax_strikes.set_ylim(0.70, 1.25)
    ax_strikes.xaxis.set_major_locator(mdates.YearLocator(YEARS_BETWEEN_TICKS))
    ax_strikes.legend(loc="upper left", ncol=2)
    save_figure(fig, "decisions")


def plot_overruns(monthly: pd.DataFrame) -> None:
    """Figure 5: real monthly overrun of three strategies on identical axes (small multiples)."""
    shown = ["no hedge", "fixed collar", "network collar"]
    fig, axes = plt.subplots(len(shown), 1, figsize=(TEXT_WIDTH, 4.4), sharex=True, sharey=True)
    for ax, name in zip(axes, shown):
        label, color, _ = STRATEGY_STYLES[name]
        ax.bar(monthly["T"], monthly[name], width=20, color=color)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
    save_figure(fig, "overruns")


def plot_stress(monthly: pd.DataFrame) -> None:
    """Figure 6: overrun of each strategy in the union of every strategy's worst months."""
    selected = sorted(set().union(*(set(monthly[name].nlargest(N_WORST_PER_STRATEGY).index) for name in STRATEGIES)))
    # Add the split-crossing case discussed in the text, separately from the tail selection.
    split_case = monthly.index[monthly["t"] == pd.Timestamp("2020-04-17")]
    months = monthly.loc[sorted(set(selected).union(split_case))]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.5))
    positions = np.arange(len(months))
    bar_width = 0.19
    for k, name in enumerate(STRATEGIES):
        label, color, _ = STRATEGY_STYLES[name]
        bars = ax.bar(positions + (k - 1.5) * (bar_width + 0.01), months[name], width=bar_width, color=color, label=label)
        # Vertical labels: four horizontal labels per month would overlap at this figure width
        ax.bar_label(bars, labels=[f"{value:.0%}" for value in months[name]], padding=2, fontsize=FONT_SIZE - 2,
                     rotation=90)
    # Decision date on the first line and expiry date on the second, so neighbouring labels do not touch
    ax.set_xticks(positions, [f"{month.t:%d %b %Y} \u2013\n{month.T:%d %b %Y}" for month in months.itertuples()])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Overrun, % of fuel budget")
    ax.set_ylim(0, months[STRATEGIES].max().max() + 0.20)   # room for the vertical labels and the legend
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center")
    save_figure(fig, "stress")


def main() -> None:
    setup_style()
    panel = pd.read_csv(PROCESSED / "daily_panel.csv", parse_dates=["date"])
    cycles = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["t", "T"])
    inputs = pd.read_csv(PROCESSED / "monthly_inputs.csv", parse_dates=["t", "T"])
    daily = pd.read_csv(PROCESSED / "ngarch_daily.csv", parse_dates=["date"])
    decisions = pd.read_csv(PROCESSED / "policy_decisions.csv", parse_dates=["t", "T"])
    monthly = pd.read_csv(PROCESSED / "backtest_monthly.csv", parse_dates=["t", "T"])
    simulations = np.load(PROCESSED / "simulations.npz", allow_pickle=False)

    plot_prices(panel, cycles)
    plot_volatility(daily, cycles)
    plot_pit(cycles, simulations)
    plot_decisions(decisions, inputs)
    plot_overruns(monthly)
    plot_stress(monthly)
    print(f"Saved 6 figures in {OUTPUT}")


if __name__ == "__main__":
    main()
