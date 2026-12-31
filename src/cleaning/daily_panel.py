# Step 1 of data cleaning: build the daily USO / jet-fuel panel.
# Input:  data/raw/uso_prices.csv, data/raw/jetfuel_fred_response.csv
# Output: data/processed/daily_panel.csv
#
# 1. Adjusts USO for the 2020 reverse split. Prices before 2020-04-29 are multiplied by 8 so the
#    series is continuous. Without this, the NGARCH model would see a fake +745% return on the
#    split day. With it, that day shows +5.5%, a normal move.
# 2. Drops days with no jet-fuel price (holidays). They're not filled in, because inventing prices
#    would distort volatility.
# 3. Keeps only days where both USO and jet fuel have a price, so both returns always cover the
#    same interval.
# 4. Computes daily log returns for USO and jet fuel.
# 5. Checks the result: our USO returns against the returns reported by OptionMetrics, the days
#    around the reverse split, and the largest moves of each series.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROCESSED, USO_REVERSE_SPLIT, load_jet_prices, load_uso_prices  # noqa: E402

N_LARGEST_MOVES = 5      # number of extreme daily returns printed for each series
SPLIT_WINDOW_DAYS = 2    # calendar days printed on each side of the reverse split


def build_panel(uso: pd.DataFrame, jet: pd.DataFrame) -> pd.DataFrame:
    """Merge USO and jet fuel on the days where both have a price and add daily log returns."""
    panel = uso.merge(jet, on="date", how="inner").sort_values("date").reset_index(drop=True)
    panel["r_uso"] = np.log(panel["uso_adj"]).diff()
    panel["r_jet"] = np.log(panel["jet"]).diff()
    return panel


def compute_return_gap(uso: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Absolute difference between our USO simple return and the OptionMetrics return.

    Only days whose previous panel day is also the previous USO trading day are compared, because
    a return over a gap (a dropped day) covers more than one day and cannot match.
    """
    previous_uso_day = dict(zip(uso["date"], uso["date"].shift(1)))
    is_consecutive = panel["date"].map(previous_uso_day) == panel["date"].shift(1)
    consecutive = panel[is_consecutive]
    return (np.exp(consecutive["r_uso"]) - 1 - consecutive["om_return"]).abs()


def main() -> None:
    uso = load_uso_prices()
    jet = load_jet_prices()
    panel = build_panel(uso, jet)

    # Days lost in the merge, on each side
    uso_only = sorted(set(uso["date"]) - set(jet["date"]))
    jet_only = sorted(set(jet["date"]) - set(uso["date"]))
    return_gap = compute_return_gap(uso, panel)

    print(f"USO rows               : {len(uso)}")
    print(f"Jet-fuel rows (non-empty): {len(jet)}")
    print(f"Panel rows             : {len(panel)}  ({panel['date'].min().date()} -> {panel['date'].max().date()})")
    print(f"Days USO only (dropped): {len(uso_only)}")
    print(f"Days jet only (dropped): {len(jet_only)}")
    print(f"Max |our return - OptionMetrics return| on consecutive days: {return_gap.max():.2e}")

    print("\nAround the reverse split:")
    window = pd.Timedelta(days=SPLIT_WINDOW_DAYS)
    around_split = panel[(panel["date"] >= USO_REVERSE_SPLIT - window) & (panel["date"] < USO_REVERSE_SPLIT + window)]
    print(around_split[["date", "uso_close", "cfadj", "uso_adj", "r_uso"]].to_string(index=False))

    print("\nDaily log-return statistics:")
    print(panel[["r_uso", "r_jet"]].describe().round(4).to_string())
    print(f"\nCorrelation r_uso vs r_jet: {panel['r_uso'].corr(panel['r_jet']):.3f}")
    print(f"\n{N_LARGEST_MOVES} largest absolute moves:")
    for column in ["r_uso", "r_jet"]:
        largest = panel.loc[panel[column].abs().nlargest(N_LARGEST_MOVES).index, ["date", column]]
        print(f"  {column}: " + ", ".join(f"{day.date()} {move:+.3f}" for day, move in zip(largest["date"], largest[column])))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    columns = ["date", "uso_close", "cfadj", "uso_adj", "jet", "r_uso", "r_jet"]
    panel[columns].to_csv(PROCESSED / "daily_panel.csv", index=False, float_format="%.6f")
    print(f"\nSaved {PROCESSED / 'daily_panel.csv'}")


if __name__ == "__main__":
    main()
