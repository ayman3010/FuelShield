# Step 2 of data cleaning: clean the USO option chain.
# Input:  data/raw/uso_options_2007-05-09_2025-08-29.csv, data/raw/uso_prices.csv
# Output: data/processed/options_clean.csv
#
# 1. Drops the adjusted contracts (ss_flag = 1, contract size 12). These were created by the 2020
#    reverse split and deliver 12 shares plus cash, so their prices are not comparable.
# 2. Converts strikes to dollars (OptionMetrics stores strike x 1000).
# 3. Moves Saturday expiries (before 2015) back to the Friday, the last day the options traded.
# 4. Keeps only standard monthly expiries: no weekly flag, and expiring on the third Friday of the
#    month (or the Thursday before it when that Friday is a market holiday).
# 5. Drops unusable quotes: missing bid or ask, zero bid (nobody would pay for the option), or ask
#    below bid.
# 6. Computes the mid price (bid + ask) / 2, which is the premium we use.
# 7. Puts strikes and prices in post-split units (multiplied by 8 before 2020-04-29), so they can
#    be compared with the split-adjusted USO price uso_adj.
# 8. Keeps only the columns we need and saves the table.

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROCESSED, RAW, USO_REVERSE_SPLIT, load_uso_prices  # noqa: E402

OPTIONS_FILE = RAW / "uso_options_2007-05-09_2025-08-29.csv"
COLUMNS = ["date", "exdate", "cp_flag", "strike_price", "best_bid", "best_offer", "volume",
           "open_interest", "impl_volatility", "delta", "optionid", "ss_flag", "expiry_indicator"]

STRIKE_SCALE = 1000                  # OptionMetrics stores the strike multiplied by 1000
FRIDAY, SATURDAY = 4, 5              # pandas weekday numbers (Monday = 0)
DAYS_TO_THIRD_FRIDAY = 14            # the third Friday is 14 days after the first Friday
MONTHLY_EXPIRY_LAGS = [0, 1]         # expiry on the third Friday, or the Thursday before (holiday)
ONE_MONTH_DTE = (21, 35)             # calendar days to expiry counted as "one month" in the summary


def find_third_friday(dates: pd.Series) -> pd.Series:
    """Return the third Friday of the month of each date."""
    first_day = dates.dt.to_period("M").dt.to_timestamp()
    days_to_first_friday = (FRIDAY - first_day.dt.weekday) % 7
    return first_day + pd.to_timedelta(days_to_first_friday + DAYS_TO_THIRD_FRIDAY, unit="D")


def main() -> None:
    opt = pd.read_csv(OPTIONS_FILE, usecols=COLUMNS, parse_dates=["date", "exdate"],
                      dtype={"cp_flag": "category", "expiry_indicator": "string"})
    log = [("raw rows", len(opt))]   # number of rows left after each cleaning step

    # 1. Adjusted contracts
    opt = opt[opt["ss_flag"] == 0]
    log.append(("1. after dropping adjusted contracts (ss_flag = 1)", len(opt)))

    # 2. Strikes in dollars
    opt["strike"] = opt["strike_price"] / STRIKE_SCALE

    # 3. Saturday expiries
    saturday = opt["exdate"].dt.weekday == SATURDAY
    opt.loc[saturday, "exdate"] = opt.loc[saturday, "exdate"] - pd.Timedelta(days=1)
    log.append((f"3. Saturday expiries moved to Friday: {int(saturday.sum())} rows", len(opt)))

    # 4. Standard monthly expiries
    opt = opt[opt["expiry_indicator"].isna()]
    days_before_third_friday = (find_third_friday(opt["exdate"]) - opt["exdate"]).dt.days
    opt = opt[days_before_third_friday.isin(MONTHLY_EXPIRY_LAGS)]
    log.append(("4. after keeping standard monthly expiries", len(opt)))

    # 5. Unusable quotes
    unusable = (opt["best_bid"].isna() | opt["best_offer"].isna() | (opt["best_bid"] <= 0)
                | (opt["best_offer"] < opt["best_bid"]))
    opt = opt[~unusable]
    log.append(("5. after dropping unusable quotes", len(opt)))

    # 6. Mid price
    opt["mid"] = (opt["best_bid"] + opt["best_offer"]) / 2

    # 7. Post-split units
    prices = load_uso_prices()
    opt = opt.merge(prices[["date", "split_factor"]], on="date", how="inner")
    log.append(("7. after matching each quote to a USO trading day", len(opt)))
    opt["strike"] = opt["strike"] * opt["split_factor"]
    for col in ["best_bid", "best_offer", "mid"]:
        opt[col] = opt[col] * opt["split_factor"]

    # 8. Final columns
    opt["dte"] = (opt["exdate"] - opt["date"]).dt.days
    opt = opt.rename(columns={"cp_flag": "cp", "best_bid": "bid", "best_offer": "ask", "impl_volatility": "iv"})
    columns = ["date", "exdate", "dte", "cp", "strike", "bid", "ask", "mid", "iv", "delta",
               "volume", "open_interest", "split_factor", "optionid"]
    opt = opt[columns].sort_values(["date", "exdate", "cp", "strike"]).reset_index(drop=True)

    print("Rows after each step:")
    for label, n_rows in log:
        print(f"  {n_rows:>9,}  {label}")
    print(f"\nFinal rows: {len(opt):,}   calls: {(opt['cp'] == 'C').sum():,}   puts: {(opt['cp'] == 'P').sum():,}")
    print(f"Dates: {opt['date'].min().date()} -> {opt['date'].max().date()}   "
          f"monthly expiries: {opt['exdate'].nunique()}")
    print(f"Missing implied volatility: {opt['iv'].isna().sum():,} rows ({opt['iv'].isna().mean():.1%})")

    print("\nExpiry weekdays kept:", opt["exdate"].dt.day_name().value_counts().to_dict())

    one_month = opt[(opt["dte"] >= ONE_MONTH_DTE[0]) & (opt["dte"] <= ONE_MONTH_DTE[1])]
    per_day = one_month.groupby(["date", "exdate", "cp"], observed=True)["strike"].nunique().unstack("cp")
    per_year = per_day.groupby(per_day.index.get_level_values("date").year).median()
    print(f"\nMedian number of strikes per day, for the expiry {ONE_MONTH_DTE[0]}-{ONE_MONTH_DTE[1]} days away:")
    print(per_year.astype(int).to_string())

    print("\nCheck across the split: the at-the-money call strike should sit next to uso_adj on both days")
    before_split = prices.loc[prices["date"] < USO_REVERSE_SPLIT, "date"].max()
    after_split = opt.loc[(opt["date"] >= USO_REVERSE_SPLIT) & (opt["cp"] == "C"), "date"].min()
    for day in [before_split, after_split]:
        spot = prices.loc[prices["date"] == day, "uso_adj"].iloc[0]
        calls = opt[(opt["date"] == day) & (opt["cp"] == "C")]
        expiry = calls["exdate"].min()
        calls = calls[calls["exdate"] == expiry]
        atm = calls.iloc[(calls["strike"] - spot).abs().argsort()[:1]].iloc[0]
        print(f"  {day.date()}: uso_adj = {spot:6.2f}   expiry {expiry.date()}   ATM strike = {atm['strike']:6.2f}   "
              f"mid = {atm['mid']:.3f}   iv = {atm['iv']:.2f}")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    opt.to_csv(PROCESSED / "options_clean.csv", index=False, float_format="%.6g")
    megabytes = (PROCESSED / "options_clean.csv").stat().st_size / 1e6
    print(f"\nSaved {PROCESSED / 'options_clean.csv'} ({megabytes:.0f} MB)")


if __name__ == "__main__":
    main()
