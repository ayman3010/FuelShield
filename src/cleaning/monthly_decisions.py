# Step 3 of data cleaning: build the monthly decision table, one row per expiry cycle.
# Input:  data/processed/daily_panel.csv, data/processed/options_clean.csv
# Output: data/processed/monthly_decisions.csv
#
# 1. Lists the monthly expiries T. Each cycle runs from the previous expiry t to the next one T,
#    so the collar and the fuel purchase fall on the same day.
# 2. Sets the decision date t to the previous expiry, or the last earlier USO trading day if the
#    market was closed that day (Good Friday) or no options for T were quoted.
# 3. Takes USO prices from the actual trading day (the options settle on USO's close at T). Takes
#    jet fuel as the last price published on or before the date, because FRED has gaps (for example
#    the whole week of 2011-07-11). jet_stale_days records how old that price is.
# 4. Records what the airline knows at t: USO and jet-fuel prices (the budget is fixed from jet_t),
#    the number of call and put strikes available for T, and the days to expiry.
# 5. Computes the at-the-money implied volatility at t: the call and put implied volatilities are
#    interpolated at the current USO price, then averaged.
# 6. Computes the basis log(jet / USO) and its deviation from its 60-day average. The level drifts
#    because USO loses value when it rolls its futures contracts, so the deviation is the input.
# 7. Records the outcomes at T (USO and jet-fuel prices), prefixed out_ so they are never used as
#    inputs.
# 8. Labels each row train (T up to 2016), validation (T in 2017-2018) or test (T from 2019), by
#    expiry date so no cycle straddles two periods.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (BASIS_WINDOW, PROCESSED, SPLITS, assign_split, load_jet_prices,  # noqa: E402
                    load_uso_prices)

MIN_STRIKES_FOR_IV = 2   # strikes needed on one side (calls or puts) to interpolate its implied volatility


def as_of(series: pd.Series, day: pd.Timestamp) -> tuple:
    """Return the last value of the series known on or before the day, and the date of that value."""
    known = series[series.index <= day]
    return known.iloc[-1], known.index[-1]


def compute_atm_iv(chain: pd.DataFrame, spot: float) -> float:
    """At-the-money implied volatility of one option chain (one date, one expiry).

    The implied volatilities of the calls and of the puts are each interpolated linearly in the
    strike at the current USO price, then averaged. A side is skipped when the USO price is outside
    its listed strikes. Returns NaN when neither side can be used.
    """
    side_ivs = []
    for cp in ["C", "P"]:
        side = chain[(chain["cp"] == cp) & chain["iv"].notna()].sort_values("strike")
        if len(side) >= MIN_STRIKES_FOR_IV and side["strike"].min() <= spot <= side["strike"].max():
            side_ivs.append(np.interp(spot, side["strike"], side["iv"]))
    return float(np.mean(side_ivs)) if side_ivs else np.nan


def main() -> None:
    uso = load_uso_prices().set_index("date")["uso_adj"]
    jet = load_jet_prices().set_index("date")["jet"]

    # Basis = log(jet / USO); its deviation from a moving average is one of the network inputs
    panel = pd.read_csv(PROCESSED / "daily_panel.csv", parse_dates=["date"]).set_index("date")
    panel["basis"] = np.log(panel["jet"] / panel["uso_adj"])
    panel["basis_dev"] = panel["basis"] - panel["basis"].rolling(BASIS_WINDOW).mean()

    opt = pd.read_csv(PROCESSED / "options_clean.csv", parse_dates=["date", "exdate"],
                      usecols=["date", "exdate", "cp", "strike", "mid", "iv"])
    quoted = set(opt.groupby(["date", "exdate"]).size().index)

    expiries = [pd.Timestamp(e) for e in sorted(opt["exdate"].unique()) if e <= uso.index.max()]

    # One cycle per pair of consecutive monthly expiries: decision at t (previous expiry), outcome at T
    rows, moved = [], []
    for previous_expiry, expiry in zip(expiries[:-1], expiries[1:]):
        # Decision date: the latest USO trading day up to the previous expiry with quotes for T
        trading_days = uso.index[uso.index <= previous_expiry]
        t = next((day for day in reversed(trading_days) if (day, expiry) in quoted), None)
        if t is None:
            continue
        if t != previous_expiry:
            moved.append((previous_expiry.date(), t.date()))

        chain = opt[(opt["date"] == t) & (opt["exdate"] == expiry)]
        uso_t, _ = as_of(uso, t)
        jet_t, jet_t_day = as_of(jet, t)
        uso_T, uso_T_day = as_of(uso, expiry)
        jet_T, jet_T_day = as_of(jet, expiry)
        basis_dev, _ = as_of(panel["basis_dev"], t)
        rows.append({
            "t": t,
            "T": expiry,
            "days_to_expiry": (expiry - t).days,
            "split": assign_split(expiry),
            "uso_t": uso_t,
            "jet_t": jet_t,
            "jet_t_stale_days": (t - jet_t_day).days,
            "atm_iv": compute_atm_iv(chain, uso_t),
            "basis_dev": basis_dev,
            "n_call_strikes": chain.loc[chain["cp"] == "C", "strike"].nunique(),
            "n_put_strikes": chain.loc[chain["cp"] == "P", "strike"].nunique(),
            "out_uso_date": uso_T_day,
            "out_uso_T": uso_T,
            "out_jet_T": jet_T,
            "out_jet_stale_days": (expiry - jet_T_day).days,
        })

    table = pd.DataFrame(rows)
    table["out_jet_change"] = table["out_jet_T"] / table["jet_t"] - 1

    print(f"Cycles: {len(table)}   first t = {table['t'].min().date()}   last T = {table['T'].max().date()}")
    print(table["split"].value_counts().reindex(SPLITS).to_string())
    print(f"\nDecision dates moved to an earlier day: {len(moved)}")
    for previous_expiry, decision_day in moved:
        print(f"  previous expiry {previous_expiry} -> decision on {decision_day}")
    shifted = table[table["out_uso_date"] != table["T"]]
    print(f"\nExpiries with no USO trading that day (previous close used): {len(shifted)}")
    for _, cycle in shifted.iterrows():
        print(f"  T {cycle['T'].date()} -> USO close of {cycle['out_uso_date'].date()}")
    stale = table[(table["jet_t_stale_days"] > 0) | (table["out_jet_stale_days"] > 0)]
    print(f"\nCycles using a jet-fuel price older than the date: {len(stale)}  "
          f"(max {stale[['jet_t_stale_days', 'out_jet_stale_days']].max().max()} days)")
    print(f"\nDays to expiry: min {table['days_to_expiry'].min()}, median {table['days_to_expiry'].median():.0f}, "
          f"max {table['days_to_expiry'].max()}")
    print(f"Strikes per cycle (calls / puts): min {table['n_call_strikes'].min()} / {table['n_put_strikes'].min()}, "
          f"median {table['n_call_strikes'].median():.0f} / {table['n_put_strikes'].median():.0f}")
    print(f"Missing values: atm_iv {table['atm_iv'].isna().sum()}, basis_dev {table['basis_dev'].isna().sum()}")
    print("\nSummary of inputs and the monthly jet-fuel change:")
    print(table[["atm_iv", "basis_dev", "out_jet_change"]].describe().round(3).to_string())

    table.to_csv(PROCESSED / "monthly_decisions.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    print(f"\nSaved {PROCESSED / 'monthly_decisions.csv'}")


if __name__ == "__main__":
    main()
