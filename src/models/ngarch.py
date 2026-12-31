# Step 4: estimate the bivariate NGARCH model on the training period.
# Input:  data/processed/daily_panel.csv, data/processed/monthly_decisions.csv
# Output: data/processed/ngarch_params.json, data/processed/ngarch_daily.csv,
#         figures/ngarch_volatility.png
#
# Model, for each asset i in {uso, jet}, on daily log returns:
#     r(t+1) = mu + sqrt(h(t+1)) * z(t+1)
#     h(t+1) = omega + alpha * h(t) * (z(t) - theta)^2 + beta * h(t)
#     z follows a Normal Inverse Gaussian (NIG) distribution with shape parameters a (tails) and
#     b (skewness), standardised to mean 0 and variance 1
#     the dependence between z_uso and z_jet is a Gaussian copula with correlation rho
#
# 1. Keeps only the training returns: every day up to the last training expiry (end of 2016), so
#    nothing from the validation or test periods is used.
# 2. Estimates mu, omega, alpha, beta, theta, a, b for USO and for jet fuel separately by maximum
#    likelihood. Fat-tailed shocks are needed because daily jet-fuel returns have extreme jumps
#    (kurtosis 25, Hurricane Ike +33% in one day); with normal shocks the fit breaks down. The NIG
#    distribution allows asymmetric, semi-heavy tails.
#    Returns are scaled to percent during the optimisation for numerical stability.
# 3. Runs the optimiser from many starting points, then polishes the best one, because the
#    likelihood has several local optima.
# 4. Enforces omega > 0, alpha >= 0, beta >= 0, |b| < a and persistence alpha * (1 + theta^2) + beta
#    < 1, so volatility always returns to a long-run level.
# 5. Computes standard errors from the numerical Hessian of the log-likelihood.
# 6. Estimates rho: each standardised residual is turned into a normal score (its quantile under
#    the fitted NIG, mapped to the normal), and rho is the correlation of the two scores.
#    rho is how basis risk enters the simulator.
# 7. Runs the variance recursion over the whole sample with the parameters frozen, so validation
#    and test dates get a volatility estimate without refitting.
# 8. Checks the fit: the standardised residuals should have mean 0, variance 1 and no remaining
#    volatility clustering (Ljung-Box test on z^2), in and out of sample.
# 9. Saves the parameters, the daily conditional volatilities, and a figure of both volatilities.
#
# Run with --student-t to use Student-t shocks (one shape parameter nu) instead, for comparison.
# All outputs then get the suffix _student and the NIG files are left untouched.

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import kurtosis, norm, norminvgauss, skew, t as student_t
from statsmodels.stats.diagnostic import acorr_ljungbox

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (FIGURES, PROCESSED, SHOCKS, SUFFIX, TRADING_DAYS_PER_YEAR,  # noqa: E402
                    annualise_volatility, update_variance)

ASSETS = ["uso", "jet"]
PERCENT = 100                        # returns are in percent during the optimisation (numerical stability)

# Parameter vector of one asset: mu, omega, alpha, beta, theta, then the shape of the shocks
SHAPE_NAMES = ["a", "b"] if SHOCKS == "nig" else ["nu"]
PARAM_NAMES = ["mu", "omega", "alpha", "beta", "theta"] + SHAPE_NAMES
N_GARCH_PARAMS = 5                   # mu, omega, alpha, beta, theta; the shape parameters come after
SHAPE_BOUNDS = [(0.05, 50.0), (-20.0, 20.0)] if SHOCKS == "nig" else [(2.1, 50.0)]
BOUNDS = [(-1.0, 1.0), (1e-6, 5.0), (0.0, 0.5), (0.0, 0.999), (-3.0, 3.0)] + SHAPE_BOUNDS
MAX_PERSISTENCE = 0.9995             # alpha * (1 + theta^2) + beta must stay below this
MAX_NIG_SKEW_RATIO = 0.98            # the NIG needs |b| < a; we require |b| < 0.98 * a
PENALTY = 1e10                       # value of the objective when a constraint is violated

# Starting points of the optimiser (every combination is tried)
START_OMEGA_SHARES = [0.01, 0.05]    # omega as a share of the sample variance
START_ALPHA_BETA = [(0.05, 0.90), (0.08, 0.85), (0.03, 0.94)]
START_THETAS = [0.0, 0.5, 1.0]
START_SHAPES = [[1.0, 0.1], [3.0, 0.3]] if SHOCKS == "nig" else [[5.0], [10.0]]

# Table of the NIG distribution function, used to map shocks to and from uniforms
NIG_GRID_LIMIT = 60.0                # the table covers shocks in [-60, 60] standard deviations
NIG_GRID_POINTS = 240_001
UNIFORM_CLIP = 1e-10                 # keeps normal scores finite at the ends of the table

HESSIAN_STEP = 1e-4                  # relative step of the finite-difference Hessian
LJUNG_BOX_LAGS = 10                  # lags of the Ljung-Box test on squared residuals


def standardise_nig(a: float, b: float) -> tuple:
    """Location and scale that give a NIG(a, b) distribution mean 0 and variance 1."""
    gamma = np.sqrt(a ** 2 - b ** 2)
    scale = gamma ** 1.5 / a
    return -scale * b / gamma, scale


def build_nig_table(a: float, b: float) -> tuple:
    """Tabulate the distribution function of the standardised NIG(a, b) on a fine grid.

    Returns (grid, cdf). The density is integrated with the trapezoid rule and the result is
    rescaled to end at exactly 1. Interpolating in this table is much faster than calling the
    SciPy distribution function for every shock.
    """
    loc, scale = standardise_nig(a, b)
    grid = np.linspace(-NIG_GRID_LIMIT, NIG_GRID_LIMIT, NIG_GRID_POINTS)
    pdf = norminvgauss.pdf(grid, a, b, loc=loc, scale=scale)
    cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(grid))])
    return grid, cdf / cdf[-1]


def is_valid_shape(shape) -> bool:
    """Check the constraints on the shape parameters of the shocks."""
    if SHOCKS == "nig":
        return shape[0] > 0 and abs(shape[1]) < MAX_NIG_SKEW_RATIO * shape[0]
    return shape[0] > 2


def compute_shock_logpdf(z: np.ndarray, shape) -> np.ndarray:
    """Log-density of the standardised shocks z (mean 0, variance 1), NIG or Student-t."""
    if SHOCKS == "nig":
        loc, scale = standardise_nig(*shape)
        return norminvgauss.logpdf(z, shape[0], shape[1], loc=loc, scale=scale)
    nu = shape[0]
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - (nu + 1) / 2 * np.log1p(z ** 2 / (nu - 2)))


def compute_persistence(alpha: float, beta: float, theta: float) -> float:
    """Persistence of the NGARCH variance: E[h(t+1)] = omega + persistence * h(t)."""
    return alpha * (1 + theta ** 2) + beta


def filter_variance(params: np.ndarray, returns: np.ndarray, initial_variance: float) -> tuple:
    """Run the NGARCH recursion over observed returns.

    Returns (h, z): the conditional variance of every day and its standardised shock,
    z(t) = (r(t) - mu) / sqrt(h(t)). The recursion is sequential, so the loop cannot be vectorised.
    """
    mu, omega, alpha, beta, theta = params[:N_GARCH_PARAMS]
    n_days = len(returns)
    h = np.empty(n_days)
    z = np.empty(n_days)
    h[0] = initial_variance
    for day in range(n_days):
        z[day] = (returns[day] - mu) / np.sqrt(h[day])
        if day + 1 < n_days:
            h[day + 1] = update_variance(omega, alpha, beta, theta, h[day], z[day])
    return h, z


def compute_neg_loglik(params: np.ndarray, returns: np.ndarray, initial_variance: float) -> float:
    """Minus the log-likelihood of the returns; PENALTY when a constraint is violated."""
    alpha, beta, theta = params[2], params[3], params[4]
    shape = params[N_GARCH_PARAMS:]
    if compute_persistence(alpha, beta, theta) >= MAX_PERSISTENCE or not is_valid_shape(shape):
        return PENALTY
    h, z = filter_variance(params, returns, initial_variance)
    if not np.all(np.isfinite(h)) or np.any(h <= 0):
        return PENALTY
    # Density of r = mu + sqrt(h) * z: density of z divided by sqrt(h)
    loglik = compute_shock_logpdf(z, shape) - 0.5 * np.log(h)
    if not np.all(np.isfinite(loglik)):
        return PENALTY
    return -np.sum(loglik)


def compute_hessian(objective, x: np.ndarray) -> np.ndarray:
    """Hessian of the objective at x by central finite differences."""
    n_params = len(x)
    steps = HESSIAN_STEP * np.maximum(1.0, np.abs(x))
    hessian = np.empty((n_params, n_params))
    for i in range(n_params):
        step_i = np.zeros(n_params)
        step_i[i] = steps[i]
        for j in range(n_params):
            step_j = np.zeros(n_params)
            step_j[j] = steps[j]
            hessian[i, j] = (objective(x + step_i + step_j) - objective(x + step_i - step_j)
                             - objective(x - step_i + step_j) + objective(x - step_i - step_j)) / (4 * steps[i] * steps[j])
    return hessian


def estimate_ngarch(returns_pct: np.ndarray) -> dict:
    """Maximum-likelihood estimation of one asset's NGARCH model on returns in percent.

    Returns the estimates, their standard errors, the log-likelihood and the initial variance.
    """
    initial_variance = np.var(returns_pct)

    def objective(params: np.ndarray) -> float:
        return compute_neg_loglik(params, returns_pct, initial_variance)

    starts = [[np.mean(returns_pct), omega_share * initial_variance, alpha, beta, theta] + shape
              for omega_share in START_OMEGA_SHARES for alpha, beta in START_ALPHA_BETA
              for theta in START_THETAS for shape in START_SHAPES]
    # Global search from every starting point, then a derivative-free polish of the best one
    best = min((minimize(objective, start, method="L-BFGS-B", bounds=BOUNDS) for start in starts),
               key=lambda result: result.fun)
    polished = minimize(objective, best.x, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 5000})
    estimates = polished.x if polished.fun < best.fun else best.x

    # Standard errors: square roots of the diagonal of the inverse Hessian
    hessian = compute_hessian(objective, estimates)
    with np.errstate(invalid="ignore"):
        std_errors = np.sqrt(np.diag(np.linalg.inv(hessian)))
    return {"x": estimates, "se": std_errors, "loglik": -objective(estimates), "h0": initial_variance}


def compute_normal_scores(z: np.ndarray, shape) -> np.ndarray:
    """Map standardised shocks to normal scores: Phi^-1(F(z)), F being the fitted shock distribution.

    The correlation of the two assets' scores is the parameter rho of the Gaussian copula.
    """
    if SHOCKS == "nig":
        grid, cdf = build_nig_table(*shape)
        uniforms = np.interp(z, grid, cdf)
    else:
        nu = shape[0]
        uniforms = student_t.cdf(z * np.sqrt(nu / (nu - 2)), df=nu)
    return norm.ppf(np.clip(uniforms, UNIFORM_CLIP, 1 - UNIFORM_CLIP))


def summarise_residuals(z: np.ndarray) -> dict:
    """Moments of the standardised residuals and Ljung-Box p-value of their squares."""
    ljung_box = acorr_ljungbox(z ** 2, lags=[LJUNG_BOX_LAGS], return_df=True)
    return {"mean": float(np.mean(z)), "std": float(np.std(z)), "skew": float(skew(z)),
            "excess_kurtosis": float(kurtosis(z)), "ljungbox_z2_pvalue": float(ljung_box["lb_pvalue"].iloc[0])}


def plot_volatilities(daily: pd.DataFrame, train_end: pd.Timestamp, validation_end: pd.Timestamp) -> Path:
    """Plot the annualised conditional volatility of both assets and shade validation and test."""
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for asset, label, color in [("uso", "USO", "#2f6fb3"), ("jet", "Jet fuel", "#c26a1b")]:
        ax.plot(daily["date"], annualise_volatility(daily[f"h_{asset}"]), label=label, color=color, lw=1)
    ax.axvspan(train_end, validation_end, color="grey", alpha=0.12, label="validation")
    ax.axvspan(validation_end, daily["date"].max(), color="grey", alpha=0.25, label="test")
    ax.set_ylabel("Annualised conditional volatility")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, None)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = FIGURES / f"ngarch_volatility{SUFFIX}.png"
    fig.savefig(path, dpi=200)
    return path


def main() -> None:
    panel = pd.read_csv(PROCESSED / "daily_panel.csv", parse_dates=["date"]).dropna(subset=["r_uso", "r_jet"])
    panel = panel.reset_index(drop=True)
    cycles = pd.read_csv(PROCESSED / "monthly_decisions.csv", parse_dates=["T"])
    train_end = cycles.loc[cycles["split"] == "train", "T"].max()
    validation_end = cycles.loc[cycles["split"] == "validation", "T"].max()
    in_train = (panel["date"] <= train_end).to_numpy()
    print(f"Training returns: {in_train.sum()} days, {panel['date'].min().date()} -> {train_end.date()}\n")

    # Steps 2-5 and 7: one NGARCH model per asset, estimated on training days, filtered on all days
    params, diagnostics = {}, {}
    daily = pd.DataFrame({"date": panel["date"]})
    for asset in ASSETS:
        returns_pct = PERCENT * panel[f"r_{asset}"].to_numpy()
        fitted = estimate_ngarch(returns_pct[in_train])
        estimates, std_errors = fitted["x"], fitted["se"]
        mu, omega, alpha, beta, theta = estimates[:N_GARCH_PARAMS]
        shape = estimates[N_GARCH_PARAMS:]
        persistence = compute_persistence(alpha, beta, theta)
        long_run_variance = omega / (1 - persistence)

        h_pct, z = filter_variance(estimates, returns_pct, fitted["h0"])
        daily[f"h_{asset}"] = h_pct / PERCENT ** 2
        daily[f"z_{asset}"] = z
        daily[f"score_{asset}"] = compute_normal_scores(z, shape)

        # Saved parameters are in decimal units (mu per day, omega per day squared)
        params[asset] = {"mu": mu / PERCENT, "omega": omega / PERCENT ** 2, "alpha": alpha, "beta": beta,
                         "theta": theta, **dict(zip(SHAPE_NAMES, shape)), "h0": fitted["h0"] / PERCENT ** 2}
        diagnostics[asset] = {"persistence": persistence,
                              "half_life_days": float(np.log(0.5) / np.log(persistence)),
                              "long_run_annual_vol": float(np.sqrt(TRADING_DAYS_PER_YEAR * long_run_variance) / PERCENT),
                              "loglik": fitted["loglik"]}
        print(f"{asset.upper()}  (log-likelihood {fitted['loglik']:.1f})")
        for name, value, std_error in zip(PARAM_NAMES, estimates, std_errors):
            print(f"  {name:6s} = {value:9.4f}   (s.e. {std_error:.4f})")
        print(f"  persistence = {persistence:.4f}   half-life = {diagnostics[asset]['half_life_days']:.0f} days   "
              f"long-run annual vol = {diagnostics[asset]['long_run_annual_vol']:.1%}\n")
    print("(mu and omega are in percent units above; the saved file uses decimals)\n")

    # Step 6: copula correlation from the normal scores of the training days
    rho = float(np.corrcoef(daily.loc[in_train, "score_uso"], daily.loc[in_train, "score_jet"])[0, 1])
    rho_after = float(np.corrcoef(daily.loc[~in_train, "score_uso"], daily.loc[~in_train, "score_jet"])[0, 1])
    params["rho"] = rho
    params["train_end"] = str(train_end.date())
    raw_correlation = panel.loc[in_train, ["r_uso", "r_jet"]].corr().iloc[0, 1]
    print(f"rho (copula, training)   = {rho:.3f}")
    print(f"rho after training       = {rho_after:.3f}")
    print(f"raw daily return correlation (training) = {raw_correlation:.3f}\n")

    # Step 8: residual checks, in and out of sample
    print("Standardised residual checks (should be: mean 0, std 1, high Ljung-Box p-value):")
    rows = []
    for period, in_period in [("train", in_train), ("after train", ~in_train)]:
        for asset in ASSETS:
            stats = summarise_residuals(daily.loc[in_period, f"z_{asset}"].to_numpy())
            rows.append({"period": period, "asset": asset} | {name: round(value, 3) for name, value in stats.items()})
    print(pd.DataFrame(rows).to_string(index=False))
    for asset in ASSETS:
        if SHOCKS == "nig":
            implied_skew, implied_kurtosis = (float(m) for m in norminvgauss.stats(
                params[asset]["a"], params[asset]["b"], moments="sk"))
            print(f"  skewness and excess kurtosis implied by the fitted NIG for {asset}: "
                  f"{implied_skew:.2f}, {implied_kurtosis:.2f}")
        else:
            nu = params[asset]["nu"]
            implied_kurtosis = 6 / (nu - 4) if nu > 4 else float("inf")
            print(f"  excess kurtosis implied by the fitted Student-t for {asset}: {implied_kurtosis:.2f}")

    # Step 9: save
    params["shocks"] = SHOCKS
    with open(PROCESSED / f"ngarch_params{SUFFIX}.json", "w") as file:
        json.dump(params | {"diagnostics": diagnostics}, file, indent=2)
    daily.to_csv(PROCESSED / f"ngarch_daily{SUFFIX}.csv", index=False, float_format="%.8g")
    figure_path = plot_volatilities(daily, train_end, validation_end)
    print(f"\nSaved parameters, daily volatilities and {figure_path}")


if __name__ == "__main__":
    main()
