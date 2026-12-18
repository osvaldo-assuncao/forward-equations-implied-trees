#!/usr/bin/env python3
"""Reproduce Table 3 of the paper (convergence-order sensitivity study).

Sup-norm error  max_i |a_i - E[r_{t_i}]|  between the calibrated Ho-Lee tree
levels a_i and the continuous Ho-Lee mean  E[r_t] = f(0,t) + sigma^2 t^2 / 2,
for three initial forward curves, sigma = 2% and horizon T_max = 14.4 years,
on the grid ladder N = 20, 40, ..., 3200. Also reports the fitted log-log
slopes over all resolutions and over the fine part (N >= 320).

Curves
------
* BRL DI (fitted): four-parameter Nelson-Siegel fit to the 30-June-2025 B3
  DI1 settlement curve (data/di1_settlement_2025-06-30.csv), with the same
  conventions and optimiser settings as notebooks/hoolee_empirical_di.ipynb.
* Flat low-rate: flat curve (beta1 = beta2 = 0). This row is dominated by the
  discretisation of the Ho-Lee convexity term sigma^2 t^2 / 2 and is
  invariant, at the printed precision, to the level beta0 and to small slopes
  (|beta1| up to about 0.1% with lambda = 1 gives the same row).
* Inverted / humped: Nelson-Siegel with beta1 = +5%, beta2 = -6%,
  lambda = 1.5 /yr (short end above the long end, sign change in beta2).

The sup-norm errors do not depend on beta0: a constant shift of f(0, .)
shifts both a_i and E[r_t] by the same amount.

Calibration
-----------
At each step the bond-reproduction condition
    sum_j psi_{i+1,j} = P(0, t_{i+1})
is solved for a_i in closed form,
    a_i = (1/dt) * ln( sum_j psi_{i,j} exp(-sigma sqrt(dt) (2j - i) dt) / P(0, t_{i+1}) ),
which is the exact root of the equation the notebooks solve with brentq.

Usage:  python scripts/table3_sensitivity.py
"""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import least_squares

SIGMA = 0.02
T_MAX = 14.4
N_LADDER = (20, 40, 80, 160, 320, 640, 1600, 3200)
N_FINE_MIN = 320
BUSINESS_DAYS_PER_YEAR = 252.0
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "di1_settlement_2025-06-30.csv"


# --------------------------------------------------------------------------
# Nelson-Siegel curve
# --------------------------------------------------------------------------
def ns_zero(T, b0, b1, b2, lam):
    T = np.asarray(T, dtype=float)
    x = lam * T
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(x > 1e-10, (1.0 - np.exp(-x)) / x, 1.0)
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x))


def ns_forward(T, b0, b1, b2, lam):
    T = np.asarray(T, dtype=float)
    return b0 + b1 * np.exp(-lam * T) + b2 * lam * T * np.exp(-lam * T)


def ns_bond(T, b0, b1, b2, lam):
    return np.exp(-ns_zero(T, b0, b1, b2, lam) * T)


def fit_brl_di():
    """NS-4 fit to the DI1 snapshot, identical to the empirical notebook."""
    df = pl.read_csv(DATA_FILE)
    du = df["dias_uteis"].to_numpy()
    rates = df["taxa_ajuste"].to_numpy()
    mask = du > 0
    du, rates = du[mask], rates[mask]
    T = du / BUSINESS_DAYS_PER_YEAR
    z = -np.log((1.0 + rates) ** (-du / BUSINESS_DAYS_PER_YEAR)) / T

    def resid(p):
        return ns_zero(T, *p) - z

    x0 = [z[-1], z[0] - z[-1], 0.02, 1.0]
    res = least_squares(resid, x0, bounds=([0.0, -0.5, -0.5, 0.05], [0.5, 0.5, 0.5, 10.0]))
    return tuple(res.x)


# --------------------------------------------------------------------------
# Additive Ho-Lee tree, forward induction on Arrow-Debreu prices
# --------------------------------------------------------------------------
def calibrate_levels(N, T_max, sigma, P0):
    dt = T_max / N
    step = sigma * np.sqrt(dt)
    psi = np.array([1.0])
    a = np.empty(N)
    for i in range(N):
        shift = step * (2.0 * np.arange(i + 1) - i)
        w = psi * np.exp(-shift * dt)
        a[i] = np.log(w.sum() / P0((i + 1) * dt)) / dt
        pd = w * np.exp(-a[i] * dt)
        nxt = np.zeros(i + 2)
        nxt[1:] += 0.5 * pd
        nxt[:-1] += 0.5 * pd
        psi = nxt
    return dt, a


def error_row(params, sigma=SIGMA, T_max=T_MAX, ladder=N_LADDER):
    errs = []
    for N in ladder:
        dt, a = calibrate_levels(N, T_max, sigma, lambda T: ns_bond(T, *params))
        t = np.arange(N) * dt
        target = ns_forward(t, *params) + 0.5 * sigma**2 * t**2
        errs.append(np.max(np.abs(a - target)))
    errs = np.array(errs)
    log_dt, log_err = np.log(T_max / np.array(ladder)), np.log(errs)
    fine = np.array(ladder) >= N_FINE_MIN
    slope_all = np.polyfit(log_dt, log_err, 1)[0]
    slope_fine = np.polyfit(log_dt[fine], log_err[fine], 1)[0]
    return errs, slope_all, slope_fine


def main():
    brl = fit_brl_di()
    curves = [
        ("BRL DI (fitted)", brl),
        ("Flat low-rate", (0.04, 0.0, 0.0, 1.0)),
        ("Inverted / humped", (0.10, 0.05, -0.06, 1.5)),
    ]
    print(f"NS-4 fit to BRL DI 30-06-2025: beta0={100*brl[0]:.3f}%  beta1={100*brl[1]:.3f}%  "
          f"beta2={100*brl[2]:.3f}%  lambda={brl[3]:.4f}")
    print(f"sigma = {SIGMA:.0%}, T_max = {T_MAX} yr; errors in %\n")

    header = "Curve".ljust(20) + "".join(f"{N:>9d}" for N in N_LADDER) + "  slope_all  slope_fine"
    print(header)
    print("-" * len(header))
    latex = []
    for name, p in curves:
        errs, s_all, s_fine = error_row(p)
        print(name.ljust(20) + "".join(f"{100*e:9.4f}" for e in errs) + f"{s_all:11.2f}{s_fine:12.2f}")
        cells = " & ".join(f"{100*e:.3f}" for e in errs)
        latex.append(f"{name:<19} & {cells} & {s_all:.2f} & {s_fine:.2f} \\\\")

    print("\nLaTeX rows for Table 3:")
    print("\n".join(latex))


if __name__ == "__main__":
    main()
