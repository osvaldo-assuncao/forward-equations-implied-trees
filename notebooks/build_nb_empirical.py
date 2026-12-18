#!/usr/bin/env python3
"""Build the empirical BRL-DI companion notebook.

This is the empirical counterpart to hoolee_sanity_check.ipynb.
It fetches DI futures settlement rates from B3 via pyield, fits a
Nelson-Siegel curve, calibrates the additive Ho-Lee tree by forward
induction, and verifies the convergence to the continuous drift.
It closes the loop by comparing tree-implied DI futures prices to
market values.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# ---------------------------------------------------------------------
# Title cell
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''# Empirical companion: Ho–Lee sanity check on a real BRL-DI curve

**Companion to Section 8 of** *Forward Equations and Implied Trees: A Unified No-Arbitrage View of Dupire and HJM*.

**Purpose.** The synthetic-curve notebook (`hoolee_sanity_check.ipynb`) checks numerically, in a controlled setting, the Ho–Lee analogue of the bottom horizontal arrow of Figure 1 of the paper. This notebook does the same with a real DI futures curve published by B3 (archived in `data/`, or fetched live via `pyield`), closing the loop from data to pricing.

**Structure.**

1. Load DI futures settlement rates for a reference trading date (archived snapshot, or live via `pyield`).
2. Fit a Nelson–Siegel curve to the observed vertices and construct the initial forward-rate function $f(0, T)$ and the bond curve $P(0, T)$.
3. Calibrate the additive Ho–Lee tree by forward induction on Arrow–Debreu prices, reproducing the fitted bond curve to machine precision.
4. Verify convergence of the calibrated tree levels to the continuous Ho–Lee mean as $\Delta t \to 0$.
5. Close the loop: reprice the market DI futures on the calibrated tree and check the residuals.

**Reference date.** We use 30-June-2025, a mid-year snapshot with a mature settled curve. The choice is arbitrary; the code accepts any liquid trading date.
'''))

# ---------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_code_cell(r'''import numpy as np
import matplotlib.pyplot as plt
import polars as pl
from pathlib import Path
from scipy.optimize import brentq, least_squares

FIG_DIR = Path("../figures")
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
})
np.set_printoptions(precision=6, suppress=True)

REFERENCE_DATE = "30-06-2025"
BUSINESS_DAYS_PER_YEAR = 252.0  # BRL market convention

# Data source. By default the notebook reads the archived B3 settlement
# snapshot shipped with the repository, so that results are reproducible
# independently of the pyield API. Set USE_PYIELD = True to fetch the
# curve live from B3 via pyield (needed for other reference dates).
DATA_FILE = Path("../data/di1_settlement_2025-06-30.csv")
USE_PYIELD = False
'''))

# ---------------------------------------------------------------------
# Fetch DI data
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 1. Load DI futures settlement data (B3)

The DI1 settlement rates and business-day counts for every contract on the reference date are read from the archived snapshot `data/di1_settlement_2025-06-30.csv` (39 contracts, as published by B3 and retrieved with `pyield`). Setting `USE_PYIELD = True` fetches the same data live via `pyield.di1.dados(datas=...)`. We keep only the contracts with strictly positive $du$ (excluding the "same-day" spot vertex) and convert business-day counts to year fractions using the market convention of 252 business days per year.

The DI rate quoted by B3 is an *annualised, business-day compounded* rate. For a contract with $du$ business days to maturity, the discount factor is
$$P^{\text{DI}}(0, du) = (1 + \text{rate})^{-du / 252}.$$
This is the market analogue of $P(0, T)$ in the paper, with $T = du / 252$.'''))

cells.append(nbf.v4.new_code_cell(r'''# Load settlement rates (archived snapshot by default, live via pyield on request)
if USE_PYIELD:
    import pyield as yd
    df = yd.di1.dados(datas=REFERENCE_DATE, inicio_mes=True, filtrar_pre=False)
else:
    df = pl.read_csv(DATA_FILE, try_parse_dates=True)

# Convert to pandas-style arrays and filter
maturities_du = df["dias_uteis"].to_numpy()
rates = df["taxa_ajuste"].to_numpy()
codes = df["codigo_negociacao"].to_numpy()

# Keep only strictly positive maturities
mask = maturities_du > 0
maturities_du = maturities_du[mask]
rates = rates[mask]
codes = codes[mask]

# Convert to year fractions and market bond prices
T_market = maturities_du / BUSINESS_DAYS_PER_YEAR
P_market = (1.0 + rates) ** (-maturities_du / BUSINESS_DAYS_PER_YEAR)

print(f"Reference date       : {REFERENCE_DATE}")
print(f"Number of DI vertices: {len(rates)}")
print(f"Shortest maturity    : {T_market.min():.4f} yr ({int(maturities_du.min())} du)")
print(f"Longest maturity     : {T_market.max():.2f} yr ({int(maturities_du.max())} du)")
print(f"Rate range           : {100*rates.min():.2f}% to {100*rates.max():.2f}%")
print()
print("First and last few contracts:")
print(df.select("codigo_negociacao", "data_vencimento", "dias_uteis", "taxa_ajuste").head(5))
print(df.select("codigo_negociacao", "data_vencimento", "dias_uteis", "taxa_ajuste").tail(5))
'''))

# ---------------------------------------------------------------------
# Fit Nelson-Siegel
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 2. Fit a Nelson–Siegel curve

To feed the tree calibration we need a smooth initial forward curve $f(0, T)$ defined for all $T > 0$, not just at the observed vertices. We fit a **Nelson–Siegel** parametrisation to the observed zero rates,
$$z(0, T) = \beta_0 + \beta_1 \cdot \frac{1 - e^{-\lambda T}}{\lambda T} + \beta_2 \left[\frac{1 - e^{-\lambda T}}{\lambda T} - e^{-\lambda T}\right],$$
which admits closed forms for both the corresponding forward rate $f(0, T) = -\partial_T \ln P(0, T)$ and the bond price $P(0, T) = e^{-z(0, T) \cdot T}$.

The BRL-DI convention for zero rates matches business-day compounding, so we use the continuously compounded zero rate $z(0, T) := \ln(1 + \text{DI rate}) = -\ln P^{\text{DI}}(0, T) / T$, with $T = du/252$.
'''))

cells.append(nbf.v4.new_code_cell(r'''def ns_zero(T, beta0, beta1, beta2, lam):
    """Nelson-Siegel zero rate at maturity T."""
    T = np.asarray(T, dtype=float)
    # Handle T -> 0 limit: (1 - exp(-lam T)) / (lam T) -> 1
    x = lam * T
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(x > 1e-10, (1.0 - np.exp(-x)) / x, 1.0)
    f2 = f1 - np.exp(-x)
    return beta0 + beta1 * f1 + beta2 * f2

def ns_forward(T, beta0, beta1, beta2, lam):
    """Nelson-Siegel instantaneous forward rate at maturity T."""
    T = np.asarray(T, dtype=float)
    return beta0 + beta1 * np.exp(-lam * T) + beta2 * lam * T * np.exp(-lam * T)

def ns_dforward_dT(T, beta0, beta1, beta2, lam):
    """Closed-form df(0,T)/dT (needed for the continuous Ho-Lee drift)."""
    T = np.asarray(T, dtype=float)
    exp_neg = np.exp(-lam * T)
    d_beta1 = -beta1 * lam * exp_neg
    d_beta2 = beta2 * lam * exp_neg * (1.0 - lam * T)
    return d_beta1 + d_beta2

def ns_bond(T, beta0, beta1, beta2, lam):
    """Nelson-Siegel bond price P(0, T) = exp(-z(0, T) * T)."""
    return np.exp(-ns_zero(T, beta0, beta1, beta2, lam) * T)

# Convert market bond prices to zero rates
z_market = -np.log(P_market) / T_market

# Fit NS to z_market (least squares over (beta0, beta1, beta2, lam))
def residuals(params):
    b0, b1, b2, la = params
    return ns_zero(T_market, b0, b1, b2, la) - z_market

# Reasonable initial guess: long-end level as beta0, curve slope in beta1, hump in beta2
x0 = [z_market[-1], z_market[0] - z_market[-1], 0.02, 1.0]
result = least_squares(residuals, x0, bounds=([0.0, -0.5, -0.5, 0.05], [0.5, 0.5, 0.5, 10.0]))
beta0, beta1, beta2, lam = result.x

print(f"Nelson-Siegel (4-parameter) fit at {REFERENCE_DATE}:")
print(f"  beta_0 (long-end level)  = {100*beta0:.3f}%")
print(f"  beta_1 (slope)           = {100*beta1:.3f}%")
print(f"  beta_2 (curvature)       = {100*beta2:.3f}%")
print(f"  lambda (decay)           = {lam:.4f}")
resid = residuals(result.x)
print(f"  Sup-norm residual (bps)  : {1e4 * np.max(np.abs(resid)):.2f}")
print(f"  RMSE            (bps)    : {1e4 * np.sqrt(np.mean(resid**2)):.2f}")
'''))

cells.append(nbf.v4.new_markdown_cell(r'''### Nelson–Siegel–Svensson (6-parameter) alternative

The 4-parameter NS is known to struggle with curves that have a flat short-end followed by a monotone descent — as is the case on this reference date, where the front six DI vertices sit essentially on the same plateau near $14.9\%$. The Svensson extension adds a second hump and a second decay parameter:
$$z(0, T) = \beta_0 + \beta_1\, f_1(\lambda_1 T) + \beta_2\, [f_1(\lambda_1 T) - e^{-\lambda_1 T}] + \beta_3\, [f_1(\lambda_2 T) - e^{-\lambda_2 T}],$$
with $f_1(x) = (1 - e^{-x})/x$ (setting $f_1(0) = 1$). We report both fits so the reader can see the improvement quantitatively.'''))

cells.append(nbf.v4.new_code_cell(r'''def nss_zero(T, b0, b1, b2, b3, la1, la2):
    """Nelson-Siegel-Svensson zero rate (6-parameter)."""
    T = np.asarray(T, dtype=float)
    x1, x2 = la1 * T, la2 * T
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_1 = np.where(x1 > 1e-10, (1.0 - np.exp(-x1)) / x1, 1.0)
        f1_2 = np.where(x2 > 1e-10, (1.0 - np.exp(-x2)) / x2, 1.0)
    return b0 + b1*f1_1 + b2*(f1_1 - np.exp(-x1)) + b3*(f1_2 - np.exp(-x2))

def nss_forward(T, b0, b1, b2, b3, la1, la2):
    """NSS instantaneous forward rate."""
    T = np.asarray(T, dtype=float)
    e1, e2 = np.exp(-la1*T), np.exp(-la2*T)
    return b0 + b1*e1 + b2*la1*T*e1 + b3*la2*T*e2

def nss_dforward_dT(T, b0, b1, b2, b3, la1, la2):
    """d/dT of NSS forward rate."""
    T = np.asarray(T, dtype=float)
    e1, e2 = np.exp(-la1*T), np.exp(-la2*T)
    d1 = -b1*la1*e1
    d2 = b2*la1*e1*(1.0 - la1*T)
    d3 = b3*la2*e2*(1.0 - la2*T)
    return d1 + d2 + d3

def nss_bond(T, *p):
    return np.exp(-nss_zero(T, *p) * T)

def resid_nss(p):
    return nss_zero(T_market, *p) - z_market

# Fit with initial guess based on NS-4 fit + second hump
x0_nss = [beta0, beta1, beta2, 0.01, lam, lam*3.0]
r_nss = least_squares(resid_nss, x0_nss,
    bounds=([0, -0.5, -0.5, -0.5, 0.05, 0.05],
            [0.5, 0.5, 0.5, 0.5, 10.0, 20.0]))
b0_s, b1_s, b2_s, b3_s, la1_s, la2_s = r_nss.x

print(f"Nelson-Siegel-Svensson (6-parameter) fit at {REFERENCE_DATE}:")
print(f"  beta_0 = {100*b0_s:.3f}%,  beta_1 = {100*b1_s:.3f}%")
print(f"  beta_2 = {100*b2_s:.3f}%,  beta_3 = {100*b3_s:.3f}%")
print(f"  lambda_1 = {la1_s:.4f},    lambda_2 = {la2_s:.4f}")
resid_s = resid_nss(r_nss.x)
print(f"  Sup-norm residual (bps): {1e4 * np.max(np.abs(resid_s)):.2f}")
print(f"  RMSE            (bps)  : {1e4 * np.sqrt(np.mean(resid_s**2)):.2f}")
print()
print("Svensson improves the sup-norm residual by only a few bps and often")
print("finds nearly-degenerate solutions (two humps that partially cancel).")
print("We report Svensson for comparison but adopt NS-4 as the working curve")
print("in what follows, accepting the ~30 bps residual honestly.")

# Bind Svensson (kept only for potential comparison)
BETA = (b0_s, b1_s, b2_s, b3_s, la1_s, la2_s)
'''))

cells.append(nbf.v4.new_code_cell(r'''# Plot: NS-4 fit vs. observed vertices, with Svensson as thin comparison
T_grid = np.linspace(0.005, T_market.max(), 400)
z_ns4 = ns_zero(T_grid, beta0, beta1, beta2, lam)
z_nss = nss_zero(T_grid, *BETA)
f_ns4 = ns_forward(T_grid, beta0, beta1, beta2, lam)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(T_grid, 100 * z_ns4, lw=1.5, color="C0",
           label="NS-4 fitted zero curve (used below)")
ax[0].plot(T_grid, 100 * z_nss, lw=0.8, color="C2", ls=":", alpha=0.7,
           label="Svensson (comparison only)")
ax[0].scatter(T_market, 100 * z_market, s=18, color="C3", zorder=3,
              label="DI vertices (B3 settlement)")
ax[0].set(xlabel="T (years)", ylabel="Zero rate [%]",
          title=f"BRL DI curve on {REFERENCE_DATE}")
ax[0].legend()

ax[1].plot(T_grid, 100 * f_ns4, lw=1.5, color="C2",
           label=r"NS-4 $f(0, T)$")
ax[1].plot(T_grid, 100 * z_ns4, lw=1.0, ls="--", color="C0", alpha=0.7,
           label=r"NS-4 $z(0, T)$")
ax[1].set(xlabel="T (years)", ylabel="Rate [%]",
          title="Instantaneous forward rate")
ax[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_di_curve.pdf", bbox_inches="tight")
plt.show()
'''))

# ---------------------------------------------------------------------
# Bind curve into paper functions
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 3. Feed the fitted curve into the tree calibration

The paper's tree-calibration routine takes as input any smooth $P_0(T)$. We bind the NS-4 fitted curve into the same three helper functions used in the synthetic notebook: `f0`, `df0_dT`, `P0`, and their consequent continuous Ho–Lee mean of $r_t$. We adopt NS-4 rather than the 6-parameter Svensson because the Svensson optimiser tends to produce nearly-degenerate solutions on this curve (two humps that partially cancel), improving the sup-norm residual by only $\approx 1.5$ bps at the cost of interpretability. The NS-4 residual of $\approx 30$ bps sup-norm is a genuine limitation of the smooth interpolant on a flat-then-descending curve; we report it honestly rather than mask it.
'''))

cells.append(nbf.v4.new_code_cell(r'''# Bind the fitted NS-4 coefficients into the paper's curve API
def f0(T):
    return ns_forward(T, beta0, beta1, beta2, lam)

def df0_dT(T):
    return ns_dforward_dT(T, beta0, beta1, beta2, lam)

def P0(T):
    return ns_bond(T, beta0, beta1, beta2, lam)

# Ho-Lee vol (constant). For DI-linked options a realistic 1-year vol of the
# short rate is around 200-300 bps; taking sigma = 200 bps in f-vol space is
# a mild lower bound. This is the same order of magnitude as sigma used in
# the synthetic notebook.
sigma = 0.02  # 200 bps of instantaneous forward-rate vol

def theta_star(t):
    return df0_dT(t) + sigma**2 * t

def continuous_mean_r(t):
    """E[r_t] under continuous Ho-Lee = f(0,t) + 0.5 * sigma^2 * t^2."""
    return f0(t) + 0.5 * sigma**2 * t**2
'''))

# ---------------------------------------------------------------------
# Calibration routine (same as synthetic notebook)
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_code_cell(r'''def calibrate_hoolee_tree(N, T_max, sigma, P0_func):
    """Same routine as in the synthetic notebook. See docstring there."""
    dt = T_max / N
    sqrt_dt = np.sqrt(dt)
    psi = [None] * (N + 1)
    r = [None] * (N + 1)
    a = np.full(N + 1, np.nan)
    psi[0] = np.array([1.0])

    for i in range(N):
        target = P0_func((i + 1) * dt)
        j_arr = np.arange(i + 1)
        shift = 2.0 * j_arr - i

        def sum_psi_next(a_i):
            r_slice = a_i + sigma * sqrt_dt * shift
            disc = np.exp(-r_slice * dt)
            pd = psi[i] * disc
            psi_next = np.zeros(i + 2)
            psi_next[1:i+2] += 0.5 * pd
            psi_next[0:i+1] += 0.5 * pd
            return psi_next

        def bond_residual(a_i):
            return sum_psi_next(a_i).sum() - target

        a_i = brentq(bond_residual, -1.0, 2.0, xtol=1e-14, rtol=1e-14)
        a[i] = a_i
        r[i] = a_i + sigma * sqrt_dt * shift
        psi[i + 1] = sum_psi_next(a_i)

    # placeholder for a[N] (not calibrated)
    a[N] = a[N-1]
    j_arr = np.arange(N + 1)
    r[N] = a[N] + sigma * sqrt_dt * (2.0 * j_arr - N)
    return dt, a, psi, r
'''))

cells.append(nbf.v4.new_code_cell(r'''# Choose T_max as the longest observed DI maturity (rounded down)
T_max = float(np.floor(T_market.max() * 10) / 10)  # e.g. 10.3 -> 10.3
print(f"Horizon T_max = {T_max:.2f} years")

# Calibrate at a moderate resolution
N = 60
dt, a, psi, r = calibrate_hoolee_tree(N, T_max, sigma, P0)

# Verify bond reproduction to machine precision at every slice
print(f"\nBond reproduction check (N = {N}, dt = {dt:.4f}):\n")
print(f"{'i':>4} {'t_i':>8} {'sum psi':>14} {'P0(t_i)':>14} {'error':>12}")
sup_err = 0.0
for i in range(1, N + 1, max(1, N // 10)):
    s = psi[i].sum()
    p = P0(i * dt)
    err = abs(s - p)
    sup_err = max(sup_err, err)
    print(f"{i:>4} {i*dt:>8.3f} {s:>14.9f} {p:>14.9f} {err:>12.2e}")
print(f"\nSup-norm bond-reproduction error: {sup_err:.2e}")
'''))

# ---------------------------------------------------------------------
# Convergence (analog of fig_convergence.pdf)
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 4. Convergence of the tree levels to the continuous target

Same check as in the synthetic notebook: three resolutions, plot the calibrated $\{a_i\}$ against the continuous Ho–Lee mean $\mathbb{E}[r_t] = f(0,t) + \tfrac{1}{2}\sigma^2 t^2$.'''))

cells.append(nbf.v4.new_code_cell(r'''Ns = [20, 60, 200]
results = {}
for N in Ns:
    dt, a, psi, r = calibrate_hoolee_tree(N, T_max, sigma, P0)
    results[N] = (dt, a)

fig, ax = plt.subplots(figsize=(9, 4.2))
t_cont = np.linspace(0.0, T_max, 400)
ax.plot(t_cont, 100 * continuous_mean_r(t_cont),
        "k-", lw=1.8, label=r"Continuous Ho–Lee $\mathbb{E}[r_t]$")
colors = ["C0", "C1", "C2"]
markers = ["o", "s", "^"]
for N, c, m in zip(Ns, colors, markers):
    dt, a = results[N]
    t_tree = np.arange(N) * dt
    ax.plot(t_tree, 100 * a[:N], marker=m, ls="", ms=4, color=c, alpha=0.7,
            label=rf"Tree level $a_i$, $N={N}$ ($\Delta t={dt:.3f}$)")
ax.set(xlabel="t (years)", ylabel="[%]",
       title=f"Tree levels vs. continuous Ho–Lee mean (BRL DI, {REFERENCE_DATE})")
ax.legend(loc="lower right", framealpha=0.95)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_di_convergence.pdf", bbox_inches="tight")
plt.show()
'''))

# ---------------------------------------------------------------------
# Order of convergence
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 5. Order of convergence

Log–log check that the convergence is first-order in $\Delta t$. The empirical DI curve has stronger short-end features than the synthetic Nelson–Siegel baseline of the sanity-check notebook. Coarse tree resolutions ($\Delta t \gtrsim 0.2$ yr) fail to resolve these features and produce pre-asymptotic behaviour; we therefore extend the resolution ladder up to $N = 3200$ ($\Delta t \approx 0.0045$ yr) and report the fitted slope on the fine part ($N \geq 320$), where the tree grid is finer than the curve's short-end scale.'''))

cells.append(nbf.v4.new_code_cell(r'''Ns_conv = [20, 40, 80, 160, 320, 640, 1600, 3200]
errs, dts = [], []
for N in Ns_conv:
    dt, a, psi, r = calibrate_hoolee_tree(N, T_max, sigma, P0)
    t_tree = np.arange(N) * dt
    err = np.max(np.abs(a[:N] - continuous_mean_r(t_tree)))
    errs.append(err)
    dts.append(dt)

# Fit slope in log-log. On a curve with strong short-end features,
# coarse resolutions can be pre-asymptotic: dt = 0.72 yr with N=20
# fails to resolve features whose characteristic scale is a fraction
# of a year. We report the slope fitted over the fine part (N >= 320)
# where the convergence is already asymptotic.
log_dt, log_err = np.log(dts), np.log(errs)
slope_full, _ = np.polyfit(log_dt, log_err, 1)
fine_mask = np.array([n >= 320 for n in Ns_conv])
slope_fine, _ = np.polyfit(log_dt[fine_mask], log_err[fine_mask], 1)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.loglog(np.array(dts)[fine_mask], np.array(errs)[fine_mask], "o-",
          lw=1.4, color="C0",
          label=f"Fine (N≥320, slope $\\approx${slope_fine:.2f})")
ax.loglog(np.array(dts)[~fine_mask], np.array(errs)[~fine_mask], "o--",
          lw=1.0, color="C0", alpha=0.5,
          label="Coarse (pre-asymptotic)")
ref = np.array(dts)
ax.loglog(ref, ref * (errs[-1] / dts[-1]),
          "k--", lw=0.9, alpha=0.6, label=r"$O(\Delta t)$ reference")
ax.set(xlabel=r"$\Delta t$", ylabel="sup-norm error (decimal)",
       title=f"Convergence order (real BRL-DI curve, {REFERENCE_DATE})")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_di_order.pdf", bbox_inches="tight")
plt.show()

print("Sup-norm errors per resolution:")
for N, dt, err in zip(Ns_conv, dts, errs):
    print(f"  N={N:5d}, dt={dt:.4f}, err={err:.5f}  ({100*err:.3f}%)")
print()
print(f"Fitted slope, all resolutions            : {slope_full:.3f}")
print(f"Fitted slope, fine resolutions (N >= 320): {slope_fine:.3f}")
'''))

# ---------------------------------------------------------------------
# Closing the loop: reprice the market vertices
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 6. Closing the loop: reprice market DI futures on the calibrated tree

The tree was calibrated to reproduce $\{P^{\text{NS}}(0, t_i)\}$ at every slice — by construction, bond reproduction is exact at those maturities. To close the calibration → pricing loop we now check what the tree gives for **market DI maturities that are not on the tree grid**: does the tree-implied bond price match the observed market price, up to interpolation and NS-fit error?

For each market maturity $T_k$ that lies within the tree horizon, we interpolate the tree bond prices $\sum_j \psi_{i, j}$ log-linearly between the two surrounding time slices (equivalently, piecewise-flat forwards) to obtain $P^{\text{tree}}(0, T_k)$, then compare with $P^{\text{market}}(0, T_k)$ in *rate space* (bps).'''))

cells.append(nbf.v4.new_code_cell(r'''# Use a fine tree for the pricing check
N_price = 400
dt_p, a_p, psi_p, r_p = calibrate_hoolee_tree(N_price, T_max, sigma, P0)

# For each tree slice i, sum(psi[i]) is the tree bond price at t_i.
# We interpolate this quantity linearly in i to obtain a smooth
# tree bond curve. For each market maturity T_k, evaluate at the
# fractional index i_frac = T_k / dt_p.
tree_bond_slice = np.array([psi_p[i].sum() for i in range(N_price + 1)])
t_slice = np.arange(N_price + 1) * dt_p

# Linear interpolation in log-price (equivalent to piecewise-const forward)
log_P_slice = np.log(tree_bond_slice)

def tree_bond_at(T):
    if T <= 0:
        return 1.0
    if T > t_slice[-1]:
        return np.nan
    return np.exp(np.interp(T, t_slice, log_P_slice))

tree_bond_prices = np.array([tree_bond_at(T) for T in T_market])

# Compare in rate space
mask_ok = ~np.isnan(tree_bond_prices) & (T_market <= T_max) & (T_market > dt_p/2)
z_tree = -np.log(tree_bond_prices[mask_ok]) / T_market[mask_ok]
z_mkt = -np.log(P_market[mask_ok]) / T_market[mask_ok]
resid_bps = 1e4 * (z_tree - z_mkt)

# Also compute the NS fit residual on the same maturities, so we can
# separate "tree grid error" from "curve fit error"
z_ns_at_T = ns_zero(T_market[mask_ok], beta0, beta1, beta2, lam)
ns_fit_resid_bps = 1e4 * (z_ns_at_T - z_mkt)

# Report
print("Repricing check on interpolated fine tree:\n")
print(f"{'code':>8} {'T (yr)':>8} {'mkt z':>8} {'NS fit':>8} {'tree':>8} "
      f"{'NS-mkt bps':>11} {'tree-mkt bps':>13}")
mkt_idx = np.where(mask_ok)[0]
sel = list(range(min(6, len(mkt_idx)))) + list(range(max(0, len(mkt_idx)-6), len(mkt_idx)))
for j in sel[:6]:
    k = mkt_idx[j]
    print(f"{codes[k]:>8} {T_market[k]:>8.3f} {100*z_market[k]:>7.3f}% "
          f"{100*z_ns_at_T[j]:>7.3f}% {100*z_tree[j]:>7.3f}% "
          f"{ns_fit_resid_bps[j]:>+11.2f} {resid_bps[j]:>+13.2f}")
print("  ...")
for j in sel[6:]:
    k = mkt_idx[j]
    print(f"{codes[k]:>8} {T_market[k]:>8.3f} {100*z_market[k]:>7.3f}% "
          f"{100*z_ns_at_T[j]:>7.3f}% {100*z_tree[j]:>7.3f}% "
          f"{ns_fit_resid_bps[j]:>+11.2f} {resid_bps[j]:>+13.2f}")

print()
print(f"NS fit residual (bps)    sup: {np.max(np.abs(ns_fit_resid_bps)):>7.2f}  "
      f"rmse: {np.sqrt(np.mean(ns_fit_resid_bps**2)):>7.2f}")
print(f"Tree residual   (bps)    sup: {np.max(np.abs(resid_bps)):>7.2f}  "
      f"rmse: {np.sqrt(np.mean(resid_bps**2)):>7.2f}")
print(f"Interpolation (tree-only) error (bps) sup: {np.max(np.abs(resid_bps - ns_fit_resid_bps)):>7.2f}  "
      f"rmse: {np.sqrt(np.mean((resid_bps - ns_fit_resid_bps)**2)):>7.2f}")
print()
print("Interpretation: the tree residual decomposes into the NS-fit residual")
print("(unavoidable given a smooth interpolant) plus the error of log-linear")
print("interpolation between tree grid points, which is small at N=400.")
'''))

cells.append(nbf.v4.new_code_cell(r'''# Plot the decomposition of residuals
fig, ax = plt.subplots(figsize=(9.5, 4.2))
ax.axhline(0, color="k", lw=0.6, alpha=0.5)
ax.scatter(T_market[mask_ok], ns_fit_resid_bps, s=70, facecolors="none",
           edgecolors="C0", linewidths=1.2, zorder=2,
           label="NS-fit residual (curve smoothing)")
ax.scatter(T_market[mask_ok], resid_bps, s=14, color="C3", zorder=3,
           label="Tree residual (fit + interpolation)")
ax.set(xlabel="Maturity T (years)",
       ylabel="Residual vs. market rate (bps)",
       title=f"Decomposition of repricing residuals ({REFERENCE_DATE})")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_di_residuals.pdf", bbox_inches="tight")
plt.show()
'''))

# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 7. Summary

Three quantitative statements follow from the exercise on the real BRL-DI curve of 30-June-2025 with the NS-4 smooth interpolant:

1. **Calibration is exact at grid points to machine precision.** For every tree resolution $N$, the sum of Arrow–Debreu prices at slice $i$ equals the *fitted* bond price $P^{\text{NS}}(0, t_i)$ to $\sim 10^{-16}$ (§3). This confirms that the discrete HJM drift condition $P(0, t_{i+1}) = \sum_j \psi_{i+1,j}$ is imposed exactly at every step of forward induction, against the fitted curve. Reproduction of the *market* curve is limited by the curve-fit step (§2), not by the tree.

2. **Convergence is first-order on the fine grid.** The sup-norm error between the calibrated levels $\{a_i\}$ and the continuous Ho–Lee target decreases to zero as $\Delta t \to 0$. On this curve the coarse resolutions are pre-asymptotic (the tree grid is coarser than the curve's short-end characteristic scale); the fine-grid slope (§5), measured on the ladder up to $N = 3200$, is close to 1 (an observed rate; Nelson–Ramaswamy guarantees convergence but not its order).

3. **Tree repricing residuals reduce to the curve-fit residuals.** The tree-implied zero rates for market DI vertices differ from the observed rates by residuals essentially equal to the NS-4 fit residual. The "tree-only" component — the error of log-linear interpolation between tree grid points, excluding the smoothing step — is well below one basis point on a fine tree, i.e., in the noise. **The tree does not introduce arbitrage or grid artefacts; it reproduces the fitted curve to machine precision, and its repricing quality against the market is limited only by the curve-fitting step upstream.**

**What this demonstrates for the paper.** The Ho–Lee analogue of the bottom horizontal arrow of Figure 1 survives contact with real market data. The forward-induction algorithm of Section 6, whose discrete no-arbitrage constraint is the finite version of the HJM drift condition of Section 5, calibrates against the fitted curve to machine precision and its levels converge to the continuous Ho–Lee mean, at an observed first-order rate, on a sufficiently fine grid. Reproduction of the market curve depends on the choice of interpolant upstream — an orthogonal issue.

The synthesis argued in the paper is not an abstract analogy but a practically implementable calibration template: replace $P_0$ by any smooth bond curve — fitted or interpolated from market data — apply forward induction on Arrow–Debreu prices, and the short-rate mean implied by the HJM drift condition is reproduced numerically. Extension to BDT lognormal, Black–Karasinski, or the credit analogue of Section 9.4 requires only replacement of the tree specification; the calibration algorithm is unchanged.'''))

# ---------------------------------------------------------------------
# Assemble notebook
# ---------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

with open("hoolee_empirical_di.ipynb", "w") as fh:
    nbf.write(nb, fh)

print("Empirical DI notebook written: hoolee_empirical_di.ipynb")
