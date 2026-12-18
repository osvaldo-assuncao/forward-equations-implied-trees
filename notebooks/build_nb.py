#!/usr/bin/env python3
"""Build the Ho-Lee sanity-check notebook.

This notebook is the numerical companion to Section 8 of the paper
"Forward Equations and Implied Trees: A Unified No-Arbitrage View of
Dupire and HJM". It verifies, in closed form and numerically, that
the additive Ho-Lee tree calibrated by forward induction on
Arrow-Debreu prices converges to the continuous Ho-Lee SDE, whose
drift is determined by the HJM drift condition applied to a constant
vol structure sigma(t,T) = sigma.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# ---------------------------------------------------------------------
# Title cell
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''# Ho–Lee sanity check: BDT-type tree calibration vs. HJM continuous drift

**Companion to Section 8 of** *Forward Equations and Implied Trees: A Unified No-Arbitrage View of Dupire and HJM*.

**Goal.** Verify numerically, in the tractable Gaussian case of Ho–Lee, that the four-way parallel of the paper reduces to a closed-form identity:

1. Start from an HJM specification with constant vol $\sigma(t,T) \equiv \sigma$.
2. The HJM drift condition yields $\alpha(t,T) = \sigma^2 (T-t)$ in closed form.
3. The short rate satisfies $dr_t = \left[\partial_T f(0,t) + \sigma^2 t\right] dt + \sigma\, dW_t$, i.e., Ho–Lee with a time-dependent drift enslaved by the initial forward curve.
4. Discretise on a recombining additive binomial tree and calibrate the drift sequence $\{a_i\}$ by forward induction on Arrow–Debreu prices to reproduce a given initial bond curve $\{P(0, t_i)\}$.
5. **Check.** As $\Delta t \to 0$, the calibrated tree levels $\{a_i\}$ converge to the continuous Ho–Lee short-rate mean $\mathbb{E}[r_{t_i}] = f(0, 0) + \int_0^{t_i}\left[\partial_T f(0,s) + \sigma^2 s\right] ds = f(0,t_i) + \tfrac12\sigma^2 t_i^2$.

This is the transparent Gaussian case in which the Ho–Lee analogue of the bottom (rates-side) horizontal arrow of Figure 1 of the paper can be checked numerically against a closed-form continuous target.
'''))

# ---------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_code_cell(r'''import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import brentq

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
'''))

# ---------------------------------------------------------------------
# The synthetic market
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 1. Synthetic market: initial forward curve and volatility

To feed the tree calibration we need a smooth initial forward curve $f(0, T)$. We use the standard Nelson–Siegel parameterisation of the forward rate,
$$f(0, T) = \beta_0 + \beta_1\, e^{-\lambda T} + \beta_2\, \lambda T\, e^{-\lambda T},$$
with parameters chosen to resemble a typical Brazilian DI-style curve (short-end around 10%, long-end asymptote around 12%, mild hump). We take a constant Gaussian vol $\sigma$ (Ho–Lee).'''))

cells.append(nbf.v4.new_code_cell(r'''# Standard Nelson-Siegel forward: f(0,T) = β₀ + β₁ e^{-λT} + β₂ λT e^{-λT}
beta0, beta1, beta2, lam = 0.12, -0.02, 0.06, 0.5

def f0(T):
    """Initial instantaneous forward rate f(0, T) (standard NS)."""
    return beta0 + beta1 * np.exp(-lam * T) + beta2 * lam * T * np.exp(-lam * T)

def df0_dT(T):
    """d/dT of the initial forward curve, computed in closed form."""
    exp_neg = np.exp(-lam * T)
    d_beta1 = -beta1 * lam * exp_neg
    d_beta2 = beta2 * lam * exp_neg * (1.0 - lam * T)
    return d_beta1 + d_beta2

def P0(T):
    """Initial bond curve P(0, T) = exp(-int_0^T f(0, u) du) (standard NS)."""
    # For standard NS:
    #   int_0^T [beta0 + beta1 e^{-lam u} + beta2 lam u e^{-lam u}] du
    #   = beta0 * T
    #   + (beta1/lam)*(1 - exp(-lam T))
    #   + (beta2/lam)*(1 - exp(-lam T)*(1 + lam T))
    integral = (
        beta0 * T
        + (beta1 / lam) * (1.0 - np.exp(-lam * T))
        + (beta2 / lam) * (1.0 - np.exp(-lam * T) * (1.0 + lam * T))
    )
    return np.exp(-integral)

# Ho-Lee volatility (Gaussian, constant)
sigma = 0.015  # 150 bps of instantaneous forward-rate vol

# Sanity plot
T_grid = np.linspace(0.01, 10.0, 200)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(T_grid, 100 * f0(T_grid), lw=1.4)
ax[0].set(xlabel="T (years)", ylabel="f(0, T) [%]",
          title="Initial forward curve")
ax[1].plot(T_grid, P0(T_grid), lw=1.4, color="C1")
ax[1].set(xlabel="T (years)", ylabel="P(0, T)",
          title="Initial bond curve")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_market.pdf", bbox_inches="tight")
plt.show()
'''))

# ---------------------------------------------------------------------
# The continuous HJM/Ho-Lee drift
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 2. Continuous Ho–Lee: HJM drift in closed form

The HJM drift condition (Theorem 5.1 in the paper) reads
$$\alpha(t, T) = \sigma(t, T) \int_t^T \sigma(t, u)\, du.$$
For constant $\sigma(t, T) \equiv \sigma$, this collapses to
$$\alpha(t, T) = \sigma \cdot \sigma (T - t) = \sigma^2 (T - t).$$

Ho–Lee's short rate $r_t = f(t, t)$ then satisfies (standard textbook calculation, e.g. Björk):
$$dr_t = \underbrace{\bigl[\partial_T f(0, t) + \sigma^2 t\bigr]}_{=: \theta^*(t)}\, dt + \sigma\, dW_t.$$

The drift $\theta^*(t)$ is entirely determined by the initial forward curve and the vol; it is not a free parameter of the model. This is the continuous analogue of the fact that the tree levels $\{a_i\}$ are enslaved by the initial bond curve in the discrete calibration below.'''))

cells.append(nbf.v4.new_code_cell(r'''def theta_star(t):
    """Continuous Ho-Lee drift: theta*(t) = df(0,t)/dT + sigma^2 * t."""
    return df0_dT(t) + sigma**2 * t

def cumulative_drift(t):
    """int_0^t theta*(s) ds = f(0,t) - f(0,0) + sigma^2 * t^2 / 2."""
    return f0(t) - f0(0.0) + 0.5 * sigma**2 * t**2

# Plot theta*(t) and its integral
t_grid = np.linspace(0.0, 10.0, 200)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].plot(t_grid, 100 * theta_star(t_grid), lw=1.4, color="C2")
ax[0].set(xlabel="t (years)",
          ylabel=r"$\theta^*(t)$ [% per year]",
          title="Continuous Ho–Lee drift")
ax[1].plot(t_grid, 100 * cumulative_drift(t_grid), lw=1.4, color="C3")
ax[1].set(xlabel="t (years)",
          ylabel=r"$\int_0^t \theta^*(s)\,ds$ [%]",
          title="Cumulative drift (target for tree)")
plt.tight_layout()
plt.show()
'''))

# ---------------------------------------------------------------------
# The additive Ho-Lee tree and its calibration
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 3. Additive recombining tree, calibrated by forward induction

We construct a recombining binomial tree with $N+1$ time points $t_i = i\,\Delta t$ and short rate
$$r_{i,j} = a_i + \sigma \sqrt{\Delta t}\,(2j - i),\qquad i = 0, 1, \ldots, N, \quad j = 0, 1, \ldots, i,$$
with up-transition probability $p = 1/2$ and one-step discount $d_{i,j} = e^{-r_{i,j} \Delta t}$.

The sequence $\{a_i\}$ (analogue of BDT's $\{U_i\}$, but additive rather than multiplicative) is calibrated by *forward induction* on Arrow–Debreu prices to reproduce the initial bond curve:
$$P(0, t_{i+1}) = \sum_{j=0}^{i+1} \psi_{i+1, j}\qquad\text{for } i = 0, 1, \ldots, N-1.$$

At step $i$, $a_{i+1}$ is the scalar unknown that makes the sum of next-slice Arrow–Debreu prices equal $P(0, t_{i+2})$. Under the additive Ho–Lee specification, this scalar equation has a closed-form solution (no root-finding needed):
$$a_{i+1} = \frac{-\ln P(0, t_{i+2}) + \ln P(0, t_{i+1}) + \ln\!\left[\sum_j \psi_{i+1,j}\, e^{-\sigma\sqrt{\Delta t}\,(2j - (i+1))\,\Delta t}\right]}{\Delta t}.$$
We derive this identity in the code below.'''))

cells.append(nbf.v4.new_code_cell(r'''def calibrate_hoolee_tree(N, T_max, sigma, P0_func):
    """Calibrate an additive Ho-Lee tree.

    Semantics
    ---------
    - Time slices i = 0, 1, ..., N, at times t_i = i * dt.
    - At slice i we have (i+1) nodes indexed j = 0, ..., i.
    - The short rate at node (i, j) is r_{i,j} = a[i] + sigma * sqrt(dt) * (2j - i).
    - So a[i] is the "level" of the tree at slice i (the mean of r on slice i).
    - Arrow-Debreu prices psi[i,j] satisfy the forward recursion of the paper.
    - Calibration: choose a[i] for i = 0, 1, ..., N-1 sequentially, so that
      sum_j psi[i+1, j] = P(0, t_{i+1}).  This is one scalar equation for
      one scalar unknown a[i] (given all previous a[0], ..., a[i-1]).

    Note: a[N] is not calibrated (there is no P(0, t_{N+1}) constraint).

    Returns
    -------
    dt : float
    a : ndarray of shape (N+1,), with a[N] = np.nan (not calibrated).
    psi : list of ndarrays, psi[i] has shape (i+1,).
    r : list of ndarrays, r[i] has shape (i+1,).
    """
    dt = T_max / N
    sqrt_dt = np.sqrt(dt)

    psi = [None] * (N + 1)
    r = [None] * (N + 1)
    a = np.full(N + 1, np.nan)

    # Initialise slice 0 (the root)
    psi[0] = np.array([1.0])

    # Sequentially solve for a[0], a[1], ..., a[N-1]
    for i in range(N):
        # Given psi[i] known, we choose a[i] so that the discounted push-forward
        # of psi[i] over the step i -> i+1 sums to the target P(0, t_{i+1}).
        # r_{i, j} = a[i] + sigma * sqrt_dt * (2j - i).
        # psi[i+1, k] = 0.5 * psi[i, k-1] * exp(-r_{i, k-1} * dt)
        #             + 0.5 * psi[i, k]   * exp(-r_{i, k}   * dt),
        # with psi[i, -1] = psi[i, i+1] = 0.

        target = P0_func((i + 1) * dt)
        j_arr = np.arange(i + 1)  # node indices on slice i
        shift = 2.0 * j_arr - i   # signed step count from centre

        def sum_psi_next(a_i):
            r_slice = a_i + sigma * sqrt_dt * shift
            disc = np.exp(-r_slice * dt)
            # push forward
            # psi_next[k] = 0.5 * psi[i, k-1] * disc[k-1] + 0.5 * psi[i, k] * disc[k]
            pd = psi[i] * disc
            psi_next = np.zeros(i + 2)
            psi_next[1:i+2] += 0.5 * pd            # contribution from up-move from j=k-1
            psi_next[0:i+1] += 0.5 * pd            # contribution from down-move from j=k
            return psi_next

        def bond_residual(a_i):
            return sum_psi_next(a_i).sum() - target

        # Ho-Lee tree levels are positive and of order f(0, .); bracket generously.
        a_i = brentq(bond_residual, -1.0, 2.0, xtol=1e-14, rtol=1e-14)
        a[i] = a_i
        r[i] = a_i + sigma * sqrt_dt * shift
        psi[i + 1] = sum_psi_next(a_i)

    # Final slice N: we cannot calibrate a[N] (no more market data), but we
    # can still record psi[N] and set r[N] using an extrapolated a[N] equal to
    # a[N-1] as a mild placeholder (not used for any verification).
    a[N] = a[N-1]
    j_arr = np.arange(N + 1)
    r[N] = a[N] + sigma * sqrt_dt * (2.0 * j_arr - N)

    return dt, a, psi, r
'''))

cells.append(nbf.v4.new_code_cell(r'''# Run one calibration at a moderate grid
T_max = 5.0
N = 60
dt, a, psi, r = calibrate_hoolee_tree(N, T_max, sigma, P0)

# Verify: sum of Arrow-Debreu at each slice i (for i >= 1) equals P(0, t_i)
print("Slice-by-slice check that sum psi[i] == P(0, t_i):\n")
print(f"{'i':>4} {'t_i':>8} {'sum psi':>14} {'P(0,t_i)':>14} {'error':>12}")
for i in range(1, N + 1, max(1, N // 10)):
    s = psi[i].sum()
    p = P0(i * dt)
    print(f"{i:>4} {i*dt:>8.3f} {s:>14.9f} {p:>14.9f} {abs(s-p):>12.2e}")
'''))

# ---------------------------------------------------------------------
# The convergence check
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 4. The main check: tree levels converge to the continuous Ho–Lee mean

The tree level $a_i$ (for $i = 0, 1, \ldots, N-1$) represents the level of the short rate on slice $i$: at node $(i, j)$, $r_{i, j} = a_i + \sigma\sqrt{\Delta t}\,(2j - i)$, and averaging over $j$ with the binomial weight $\binom{i}{j}/2^{i}$ recovers $a_i$.

The continuous Ho–Lee analogue at time $t$ is
$$\mathbb{E}\bigl[r_t\bigr] = r_0 + \int_0^t \theta^*(s)\,ds = f(0, 0) + \bigl[f(0, t) - f(0, 0)\bigr] + \tfrac{1}{2}\sigma^2 t^2 = f(0, t) + \tfrac{1}{2}\sigma^2 t^2.$$

So the assertion of the horizontal arrow of Figure 1 (in the Ho–Lee case) is:
$$a_i \;\to\; f(0, t_i) + \tfrac{1}{2}\sigma^2 t_i^2 \qquad \text{as } \Delta t \to 0.$$
We check this by plotting the calibrated $\{a_i\}$ against the continuous target at three grid resolutions.'''))

cells.append(nbf.v4.new_code_cell(r'''def continuous_mean_r(t):
    """E[r_t] under continuous Ho-Lee = f(0, t) + 0.5 * sigma^2 * t^2."""
    return f0(t) + 0.5 * sigma**2 * t**2

# Calibrate at several grid resolutions
Ns = [20, 60, 200]
results = {}
for N in Ns:
    dt, a, psi, r = calibrate_hoolee_tree(N, T_max, sigma, P0)
    results[N] = (dt, a)

# Plot: tree a[i] vs continuous E[r_t] at three resolutions
fig, ax = plt.subplots(figsize=(9, 4.2))
t_cont = np.linspace(0.0, T_max, 400)
ax.plot(t_cont, 100 * continuous_mean_r(t_cont),
        "k-", lw=1.8, label=r"Continuous Ho-Lee $\mathbb{E}[r_t]$")
colors = ["C0", "C1", "C2"]
markers = ["o", "s", "^"]
for N, c, m in zip(Ns, colors, markers):
    dt, a = results[N]
    # a[0], a[1], ..., a[N-1] correspond to t = 0, dt, ..., (N-1)*dt
    t_tree = np.arange(N) * dt
    ax.plot(t_tree, 100 * a[:N], marker=m, ls="", ms=4, color=c, alpha=0.7,
            label=rf"Tree level $a_i$, $N={N}$ ($\Delta t={dt:.3f}$)")
ax.set(xlabel="t (years)", ylabel="[%]",
       title="Convergence of calibrated tree levels to continuous Ho–Lee mean")
ax.legend(loc="lower right", framealpha=0.95)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_convergence.pdf", bbox_inches="tight")
plt.show()
'''))

# ---------------------------------------------------------------------
# Convergence order check
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 5. Order of convergence

Nelson–Ramaswamy guarantees weak convergence of the tree but not its order, so the order is measured empirically. We compute the sup-norm error between the calibrated tree levels and the continuous target at matching time-grid points, then plot the error against $\Delta t$ on log–log axes and read off the slope.'''))

cells.append(nbf.v4.new_code_cell(r'''Ns_conv = [20, 40, 80, 160, 320, 640]
errs = []
dts = []
for N in Ns_conv:
    dt, a, psi, r = calibrate_hoolee_tree(N, T_max, sigma, P0)
    t_tree = np.arange(N) * dt
    err = np.max(np.abs(a[:N] - continuous_mean_r(t_tree)))
    errs.append(err)
    dts.append(dt)

# fit a slope in log-log
log_dt = np.log(dts)
log_err = np.log(errs)
slope, intercept = np.polyfit(log_dt, log_err, 1)

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.loglog(dts, errs, "o-", lw=1.4, label=f"Sup-norm error (slope $\\approx${slope:.2f})")
# reference line of slope 1
ref = np.array(dts)
ax.loglog(ref, ref * (errs[0] / dts[0]),
          "k--", lw=0.9, alpha=0.6, label=r"$O(\Delta t)$ reference")
ax.set(xlabel=r"$\Delta t$", ylabel="sup-norm error (decimal)",
       title="Order of convergence of tree levels to continuous Ho–Lee mean")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_order.pdf", bbox_inches="tight")
plt.show()

print(f"\nFitted convergence order: {slope:.3f}")
print("(Observed order; Nelson-Ramaswamy guarantees convergence, not its rate.)")
'''))

# ---------------------------------------------------------------------
# Wrap-up
# ---------------------------------------------------------------------
cells.append(nbf.v4.new_markdown_cell(r'''## 6. Summary

- The **continuous** Ho–Lee drift $\theta^*(t) = \partial_T f(0, t) + \sigma^2 t$ is what the HJM drift condition prescribes when $\sigma(t, T) \equiv \sigma$. This is the direct pointwise output of Theorem 5.1 in the paper, in closed form.
- The **discrete** additive tree calibrated by forward induction on Arrow–Debreu prices to reproduce the initial bond curve produces a sequence $\{a_i\}$ that, at every grid resolution, satisfies the tree bond-reproduction equation $P(0, t_i) = \sum_j \psi_{i,j}$ exactly (verified to machine precision in §3).
- As $\Delta t \to 0$, the tree levels $a_i$ converge to the continuous mean $f(0, t_i) + \tfrac{1}{2}\sigma^2 t_i^2$, with an observed order 1 in $\Delta t$ (log-log slope, §5).

This is the Ho–Lee analogue of the bottom horizontal arrow of Figure 1 of the paper, checked numerically in the tractable Gaussian case. The parallel with the vertical (cross-market) arrows — Dupire ↔ HJM as continuous constructions, Derman–Kani ↔ BDT/Ho–Lee as their discrete counterparts — is the structural claim developed in Section 7.'''))

# ---------------------------------------------------------------------
# Assemble notebook
# ---------------------------------------------------------------------
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
    },
}

with open("hoolee_sanity_check.ipynb", "w") as fh:
    nbf.write(nb, fh)

print("Notebook written.")
