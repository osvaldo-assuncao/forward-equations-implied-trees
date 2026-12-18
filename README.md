# Forward Equations and Implied Trees — companion code

Companion code for the paper *Forward Equations and Implied Trees: A Unified No-Arbitrage View of Dupire and HJM* (O. P. I. Cançado Assunção). It reproduces every number, table and figure of Section 8 (the Ho–Lee sanity check on a synthetic curve and on the 30-June-2025 BRL DI curve).

## Contents

```
.
├── data/
│   └── di1_settlement_2025-06-30.csv   # B3 DI1 settlement rates, 30-June-2025 (39 contracts)
├── notebooks/
│   ├── hoolee_sanity_check.ipynb       # Synthetic curve: §8.1–8.3, Figs 2–3
│   ├── hoolee_empirical_di.ipynb       # BRL DI curve: §8.4, Figs 4–5
│   ├── build_nb.py                     # Source of hoolee_sanity_check.ipynb
│   └── build_nb_empirical.py           # Source of hoolee_empirical_di.ipynb
├── scripts/
│   └── table3_sensitivity.py           # Table 3 (all three rows)
├── figures/                            # Written by the notebooks
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

The notebooks are committed already executed, so outputs can be read without running anything. The `build_nb*.py` files are the source of truth: running them regenerates the (unexecuted) notebooks.

## Map from the paper to the code

| Paper | Produced by |
|---|---|
| Fig. 2 (tree levels vs. Ho–Lee mean, synthetic curve) | `hoolee_sanity_check.ipynb`, §4 → `figures/fig_convergence.pdf` |
| Fig. 3 (order of convergence, synthetic curve; slope 0.98) | `hoolee_sanity_check.ipynb`, §5 → `figures/fig_order.pdf` |
| §8.4 Nelson–Siegel fit (β₀=12.08%, β₁=1.64%, β₂=3.56%, λ=3.30; 30 bps sup, 17 bps RMSE) | `hoolee_empirical_di.ipynb`, §2 |
| Fig. 4 (tree levels vs. Ho–Lee mean, BRL DI) | `hoolee_empirical_di.ipynb`, §4 → `figures/fig_di_convergence.pdf` |
| §8.4 convergence slopes (0.72 all, 0.95 fine) | `hoolee_empirical_di.ipynb`, §5 → `figures/fig_di_order.pdf` |
| Fig. 5 and the 0.32 bps / 0.06 bps interpolation error | `hoolee_empirical_di.ipynb`, §6 → `figures/fig_di_residuals.pdf` |
| Table 3 (all three rows and slopes) | `scripts/table3_sensitivity.py` |

`fig_market.pdf` and `fig_di_curve.pdf` are auxiliary plots of the input curves and do not appear in the paper.

## Running

```sh
pip install -r requirements.txt

cd notebooks
python build_nb.py && python build_nb_empirical.py          # optional: regenerate from source
jupyter nbconvert --to notebook --execute --inplace hoolee_sanity_check.ipynb
jupyter nbconvert --to notebook --execute --inplace hoolee_empirical_di.ipynb
cd ..

python scripts/table3_sensitivity.py                         # prints Table 3, including LaTeX rows
```

Run the notebooks from inside `notebooks/` (they use relative paths to `../data` and `../figures`). Everything runs in a few seconds except the N = 3200 ladder in the empirical notebook (under a minute).

## Data

`data/di1_settlement_2025-06-30.csv` holds the daily settlement (*ajuste*) rates of the 39 DI1 futures listed on B3 on 30-June-2025, as published by B3 S.A. – Brasil, Bolsa, Balcão and retrieved with the [`pyield`](https://pypi.org/project/pyield/) package. Columns: reference date, contract code, maturity date, business days to maturity (`dias_uteis`), settlement rate (`taxa_ajuste`, decimal).

Conventions, as in §8.4 of the paper: DI1 rates are annual exponential rates on a 252-business-day basis, so the discount factor is P = (1 + r)^(−du/252), the time axis is T = du/252, and the continuously compounded zero rate is z = ln(1 + r).

The empirical notebook reads this snapshot by default, so results do not depend on the `pyield` API. To use another reference date, install `pyield`, set `USE_PYIELD = True` and change `REFERENCE_DATE` in the first code cell.

## Notes on Table 3

- The sup-norm errors do not depend on the level β₀: a constant shift of the forward curve shifts both the tree levels and the continuous mean by the same amount.
- *Inverted / humped*: Nelson–Siegel with β₁ = +5%, β₂ = −6%, λ = 1.5 yr⁻¹.
- *Flat low-rate*: flat curve (β₁ = β₂ = 0). This row is driven by the discretisation of the Ho–Lee convexity term σ²t²/2, and is unchanged at the printed precision for any level and for small slopes (|β₁| up to about 0.1% with λ = 1).
- The script solves each forward-induction step in closed form; this is the exact root of the bond-reproduction equation that the notebooks solve with `brentq`, and gives identical results.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT (see `LICENSE`). The DI1 settlement data are public market data published by B3.
