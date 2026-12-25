# Factor-Lifecycle Lab

**Unified Global Factor Portfolio, Convex Optimizer, IRS Tax-Lot & 35-Year Real-Dollar Lifecycle Engine**

* **Author:** Samay Suratwala (assisted by Antigravity)
* **Consolidates & Supersedes:** `Avantis-Fact-Sheets-2026` (all 4 sub-systems) and `Lexus-Tahara` optimizers (`v1`–`v4`).

---

## Executive Verdict (Brutal Statistical Honesty)

Across **`29.3` years of strict out-of-sample, matched-unit, after-tax, real-dollar walk-forward testing (`1997-07` to `2026-10`, `352` months)** using TRUE Ken French regional 5F+MOM portfolios (`Developed_ex_US`, zero US contamination):

1. **`5 / 7` convex optimizers beat Equal Weight (`1/N`) on point estimate, but `0 / 7` beat `1/N` at `p < 0.05`** (paired circular block-bootstrap, `block = 12` mos, `B = 400`).
2. **A single buy-and-hold low-cost global value ETF (`AVGV`, `0.26%` ER, `0%` cap-gain tax drag) essentially ties the best active optimizers** (`8.55%` real CAGR, `0.644` Sharpe, `$1,109,893` terminal real wealth, `7.20%` total tax drag) while `CVaR-95` pays `$110,627` in extra capital-gains tax (`15.79%` total drag) for nearly identical wealth (`$1,098,538`).
3. **Every single strategy's point Sharpe lies cleanly inside its own 80% and 95% block-bootstrap CI** (curing the legacy `Lexus-Tahara v4` bug where `16/16` fell outside their own 80% CI).
4. **IRS-accurate `HIFO` vs `FIFO` tax-lot selection saves `$46,512`** on `1/N` (`$104,469` vs `$150,981` total combined cap-gain + qualified dividend tax over `29.3` yrs on `$100k` initial capital).

*(Note on `DSR`: Bailey & López de Prado Deflated Sharpe Ratio is `0.975–0.999` because it tests `H0: SR <= SR*_null` against zero-mean random trials over 29.3 years of positive equity risk premium, NOT superiority over `1/N`. Superiority over `1/N` is tested rigorously by paired circular block-bootstrap `p_vs_ew`.)*

---

## Verified Walk-Forward Results (`1997-07-31` to `2026-10-31`, `$100k` Initial)

All strategies and standalone benchmarks (`VOO`, `VT`, `AVGV`, `1/N`) run on the **identical calendar**, **exact Fisher CPI deflation**, **2026 issuer expense ratios**, **realistic one-way ETF transaction costs (`2–15 bps`)**, **qualified dividend tax (`23.8%`)**, and **IRS calendar-day `>365d` HIFO + `±30d` cross-ticker wash-sale accounting** (`{VOO, SPY, IVV, SPLG}`).

| Strategy | Real CAGR | Ann Vol | Real Sharpe | Sortino | Max DD | 1-Way TO | Terminal Real | Cap-Gain Tax | Div Tax | Total Tax | `p` vs `1/N` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GMV (Ledoit-Wolf)** | **`8.50%`** | **`14.17%`** | **`0.675`** | `0.986` | `-53.22%` | `9.06%` | `$1,095,567` | `$50,720` | `$76,506` | `$127,226` | `0.2075` |
| CVaR-95 (RU LP) | `8.51%` | `14.31%` | `0.670` | `0.985` | `-54.23%` | `13.84%` | `$1,098,538` | `$110,627` | `$76,581` | `$187,208` | `0.2175` |
| MVO (Black-Litterman) | `8.45%` | `14.88%` | `0.647` | `0.942` | `-53.65%` | **`2.78%`** | `$1,081,040` | `$31,301` | `$76,573` | `$107,874` | `0.1100` |
| **Bench: AVGV** | **`8.55%`** | `15.15%` | `0.644` | `0.942` | **`-52.41%`** | `0.00%` | **`$1,109,893`** | **`$0`** | `$78,338` | **`$78,338`** | `0.2775` |
| Max-Sharpe (BS-LW) | `7.90%` | `15.04%` | `0.607` | `0.878` | `-55.17%` | `9.94%` | `$930,865` | `$81,705` | `$71,028` | `$152,733` | `0.7000` |
| ERC Risk Parity | `7.83%` | `15.15%` | `0.600` | `0.872` | `-53.82%` | `6.29%` | `$912,462` | `$40,105` | `$68,204` | `$108,309` | `0.3275` |
| Equal Weight (`1/N`) | `7.73%` | `15.52%` | `0.583` | `0.847` | `-54.49%` | `6.47%` | `$887,871` | `$37,520` | `$66,949` | `$104,469` | `1.0000` |
| MVO (Bayes-Stein) | `7.81%` | `15.93%` | `0.577` | `0.834` | `-57.11%` | `8.55%` | `$908,855` | `$52,797` | `$68,478` | `$121,274` | `0.9475` |
| Half-Kelly (CRRA `λ=2`) | `7.80%` | `16.77%` | `0.556` | `0.815` | `-56.44%` | `18.79%` | `$906,307` | `$78,984` | `$70,863` | `$149,847` | `0.7950` |
| Bench: `VOO` | `6.60%` | `15.56%` | `0.515` | `0.754` | `-53.38%` | `0.00%` | `$651,121` | `$0` | `$45,557` | `$45,557` | `0.5750` |
| Bench: `VT` | `5.45%` | `15.55%` | `0.445` | `0.634` | `-54.12%` | `0.00%` | `$473,860` | `$0` | `$38,195` | `$38,195` | `0.1200` |

---

## 35-Year Real-Dollar Lifecycle DCA Sensitivity (`15,000` CRN Block-Bootstrap Paths)

`$25k` initial + `$2k/mo` real contributions (`$865,000` total real principal contributed). Shows median (`P50`) and `P10–P90` real terminal wealth across factor-tilt haircuts (`0.50×`, `0.75×`, `1.00×` of non-market factor loadings):

| Portfolio | `0.50×` Tilt Median (`P10–P90`) | `0.75×` Tilt Median (`P10–P90`) | `1.00×` Tilt Median (`P10–P90`) |
|---|---|---|---|
| `60% AVUV / 40% AVDV` | `$5.85M` (`$2.34M–$14.46M`) | `$7.38M` (`$2.83M–$19.40M`) | `$9.24M` (`$3.28M–$26.23M`) |
| `100% AVGV` | `$5.58M` (`$2.31M–$13.06M`) | `$6.87M` (`$2.83M–$16.13M`) | `$8.44M` (`$3.40M–$20.44M`) |
| `Global Factor EW (7)` | `$4.89M` (`$1.89M–$12.48M`) | `$5.90M` (`$2.25M–$15.07M`) | `$7.11M` (`$2.70M–$18.28M`) |
| `100% VOO` | `$5.32M` (`$2.12M–$13.13M`) | `$5.35M` (`$2.14M–$13.18M`) | `$5.39M` (`$2.16M–$13.24M`) |
| `100% VT` | `$4.00M` (`$1.61M–$9.75M`) | `$4.00M` (`$1.61M–$9.75M`) | `$4.00M` (`$1.61M–$9.75M`) |

*(Notice the wide `P10–P90` spread and steep `0.50×` sensitivity: equity factor premia are uncertain and require multi-decade patience and strict tax discipline.)*

---

## Key Architectural Guarantees

- **Zero wrong-region data:** Hard CI guard asserts `Corr(US Mkt-RF, DM_ex_US Mkt-RF) < 0.85` (actual: **`0.7968`**).
- **Exact Fisher CPI deflation:** `(1 + r_nom) / (1 + infl) - 1` (zero double-subtraction bug).
- **True Black–Litterman & Jorion Bayes–Stein:** Equilibrium `Π = δ Σ w_mkt` + He-Litterman `Ω`; multivariate empirical-Bayes shrinkage toward GMV mean.
- **True Convex Optimizers (`cvxpy` + `CLARABEL`):** Zero Euclidean simplex projection hacks; unit test verifies `Full Kelly (γ=1) ≠ Half Kelly (γ=2)` and `Max-Sharpe ≠ GMV`.
- **IRS-Accurate Tax Engine:** Calendar-day `>365d` ST/LT boundary, `HIFO`/`FIFO`, cross-ticker `±30d` wash-sale basis adjustment + holding-period tacking.
- **Security & Serialization:** `html.escape()` on every dynamic HTML cell (zero XSS), `json.dumps(..., allow_nan=False)` (strict JSON), zero `pickle`, zero bare `except:`.
- **Limitations:** Sleeves are synthetic Ken French regional 5F+MOM factor-mimicking ETF proxies (zero pre-IPO/survivorship bias, exact 2026 ERs, stressed across `0.50×–1.00×` tilt haircuts), not realized ETF NAVs; Dec 31 tax settlement simplifies the Jan 1–30 forward wash-sale overlap (quarterly rebalances land on month-ends excluding Jan).

---

## Reproducibility

```bash
pip install -r requirements.txt pytest ruff
ruff check .
pytest -v
python -u run_pipeline.py
```

Raw data provenance (SHA-256 checksums recorded in `output/results_summary.json`): Ken French Data Library (`F-F_Research_Data_5_Factors_2x3`, `F-F_Momentum_Factor`, `Developed_ex_US_5_Factors`, `Developed_ex_US_Mom_Factor`, `Emerging_5_Factors`, `Emerging_Mom_Factor`) and FRED (`CPIAUCSL`, `TB3MS`).
