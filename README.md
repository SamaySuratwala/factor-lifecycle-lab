# Factor-Lifecycle Lab v2

**Unified Global Factor Portfolio, Live Avantis ETF HAC Validator, Convex Optimizer, IRS Tax-Lot/TLH & 35-Year Lifecycle Engine**

* **Author:** Samay Suratwala *(100% solo personal research, assisted by Antigravity)*
* **Supersedes:** `Avantis-Fact-Sheets-2026` (all 4 sub-systems) and `Lexus-Tahara` optimizers (`v1–v4`).

---

## Executive Verdict (Brutal Statistical Honesty)

1. **`5 / 7` convex optimizers beat Equal Weight (`1/N`) on point estimate over `29.3` yrs OOS (`1997-07`–`2026-10`), but `0 / 7` beat `1/N` at `p < 0.05`** (paired circular block-bootstrap). All point estimates sit cleanly inside their own 95% CI.
2. **Factor Premia Require a 20Y+ Horizon (Rolling Cohort Truth):** Against `VOO`, `AVGV` wins only **`43.1%`** of rolling 10-year windows (`1/N 42.2%`, `MVO-BL 42.2%`, `GMV 39.7%`), jumping to **`70.5%`** over rolling 20-year windows (`1/N 69.6%`, `MVO-BL 69.6%`, `GMV 67.0%`).
3. **Tax Location & Lot Selection Dominate Active Tweaking:** On `$100k` initial (`1/N`), **Roth `0%` = `$1,075,594`**, **Taxable `HIFO` = `$887,871`**, **Taxable `FIFO` = `$806,423`** (`HIFO` saves **`$46,512`** in taxes vs `FIFO`). Buy-and-hold `AVGV` (`0.26%` ER, `$0` cap-gain tax) hits **`$1,109,893`** (`8.55%` CAGR, `0.644` Sharpe, `$78,338` div tax), rivaling `GMV` (`8.50%`, `0.675`, `$127,226` total tax) and `CVaR-95` (`8.51%`, `0.670`, `$187,208` total tax).
4. **Live Avantis/Vanguard Empirical HAC Audit (`14` ETFs via Yahoo Total-Return + Dividends):** Validates synthetic Ken French regional proxies (`Corr = 0.9968` `VOO`, `0.8888` `AVUV`, `0.8881` `AVEM`, `0.8650` `AVDV`, `0.7977` `AVIV`, `0.7901` `AVES`), and proves real dividend yields span **`1.56%` (`AVUV`) to `3.55%` (`AVES`)** — exposing why naive flat `1.8%` assumptions under-tax international value! Real `AVES` also loads far heavier on `SMB` (`0.624`) and negatively on `RMW` (`-0.240`).
5. **Automated Live Cross-Ticker TLH (`VOO ↔ VTI`, `2010–2026`, `194` mos):** Executed **`29`** automated `>= 5%` harvest swaps, harvesting **`$8,447`** in losses (`$4,113` ending carryforward, est. **`$979`** tax shield at 23.8% LTCG, `+0.8 bps/yr` in a mostly secular bull market — honestly modest vs marketing claims).

---

## Live ETF Empirical Newey-West HAC 5F+MOM Regressions

| Ticker | Region | Months | Ann α (%) | `β_Mkt` | `β_SMB` | `β_HML` | `β_RMW` | Adj `R²` | Live Div Yield | Corr vs Synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VOO` | US | `192` | `-0.08` | `0.987` | `-0.116` | `0.020` | `0.057` | `0.9961` | `1.77%` | `0.9968` |
| `VTI` | US | `303` | `-0.24` | `0.999` | `0.005` | `0.017` | `0.028` | `0.9978` | `1.72%` | — |
| `AVLV` | US | `61` | `+2.12` | `0.918` | `0.082` | `0.123` | `0.003` | `0.6712` | `1.60%` | `0.8142` |
| `AVUV` | US | `85` | `+0.94` | `1.133` | `0.689` | `0.557` | `0.132` | `0.7940` | `1.56%` | `0.8888` |
| `IJS` | US | `314` | `-1.23` | `0.986` | `0.894` | `0.333` | `0.136` | `0.9717` | `1.39%` | — |
| `AVIV` | DM ex-US | `61` | `+0.93` | `0.805` | `-0.529` | `0.594` | `0.026` | `0.6489` | `2.92%` | `0.7977` |
| `AVDV` | DM ex-US | `85` | `+0.95` | `1.074` | `0.407` | `0.751` | `0.395` | `0.7859` | `3.02%` | `0.8650` |
| `EFA` | DM ex-US | `301` | `-1.21` | `1.022` | `-0.275` | `-0.028` | `0.090` | `0.9795` | `2.76%` | — |
| `AVEM` | EM | `85` | `+3.43` | `0.992` | `0.392` | `0.091` | `-0.162` | `0.7920` | `2.65%` | `0.8881` |
| `AVES` | EM | `61` | `+3.45` | `0.900` | `0.624` | `0.178` | `-0.240` | `0.7079` | `3.55%` | `0.7901` |
| `EEM` | EM | `281` | `-0.79` | `0.997` | `-0.352` | `-0.085` | `0.056` | `0.9487` | `1.97%` | — |

---

## Artifacts & Reproducibility

* **Multi-Page Vector PDF Report:** `output/Factor_Lifecycle_Lab_Report.pdf`
* **XSS-Safe HTML Report:** `output/report.html`
* **Key CSVs:** `oos_scorecard.csv`, `live_etf_hac_regressions.csv`, `crisis_regime_autopsy.csv`, `lifecycle_dca_mc.csv`
* **Key Figures:** `fig_after_tax_real_growth.png`, `fig_sharpe_ci_comparison.png`, `fig_lifecycle_dca_sensitivity.png`, `fig_live_etf_validation.png`
* **Run:**
  ```bash
  pip install -r requirements.txt pytest ruff statsmodels
  ruff check .
  pytest -v
  python -u run_v2_institutional.py
  ```
*Raw data: 8 public Ken French/FRED files (`SHA-256` manifest inside `output/results_summary.json`) + 19 Yahoo Finance monthly total-return/dividend JSONs under `data/etfs/` (`.gitignore` note: Yahoo JSONs can be regenerated or kept locally; zero licensed WRDS/AQR data).*

**License:** MIT — see [LICENSE](LICENSE).
