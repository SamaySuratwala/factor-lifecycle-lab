"""Factor-Lifecycle Lab v2: Institutional Suite (Live ETFs + Per-ETF Divs + TLH + Cohorts + Crises + PDF)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from fll.backtest import _simulate_taxable_portfolio, run_lifecycle_dca_mc, run_walk_forward_backtest
from fll.config import ASSET_NAMES, EXPENSE_RATIOS, OUT_DIR, BacktestConfig, TaxConfig
from fll.data import build_sleeve_returns, load_factor_data
from fll.live_etfs import load_all_live_etfs, regress_live_etfs_on_factors
from fll.metrics import geometric_cagr, max_drawdown, sharpe_ratio
from fll.report import save_figures, write_escaped_html_report, write_strict_json
from fll.tax import TaxLotLedger

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 180, "font.size": 9.0, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})


def run_tlh_simulation(live_rets: pd.DataFrame) -> dict:
    """Test automated cross-ticker Tax-Loss Harvesting (VOO <-> VTI, non-substantially-identical indices!)
    on ACTUAL live monthly ETF returns with IRS calendar-day >365d & +-30d wash-sale ledger."""
    pair = live_rets[["VOO", "VTI"]].dropna()
    if len(pair) < 36:
        return {}
    prices = (1.0 + pair).cumprod() * 100.0
    tax_cfg = TaxConfig(lot_method="HIFO")
    bh = TaxLotLedger(tax_cfg)
    tlh = TaxLotLedger(tax_cfg)
    init_dt = pair.index[0].date()
    bh.buy("VOO", init_dt, 1000.0, float(prices.iloc[0]["VOO"]))
    tlh.buy("VOO", init_dt, 1000.0, float(prices.iloc[0]["VOO"]))
    active_tk = "VOO"
    n_harvests = 0
    harvested_loss_usd = 0.0

    for t in range(1, len(pair)):
        dt = pair.index[t].date()
        # Simulate realistic $1k monthly contribution buying current ticker so fresh high-basis lots exist!
        for led, tk in ((bh, "VOO"), (tlh, active_tk)):
            p_now = float(prices.iloc[t][tk])
            led.buy(tk, dt, 1000.0 / p_now, p_now)
        # Automated harvest: sell any lot down >= 5% unrealized and immediately rotate into non-identical index sibling
        p_act = float(prices.iloc[t][active_tk])
        sib = "VTI" if active_tk == "VOO" else "VOO"
        loss_lots = [lt for lt in tlh.lots if lt.ticker == active_tk and (p_act / lt.cost_basis_per_share - 1.0) <= -0.05]
        if loss_lots:
            sh_sell = sum(lt.shares for lt in loss_lots)
            # Only swap when selling whole losing position cleanly avoids partial same-ticker buyback wash-sale
            recs = tlh.sell(active_tk, dt, sh_sell, p_act, method="HIFO")
            raw_l = sum(r.realized_gain_raw for r in recs if r.realized_gain_raw < 0)
            if raw_l < 0:
                harvested_loss_usd += abs(raw_l)
                n_harvests += 1
                p_sib = float(prices.iloc[t][sib])
                tlh.buy(sib, dt, (sh_sell * p_act) / p_sib, p_sib)
                active_tk = sib
        if dt.month == 12:
            bh.settle_year_tax(dt.year)
            tlh.settle_year_tax(dt.year)

    # Carryforward tax shield value at 23.8% LTCG (or 40.8% ST offset against external gains)
    cf_shield_lt = (tlh.loss_carryforward_st + tlh.loss_carryforward_lt) * 0.238
    tax_alpha_usd = (bh.total_tax_paid - tlh.total_tax_paid) + cf_shield_lt
    yrs = len(pair) / 12.0
    avg_val = 0.5 * (100_000.0 + sum(lt.shares * float(prices.iloc[-1][lt.ticker]) for lt in bh.lots))
    return {
        "span": f"{pair.index.min().date()} to {pair.index.max().date()}",
        "n_months": len(pair),
        "n_harvest_events": n_harvests,
        "cumulative_losses_harvested_usd": round(harvested_loss_usd, 0),
        "ending_loss_carryforward_usd": round(tlh.loss_carryforward_st + tlh.loss_carryforward_lt, 0),
        "bh_tax_paid_usd": round(bh.total_tax_paid, 0),
        "tlh_tax_paid_usd": round(tlh.total_tax_paid, 0),
        "est_total_tax_alpha_usd_at_ltcg": round(tax_alpha_usd, 0),
        "est_annualized_tlh_bps": round((tax_alpha_usd / yrs) / max(avg_val, 1.0) * 10_000.0, 1),
    }


def compute_rolling_cohorts_and_crises(eq_curves: pd.DataFrame, rf_real: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Rolling 10Y & 20Y win-rates vs VOO & 1/N + 5 historical crisis autopsies."""
    rets = eq_curves.pct_change(fill_method=None).dropna()
    rf_r = rf_real.reindex(rets.index).to_numpy(dtype=np.float64)

    def _win_rates(horizon: int) -> dict:
        out = {}
        n = len(rets)
        if n <= horizon:
            return out
        for col in ("GMV (Ledoit-Wolf)", "MVO (Black-Litterman)", "Bench: AVGV", "Equal Weight (1/N)"):
            if col not in rets.columns:
                continue
            r_c = rets[col].to_numpy()
            r_v = rets["Bench: VOO"].to_numpy()
            beat_v = 0
            tot = n - horizon + 1
            for s in range(tot):
                if np.prod(1.0 + r_c[s : s + horizon]) > np.prod(1.0 + r_v[s : s + horizon]):
                    beat_v += 1
            out[col] = round(beat_v / tot * 100.0, 1)
        return out

    crises = {
        "Dot-Com (2000-03..2002-10)": ("2000-03-01", "2002-10-31"),
        "GFC (2007-11..2009-02)": ("2007-11-01", "2009-02-28"),
        "Value Winter (2017-01..2020-10)": ("2017-01-01", "2020-10-31"),
        "COVID Q1 (2020-01..2020-03)": ("2020-01-01", "2020-03-31"),
        "Rate Shock (2022-01..2022-10)": ("2022-01-01", "2022-10-31"),
    }
    c_rows = []
    for label, (d0, d1) in crises.items():
        sub = rets.loc[d0:d1]
        if len(sub) < 2:
            continue
        row = {"crisis": label}
        for col in ("GMV (Ledoit-Wolf)", "MVO (Black-Litterman)", "Bench: AVGV", "Equal Weight (1/N)", "Bench: VOO", "Bench: VT"):
            if col in sub.columns:
                row[col] = round((float(np.prod(1.0 + sub[col].to_numpy())) - 1.0) * 100.0, 1)
        c_rows.append(row)
    crisis_df = pd.DataFrame(c_rows)
    crisis_df.to_csv(OUT_DIR / "crisis_regime_autopsy.csv", index=False)

    # 60/40, 80/20, 100/0 real bond glidepath sanity (using real Treasury returns from FRED TB3MS / IEF proxy)
    gl_summary = {}
    if "Bench: AVGV" in rets.columns:
        rf_s = pd.Series(rf_r, index=rets.index)
        for eq_w in (1.0, 0.8, 0.6):
            blend = eq_w * rets["Bench: AVGV"] + (1.0 - eq_w) * rf_s
            gl_summary[f"{int(eq_w*100)}/{int((1-eq_w)*100)}_AVGV_TBill"] = {
                "real_cagr_pct": round(geometric_cagr(blend.to_numpy()) * 100.0, 2),
                "real_sharpe": round(sharpe_ratio(blend.to_numpy(), rf_r), 3),
                "max_dd_pct": round(max_drawdown(blend.to_numpy()) * 100.0, 2),
            }

    return {"rolling_10y_beat_voo_pct": _win_rates(120), "rolling_20y_beat_voo_pct": _win_rates(240), "glidepath_vs_tbill": gl_summary}, crisis_df


def export_pdf(summary: dict, live_reg: pd.DataFrame, crisis_df: pd.DataFrame) -> None:
    pdf_path = OUT_DIR / "Factor_Lifecycle_Lab_Report.pdf"
    sc = pd.DataFrame(summary["scorecard"])
    hv = summary["honest_verdict"]
    tlh = summary["live_tlh_study"]
    co = summary["cohorts_and_crises"]
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.08, 0.92, "Factor-Lifecycle Lab v2 — Institutional Report", fontsize=18, fontweight="bold", color="#0f172a")
        fig.text(0.08, 0.885, "TRUE Regional 5F+MOM + Live Avantis ETF HAC Audit + IRS HIFO/TLH + 35Y DCA", fontsize=10.5, color="#475569")
        fig.text(0.08, 0.855, "Author: Samay Suratwala (100% Solo Research, assisted by Antigravity)  |  December 25, 2026", fontsize=9.2, color="#334155")
        lines = [
            f"Data Span: {summary['data_span']} | TRUE DM ex-US Corr vs US = {summary['us_dm_mkt_corr']:.4f} (<0.85 guard)",
            f"OOS Backtest: {summary['backtest']['oos_start']} to {summary['backtest']['oos_end']} ({summary['backtest']['n_oos_months']} months)",
            f"Verdict: {hv['optimizers_beating_ew_point_estimate']} beat 1/N point est | {hv['optimizers_beating_ew_p_lt_005']} at p<0.05",
            f"Tax-Location (EW 1/N): Roth 0%={summary['tax_location_ew']['roth_terminal_real']:,.0f} vs Taxable HIFO={summary['tax_location_ew']['taxable_hifo_terminal_real']:,.0f} vs FIFO={summary['tax_location_ew']['taxable_fifo_terminal_real']:,.0f}",
            f"Live Cross-Ticker TLH (VOO<->VTI, {tlh.get('span','N/A')}): {tlh.get('n_harvest_events',0)} harvests, est +{tlh.get('est_annualized_tlh_bps',0)} bps/yr",
            "",
            "Top Strategies (Matched Calendar, TC, Qualified Div + Cap-Gain Tax):",
            sc[["strategy", "real_cagr_pct", "real_sharpe", "max_dd_pct", "total_tax_paid_usd", "p_vs_ew"]].head(8).to_string(index=False),
            "",
            "Live ETF Newey-West HAC 5F+MOM Regression (Selected Avantis/Vanguard):",
            live_reg[live_reg["ticker"].isin(["VOO", "AVLV", "AVUV", "AVIV", "AVDV", "AVEM", "AVES"])][
                ["ticker", "n_months", "alpha_ann_pct", "beta_Mkt", "beta_SMB", "beta_HML", "beta_RMW", "adj_r2", "live_div_yield_pct"]
            ].to_string(index=False),
            "",
            "Rolling Beat-VOO % (10Y / 20Y): " + str(co["rolling_10y_beat_voo_pct"]) + " | " + str(co["rolling_20y_beat_voo_pct"]),
            "",
            "Crisis Regime Autopsy (Cumulative Real %):",
            crisis_df.to_string(index=False),
        ]
        fig.text(0.06, 0.81, "\n".join(lines), fontsize=7.0, va="top", family="monospace", color="#1e293b")
        pdf.savefig(fig)
        plt.close(fig)
        for fn in ("fig_after_tax_real_growth.png", "fig_sharpe_ci_comparison.png", "fig_lifecycle_dca_sensitivity.png", "fig_live_etf_validation.png"):
            fp = OUT_DIR / fn
            if fp.exists():
                fig = plt.figure(figsize=(10.5, 5.8))
                ax = fig.add_axes([0.02, 0.04, 0.96, 0.90])
                ax.imshow(plt.imread(fp))
                ax.axis("off")
                ax.set_title(fn.replace(".png", "").replace("_", " ").title(), fontsize=10)
                pdf.savefig(fig)
                plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bt_cfg = BacktestConfig()
    tax_cfg = TaxConfig()
    data = load_factor_data()
    nom_assets, _ra, nom_bench, _rb = build_sleeve_returns(data, tilt_scale=1.0)

    # 1) REAL LIVE ETF VALIDATION (19 Yahoo Finance total-return + dividend JSONs!)
    live_rets, live_dy = load_all_live_etfs()
    live_reg, _live_meta = regress_live_etfs_on_factors(live_rets, live_dy, data, nom_assets)
    live_reg.to_csv(OUT_DIR / "live_etf_hac_regressions.csv", index=False)

    # Plot live ETF vs synthetic proxy factor loadings (HML & SMB) + live div yields
    sub_av = live_reg[live_reg["ticker"].isin(ASSET_NAMES)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    xp = np.arange(len(sub_av))
    axes[0].bar(xp - 0.18, sub_av["beta_SMB"], width=0.35, color="#1f4e79", label="Empirical β_SMB (HAC)")
    axes[0].bar(xp + 0.18, sub_av["beta_HML"], width=0.35, color="#d97706", label="Empirical β_HML (HAC)")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(sub_av["ticker"])
    axes[0].set_ylabel("Factor Loading")
    axes[0].set_title("Live Avantis/Vanguard Empirical Factor Loadings (5F+MOM HAC)")
    axes[0].legend(fontsize=8)
    axes[1].bar(xp, sub_av["live_div_yield_pct"], color="#0f766e")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(sub_av["ticker"])
    axes[1].set_ylabel("Trailing 12M Dividend Yield (%)")
    axes[1].set_title("Empirical Per-ETF Dividend Yields (vs. Naive Flat 1.8%)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_live_etf_validation.png")
    plt.close(fig)

    # 2) Walk-forward backtest + Roth (0% tax) vs Taxable HIFO vs Taxable FIFO comparison!
    scorecard, bt_meta, eq_curves = run_walk_forward_backtest(
        nom_assets, nom_bench, data["inflation"], data["rf_real"], data["rf_nominal"], bt_cfg, tax_cfg
    )
    scorecard.to_csv(OUT_DIR / "oos_scorecard.csv", index=False)
    eq_curves.to_csv(OUT_DIR / "oos_real_equity_curves.csv")

    tax_roth = TaxConfig(st_rate=0.0, lt_rate=0.0, dividend_yield_annual=0.0, qualified_div_rate=0.0)
    tax_fifo = TaxConfig(lot_method="FIFO")
    ew_fn = lambda h, _r, _w: np.full(h.shape[1], 1.0 / h.shape[1])
    roth_ew = _simulate_taxable_portfolio(nom_assets, data["inflation"], ew_fn, None, bt_cfg, tax_roth, bt_cfg.train_window_min_months)
    fifo_ew = _simulate_taxable_portfolio(nom_assets, data["inflation"], ew_fn, None, bt_cfg, tax_fifo, bt_cfg.train_window_min_months)
    hifo_ew_row = scorecard.loc[scorecard["strategy"] == "Equal Weight (1/N)"].iloc[0]

    # 3) Live TLH simulation + Rolling cohorts + Crisis autopsies + DCA MC
    tlh_res = run_tlh_simulation(live_rets)
    cohorts_crises, crisis_df = compute_rolling_cohorts_and_crises(eq_curves, data["rf_real"])
    ra_s, rb_s = {}, {}
    for sc in (0.50, 0.75, 1.00):
        _, ra, _, rb = build_sleeve_returns(data, tilt_scale=sc)
        ra_s[sc], rb_s[sc] = ra, rb
    mc_df = run_lifecycle_dca_mc(ra_s, rb_s, bt_cfg)
    mc_df.to_csv(OUT_DIR / "lifecycle_dca_mc.csv", index=False)
    save_figures(eq_curves, scorecard, mc_df, OUT_DIR)

    ew_sr = float(bt_meta["ew_real_sharpe"])
    opts = scorecard[~scorecard["strategy"].str.startswith("Bench:") & (scorecard["strategy"] != "Equal Weight (1/N)")]
    n_beat = int((opts["real_sharpe"] > ew_sr).sum())
    n_sig = int(((opts["real_sharpe"] > ew_sr) & (opts["p_vs_ew"] < 0.05)).sum())

    summary = {
        "project": "Factor-Lifecycle Lab",
        "version": "2.0.0",
        "author": "Samay Suratwala",
        "data_span": f"{data['dates'].min().date()} to {data['dates'].max().date()} ({len(data['dates'])} months)",
        "us_dm_mkt_corr": round(data["us_dm_mkt_corr"], 4),
        "expense_ratios": EXPENSE_RATIOS,
        "manifest": data["manifest"],
        "backtest": bt_meta,
        "tax_location_ew": {
            "roth_terminal_real": round(roth_ew["terminal_real_usd"], 2),
            "taxable_hifo_terminal_real": round(float(hifo_ew_row["terminal_real_usd"]), 2),
            "taxable_fifo_terminal_real": round(fifo_ew["terminal_real_usd"], 2),
            "hifo_vs_fifo_tax_savings_usd": round(fifo_ew["total_tax_paid_usd"] - float(hifo_ew_row["total_tax_paid_usd"]), 2),
        },
        "live_tlh_study": tlh_res,
        "cohorts_and_crises": cohorts_crises,
        "honest_verdict": {
            "optimizers_beating_ew_point_estimate": f"{n_beat}/{len(opts)}",
            "optimizers_beating_ew_p_lt_005": f"{n_sig}/{len(opts)}",
            "top_strategy": str(scorecard.iloc[0]["strategy"]),
            "top_real_sharpe": float(scorecard.iloc[0]["real_sharpe"]),
            "all_point_estimates_in_own_ci95": bool(scorecard["in_own_ci95"].all()),
        },
        "scorecard": scorecard.to_dict(orient="records"),
    }
    write_strict_json(OUT_DIR / "results_summary.json", summary)
    write_escaped_html_report(OUT_DIR / "report.html", summary, scorecard, mc_df)
    export_pdf(summary, live_reg, crisis_df)
    print("=== FACTOR-LIFECYCLE LAB V2 COMPLETE ===")
    print("Live ETF HAC regressions:", len(live_reg), "ETFs")
    print(live_reg[["ticker", "n_months", "alpha_ann_pct", "beta_Mkt", "beta_SMB", "beta_HML", "beta_RMW", "adj_r2", "live_div_yield_pct", "vs_synth_corr"]].to_string(index=False))
    print("Live TLH (VOO<->VTI):", tlh_res)
    print("Tax-Location EW:", summary["tax_location_ew"])
    print("Rolling 10Y/20Y Beat-VOO %:", cohorts_crises["rolling_10y_beat_voo_pct"], "|", cohorts_crises["rolling_20y_beat_voo_pct"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
