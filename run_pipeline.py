"""End-to-end reproducible runner for Factor-Lifecycle Lab (unified Avantis + Lexus-Tahara engine)."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fll.backtest import run_lifecycle_dca_mc, run_walk_forward_backtest
from fll.config import EXPENSE_RATIOS, OUT_DIR, BacktestConfig, TaxConfig
from fll.data import build_sleeve_returns, load_factor_data
from fll.report import save_figures, write_escaped_html_report, write_strict_json


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bt_cfg = BacktestConfig()
    tax_cfg = TaxConfig()

    data = load_factor_data()
    # Base 1.0x sleeves for matched-unit walk-forward backtest
    nom_assets, _real_assets, nom_bench, _real_bench = build_sleeve_returns(data, tilt_scale=1.0)
    scorecard, bt_meta, eq_curves = run_walk_forward_backtest(
        nom_assets=nom_assets,
        nom_bench=nom_bench,
        infl=data["inflation"],
        rf_real=data["rf_real"],
        rf_nom=data["rf_nominal"],
        cfg=bt_cfg,
        tax_cfg=tax_cfg,
    )
    scorecard.to_csv(OUT_DIR / "oos_scorecard.csv", index=False)
    eq_curves.to_csv(OUT_DIR / "oos_real_equity_curves.csv")

    # Sensitivity stress test across 0.5x, 0.75x, and 1.0x non-market factor-tilt haircuts
    real_assets_scales = {}
    real_bench_scales = {}
    for sc in (0.50, 0.75, 1.00):
        _, ra, _, rb = build_sleeve_returns(data, tilt_scale=sc)
        real_assets_scales[sc] = ra
        real_bench_scales[sc] = rb
    mc_df = run_lifecycle_dca_mc(real_assets_scales, real_bench_scales, bt_cfg)
    mc_df.to_csv(OUT_DIR / "lifecycle_dca_mc.csv", index=False)

    # Also evaluate HIFO vs FIFO & 0.5x tilt robustness quick check
    tax_fifo = TaxConfig(lot_method="FIFO")
    sc_fifo, _, _ = run_walk_forward_backtest(
        nom_assets, nom_bench, data["inflation"], data["rf_real"], data["rf_nominal"], bt_cfg, tax_fifo
    )
    fifo_tax_ew = float(sc_fifo.loc[sc_fifo["strategy"] == "Equal Weight (1/N)", "total_tax_paid_usd"].iloc[0])
    hifo_tax_ew = float(scorecard.loc[scorecard["strategy"] == "Equal Weight (1/N)", "total_tax_paid_usd"].iloc[0])

    # Verify how many optimizers actually beat 1/N honestly on OOS Real Sharpe!
    ew_sr = float(bt_meta["ew_real_sharpe"])
    opts_only = scorecard[~scorecard["strategy"].str.startswith("Bench:") & (scorecard["strategy"] != "Equal Weight (1/N)")]
    n_beat_ew = int((opts_only["real_sharpe"] > ew_sr).sum())
    n_sig_beat_ew = int(((opts_only["real_sharpe"] > ew_sr) & (opts_only["p_vs_ew"] < 0.05)).sum())

    save_figures(eq_curves, scorecard, mc_df, OUT_DIR)
    summary = {
        "project": "Factor-Lifecycle Lab",
        "version": "1.0.0",
        "author": "Samay Suratwala",
        "python": platform.python_version(),
        "data_span": f"{data['dates'].min().date()} to {data['dates'].max().date()} ({len(data['dates'])} months)",
        "us_dm_mkt_corr": round(data["us_dm_mkt_corr"], 4),
        "expense_ratios": EXPENSE_RATIOS,
        "manifest": data["manifest"],
        "backtest": bt_meta,
        "hifo_vs_fifo_ew_tax_usd": {"HIFO": round(hifo_tax_ew, 2), "FIFO": round(fifo_tax_ew, 2), "savings": round(fifo_tax_ew - hifo_tax_ew, 2)},
        "honest_verdict": {
            "optimizers_beating_ew_point_estimate": f"{n_beat_ew}/{len(opts_only)}",
            "optimizers_beating_ew_p_lt_005": f"{n_sig_beat_ew}/{len(opts_only)}",
            "top_strategy": str(scorecard.iloc[0]["strategy"]),
            "top_real_sharpe": float(scorecard.iloc[0]["real_sharpe"]),
            "all_point_estimates_in_own_ci95": bool(scorecard["in_own_ci95"].all()),
        },
        "scorecard": scorecard.to_dict(orient="records"),
    }
    write_strict_json(OUT_DIR / "results_summary.json", summary)
    write_escaped_html_report(OUT_DIR / "report.html", summary, scorecard, mc_df)

    print("=== FACTOR-LIFECYCLE LAB COMPLETE ===")
    print(f"Span: {summary['data_span']} | TRUE DM ex-US Corr vs US: {summary['us_dm_mkt_corr']:.4f}")
    print(f"OOS: {bt_meta['oos_start']}..{bt_meta['oos_end']} ({bt_meta['n_oos_months']} mos)")
    print(f"Honest Verdict: {n_beat_ew}/{len(opts_only)} beat 1/N point est | {n_sig_beat_ew}/{len(opts_only)} beat 1/N at p<0.05")
    print(f"All point estimates inside own 95% CI: {summary['honest_verdict']['all_point_estimates_in_own_ci95']}")
    print(f"HIFO vs FIFO EW tax paid: ${hifo_tax_ew:,.0f} vs ${fifo_tax_ew:,.0f} (savings ${fifo_tax_ew - hifo_tax_ew:,.0f})")
    print(scorecard[["strategy", "real_cagr_pct", "ann_vol_pct", "real_sharpe", "max_dd_pct", "ann_one_way_turnover_pct", "dsr_prob", "p_vs_ew"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
