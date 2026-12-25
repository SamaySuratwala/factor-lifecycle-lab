"""Strict JSON (allow_nan=False), XSS-escaped HTML report, and publication-grade figures."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "font.size": 9.2,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def write_strict_json(path: Path, payload: dict) -> None:
    """Rejects NaN/Infinity strictly (eliminating v2's invalid JSON ledger defect)."""
    text = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def save_figures(eq_curves: pd.DataFrame, scorecard: pd.DataFrame, mc_df: pd.DataFrame, out_dir: Path) -> None:
    # 1) Real after-tax equity curves (log scale, anchored $100k)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    highlight = ["Equal Weight (1/N)", "MVO (Black-Litterman)", "ERC Risk Parity", "Bench: VOO", "Bench: VT", "Bench: AVGV"]
    colors = {
        "Equal Weight (1/N)": "#1f4e79",
        "MVO (Black-Litterman)": "#d97706",
        "ERC Risk Parity": "#059669",
        "Bench: VOO": "#dc2626",
        "Bench: VT": "#64748b",
        "Bench: AVGV": "#7c3aed",
    }
    for col in highlight:
        if col in eq_curves.columns:
            ax.plot(eq_curves.index, eq_curves[col] / 1000.0, lw=1.45, color=colors.get(col), label=col)
    ax.set_yscale("log")
    ax.set_ylabel("After-Tax Real Wealth ($k, log scale)")
    ax.set_title("Matched-Unit After-Tax Real Growth of $100k (Identical Calendar, TC, & IRS HIFO + Wash-Sale)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_after_tax_real_growth.png")
    plt.close(fig)

    # 2) OOS Real Sharpe with 80% Matched Circular Block-Bootstrap CI
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    sc = scorecard.reset_index(drop=True)
    y = np.arange(len(sc))
    lo = sc["real_sharpe"] - sc["sr_ci80_lo"]
    hi = sc["sr_ci80_hi"] - sc["real_sharpe"]
    bar_colors = ["#7c3aed" if s.startswith("Bench:") else "#1f4e79" for s in sc["strategy"]]
    ax.barh(y, sc["real_sharpe"], xerr=[np.maximum(0.0, lo), np.maximum(0.0, hi)], color=bar_colors, alpha=0.88, ecolor="#334155")
    ax.set_yticks(y)
    ax.set_yticklabels(sc["strategy"], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(float(sc.loc[sc["strategy"] == "Equal Weight (1/N)", "real_sharpe"].iloc[0]), color="#dc2626", ls="--", lw=1.0, label="Equal Weight (1/N)")
    ax.set_xlabel("After-Tax Real Sharpe Ratio (with 80% Block-Bootstrap CI)")
    ax.set_title("Brutal OOS Comparison: Convex Optimizers vs. Identically Taxed 1/N, VOO, VT & AVGV")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_sharpe_ci_comparison.png")
    plt.close(fig)

    # 3) Lifecycle DCA Median & P10-P90 across tilt haircuts (0.5x, 0.75x, 1.0x)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, scale in zip(axes, sorted(mc_df["tilt_scale"].unique())):
        sub = mc_df[mc_df["tilt_scale"] == scale].sort_values("p50_median_real_usd")
        y_pos = np.arange(len(sub))
        med = sub["p50_median_real_usd"] / 1e6
        err_lo = (sub["p50_median_real_usd"] - sub["p10_real_usd"]) / 1e6
        err_hi = (sub["p90_real_usd"] - sub["p50_median_real_usd"]) / 1e6
        ax.barh(y_pos, med, xerr=[err_lo, err_hi], color="#0f766e", alpha=0.85, ecolor="#334155")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["portfolio"], fontsize=8)
        ax.set_title(f"Tilt Haircut: {scale:.2f}× Exposure")
        ax.set_xlabel("35Y Real Terminal Wealth ($M, P10–P90)")
    fig.suptitle(r"15,000-Path CRN Block-Bootstrap 35-Year Real-Dollar DCA (\$25k + \$2k/mo Real)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_lifecycle_dca_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def write_escaped_html_report(
    out_path: Path,
    summary: dict,
    scorecard: pd.DataFrame,
    mc_df: pd.DataFrame,
) -> None:
    """XSS-safe HTML report escaping EVERY dynamic string via html.escape()."""
    def _tbl(df: pd.DataFrame) -> str:
        hdr = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
        rows_html = []
        for _, row in df.iterrows():
            cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row.tolist())
            rows_html.append(f"<tr>{cells}</tr>")
        return f"<table><thead><tr>{hdr}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"

    title = html.escape("Factor-Lifecycle Lab — Institutional Audit Report")
    subtitle = html.escape(
        f"Data: {summary['data_span']} | TRUE DM ex-US Corr vs US = {summary['us_dm_mkt_corr']:.4f} (<0.85 guard) | "
        f"OOS: {summary['backtest']['oos_start']} to {summary['backtest']['oos_end']} ({summary['backtest']['n_oos_months']} mos)"
    )
    body = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1180px;margin:28px auto;padding:0 18px;color:#111827;background:#f8fafc}}
h1,h2{{color:#0f172a}}table{{border-collapse:collapse;width:100%;margin:14px 0;background:#fff;font-size:12.5px}}
th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}
th{{background:#1e293b;color:#f8fafc}}.note{{background:#fef3c7;border-left:4px solid #d97706;padding:10px 14px;margin:14px 0}}
img{{max-width:100%;border:1px solid #e2e8f0;margin:10px 0}}
</style></head><body>
<h1>{title}</h1><p>{subtitle}</p>
<div class="note"><strong>Honest Benchmark Standard:</strong> All equity sleeves use TRUE Ken French regional 5F+MOM portfolios (<code>Developed_ex_US</code>, zero US contamination, zero <code>EEMV</code> hack) net of 2026 issuer expense ratios, deflated by FRED CPI (exact Fisher formula), and taxed under identical IRS calendar-day HIFO + &plusmn;30-day wash-sale rules.</div>
<h2>1. Walk-Forward After-Tax Real Performance</h2>{_tbl(scorecard)}
<img src="fig_after_tax_real_growth.png" alt="After-tax real growth">
<img src="fig_sharpe_ci_comparison.png" alt="Sharpe CI comparison">
<h2>2. 35-Year Real-Dollar Lifecycle DCA Sensitivity (15,000 CRN Block-Bootstrap Paths)</h2>{_tbl(mc_df)}
<img src="fig_lifecycle_dca_sensitivity.png" alt="Lifecycle DCA sensitivity">
</body></html>"""
    out_path.write_text(body, encoding="utf-8")
