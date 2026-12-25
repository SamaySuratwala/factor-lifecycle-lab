"""Real live ETF total-return, dividend-yield, & Newey-West HAC 5F+MOM regression validator."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fll.config import ROOT, SLEEVE_FACTOR_SPECS

ETF_DIR = ROOT / "data" / "etfs"


def parse_yahoo_monthly_json(path: Path) -> tuple[pd.Series, pd.Series]:
    """Return (monthly_adjclose_total_return, monthly_dividend_cash) aligned to MonthEnd."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    res = raw["chart"]["result"][0]
    ts = res["timestamp"]
    # Filter incomplete current-month bar if duplicated or NaN adjclose
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    cls = res["indicators"]["quote"][0]["close"]
    dates = [pd.Timestamp(datetime.fromtimestamp(t, tz=UTC).date()) for t in ts]
    df = pd.DataFrame({"adj": adj, "cls": cls}, index=dates)
    df = df.dropna(subset=["adj", "cls"])
    # Yahoo puts month-start UTC timestamps for closed bars and last-trade timestamp for active month
    df["me"] = df.index + pd.offsets.MonthEnd(0)
    df = df.sort_index().groupby("me", as_index=True).last()
    rets = df["adj"].pct_change(fill_method=None).dropna()
    rets.name = path.stem

    divs = res.get("events", {}).get("dividends", {})
    div_rows = []
    for d_info in divs.values():
        d_dt = pd.Timestamp(datetime.fromtimestamp(int(d_info["date"]), tz=UTC).date()) + pd.offsets.MonthEnd(0)
        div_rows.append((d_dt, float(d_info["amount"])))
    if div_rows:
        ds = pd.Series([v for _, v in div_rows], index=[d for d, _ in div_rows]).groupby(level=0).sum()
        # Trailing 12M yield = rolling 12M sum of dividends / month-end unadjusted price
        dy = ds.reindex(df.index, fill_value=0.0).rolling(12, min_periods=12).sum() / df["cls"]
    else:
        dy = pd.Series(np.nan, index=df.index)
    dy.name = path.stem
    return rets, dy


def load_all_live_etfs(etf_dir: Path = ETF_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all downloaded Yahoo ETF JSONs into (returns_df, trailing_div_yield_df)."""
    ret_map, dy_map = {}, {}
    for fp in sorted(etf_dir.glob("*.json")):
        r, dy = parse_yahoo_monthly_json(fp)
        ret_map[fp.stem] = r
        dy_map[fp.stem] = dy
    return pd.DataFrame(ret_map).sort_index(), pd.DataFrame(dy_map).sort_index()


def regress_live_etfs_on_factors(
    live_rets: pd.DataFrame,
    live_dy: pd.DataFrame,
    data: dict,
    synth_nom_assets: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Newey-West HAC 5F+MOM regression of ACTUAL Avantis/iShares ETFs on TRUE Ken French regional factors."""
    regions = data["regions"]
    rf = data["rf_nominal"]
    factor_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]

    etf_region_map = {
        "VOO": "US", "VTI": "US", "SCHB": "US", "AVLV": "US", "AVUV": "US", "IJS": "US", "DFSV": "US", "VIOV": "US",
        "AVIV": "DM", "AVDV": "DM", "EFA": "DM",
        "AVEM": "EM", "AVES": "EM", "EEM": "EM",
    }
    rows = []
    emp_betas: dict[str, tuple[str, dict[str, float]]] = {}
    emp_div_yields: dict[str, float] = {}

    for tk, reg_name in etf_region_map.items():
        if tk not in live_rets.columns:
            continue
        reg_df = regions[reg_name]
        joined = pd.concat([live_rets[tk].rename("ret"), rf.rename("rf"), reg_df[factor_cols]], axis=1).dropna()
        if len(joined) < 24:
            continue
        y = joined["ret"] - joined["rf"]
        X = sm.add_constant(joined[factor_cols])
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})

        # Trailing live median dividend yield (clean against special-dist outliers)
        dy_s = live_dy[tk].dropna() if tk in live_dy.columns else pd.Series(dtype=float)
        dy_med = float(dy_s.clip(0.0, 0.08).median()) if len(dy_s) >= 6 else 0.018
        emp_div_yields[tk] = round(dy_med, 4)

        # Compare live ETF vs synthetic Ken French proxy over identical overlap window
        te_ann = None
        corr_synth = None
        diff_ann_bps = None
        if tk in synth_nom_assets.columns:
            ov = pd.concat([live_rets[tk].rename("live"), synth_nom_assets[tk].rename("synth")], axis=1).dropna()
            if len(ov) >= 24:
                diff = ov["live"] - ov["synth"]
                te_ann = round(float(diff.std(ddof=1) * np.sqrt(12.0) * 100.0), 2)
                corr_synth = round(float(ov["live"].corr(ov["synth"])), 4)
                diff_ann_bps = round(float(diff.mean() * 12.0 * 10_000.0), 1)

        row = {
            "ticker": tk,
            "region": reg_name,
            "n_months": len(joined),
            "span": f"{joined.index.min().strftime('%Y-%m')}..{joined.index.max().strftime('%Y-%m')}",
            "alpha_ann_pct": round(float(res.params["const"] * 12.0 * 100.0), 2),
            "alpha_t_hac": round(float(res.tvalues["const"]), 2),
            "beta_Mkt": round(float(res.params["Mkt-RF"]), 3),
            "beta_SMB": round(float(res.params["SMB"]), 3),
            "beta_HML": round(float(res.params["HML"]), 3),
            "beta_RMW": round(float(res.params["RMW"]), 3),
            "beta_CMA": round(float(res.params["CMA"]), 3),
            "beta_MOM": round(float(res.params["MOM"]), 3),
            "adj_r2": round(float(res.rsquared_adj), 4),
            "live_div_yield_pct": round(dy_med * 100.0, 2),
            "vs_synth_corr": corr_synth,
            "vs_synth_TE_pct": te_ann,
            "live_minus_synth_bps_yr": diff_ann_bps,
        }
        rows.append(row)
        if tk in SLEEVE_FACTOR_SPECS:
            emp_betas[tk] = (reg_name, {f: float(res.params[f]) for f in factor_cols})

    df_out = pd.DataFrame(rows)
    return df_out, {"empirical_betas": emp_betas, "empirical_div_yields": emp_div_yields}
