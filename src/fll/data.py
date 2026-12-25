"""Zero-leakage Ken French regional 5F+MOM & FRED loader with SHA-256 provenance manifest."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from fll.config import (
    ASSET_NAMES,
    AVGV_SLEEVE_WEIGHTS,
    DATA_RAW,
    EXPENSE_RATIOS,
    SLEEVE_FACTOR_SPECS,
    VT_REGION_WEIGHTS,
)

FACTOR_COLS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ken_french_monthly_zip(zip_path: Path, expected_cols: tuple[str, ...]) -> pd.DataFrame:
    """Parse monthly block strictly (stopping before annual summary table) and convert % -> decimal."""
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = zf.namelist()[0]
        raw_text = zf.read(csv_name).decode("latin1")

    lines = raw_text.splitlines()
    hdr_idx = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") and any(c in stripped for c in expected_cols):
            hdr_idx = idx
            break
    if hdr_idx is None:
        raise ValueError(f"Could not locate monthly header in {zip_path.name}")

    header = lines[hdr_idx]
    monthly_lines = [header]
    for line in lines[hdr_idx + 1 :]:
        s = line.strip()
        if not s:
            if len(monthly_lines) > 1:
                break
            continue
        first_tok = s.split(",", 1)[0].strip()
        if len(first_tok) == 6 and first_tok.isdigit():
            monthly_lines.append(line)
        elif len(monthly_lines) > 1:
            break

    df = pd.read_csv(io.StringIO("\n".join(monthly_lines)))
    df = df.rename(columns={df.columns[0]: "ym"})
    df.columns = [str(c).strip() for c in df.columns]
    if "WML" in df.columns and "MOM" not in df.columns:
        df = df.rename(columns={"WML": "MOM"})
    if "Mom" in df.columns and "MOM" not in df.columns:
        df = df.rename(columns={"Mom": "MOM"})
    df["ym"] = df["ym"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["ym"], format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.drop(columns=["ym"]).set_index("date")
    for c in df.columns:
        vals = pd.to_numeric(df[c], errors="coerce")
        vals = vals.mask(vals <= -99.9, np.nan)
        df[c] = vals / 100.0
    return df.sort_index()


def load_fred_monthly(csv_path: Path, value_col: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    vals = pd.to_numeric(df[value_col], errors="coerce")
    s = pd.Series(vals.to_numpy(dtype=float), index=df[date_col], name=value_col).dropna()
    return s.resample("ME").last().sort_index()


def load_factor_data(data_dir: Path = DATA_RAW) -> dict:
    """Load US, TRUE Developed ex-US, and EM 5F+MOM series plus FRED CPI & T-bills with hard integrity guards."""
    files = {
        "us_5f": data_dir / "F-F_Research_Data_5_Factors_2x3_CSV.zip",
        "us_mom": data_dir / "F-F_Momentum_Factor_CSV.zip",
        "dm_5f": data_dir / "Developed_ex_US_5_Factors_CSV.zip",
        "dm_mom": data_dir / "Developed_ex_US_Mom_Factor_CSV.zip",
        "em_5f": data_dir / "Emerging_5_Factors_CSV.zip",
        "em_mom": data_dir / "Emerging_Mom_Factor_CSV.zip",
        "cpi": data_dir / "fred_cpiaucsl.csv",
        "tb3ms": data_dir / "fred_tb3ms.csv",
    }
    manifest = {k: {"file": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size} for k, p in files.items()}

    us = parse_ken_french_monthly_zip(files["us_5f"], ("Mkt-RF", "SMB", "HML", "RMW", "CMA")).join(
        parse_ken_french_monthly_zip(files["us_mom"], ("Mom", "MOM")), how="inner"
    )
    dm = parse_ken_french_monthly_zip(files["dm_5f"], ("Mkt-RF", "SMB", "HML", "RMW", "CMA")).join(
        parse_ken_french_monthly_zip(files["dm_mom"], ("WML", "MOM")), how="inner"
    )
    em = parse_ken_french_monthly_zip(files["em_5f"], ("Mkt-RF", "SMB", "HML", "RMW", "CMA")).join(
        parse_ken_french_monthly_zip(files["em_mom"], ("WML", "MOM")), how="inner"
    )

    # Common complete panel across ALL 3 regions (drops EM pre-1992 missing RMW/CMA cleanly).
    cols = [*FACTOR_COLS, "RF"]
    idx = us.dropna(subset=cols).index.intersection(dm.dropna(subset=cols).index).intersection(em.dropna(subset=cols).index)
    us, dm, em = us.loc[idx, cols], dm.loc[idx, cols], em.loc[idx, cols]

    # CRITICAL INTEGRITY GUARD: verify DM is TRUE Developed ex-US (NOT Developed-incl-US where rho > 0.92!).
    us_dm_corr = float(us["Mkt-RF"].corr(dm["Mkt-RF"]))
    if us_dm_corr >= 0.85:
        raise RuntimeError(
            f"INTEGRITY FAILURE: Corr(US Mkt-RF, DM Mkt-RF) = {us_dm_corr:.4f} >= 0.85 — "
            "likely wrong Developed_5_Factors (includes US) instead of Developed_ex_US!"
        )

    cpi = load_fred_monthly(files["cpi"], "CPIAUCSL")
    infl = cpi.pct_change(fill_method=None).reindex(idx)
    if infl.isna().any():
        infl = infl.ffill()
    if infl.isna().any():
        raise ValueError("Missing leading CPI observation for exact Fisher deflation")

    rf_nom = us["RF"].astype(float)
    # Exact Fisher deflation: NEVER double-subtract inflation from excess returns!
    rf_real = (1.0 + rf_nom) / (1.0 + infl) - 1.0

    regions = {"US": us, "DM": dm, "EM": em}
    return {
        "regions": regions,
        "rf_nominal": rf_nom,
        "inflation": infl,
        "rf_real": rf_real,
        "us_dm_mkt_corr": us_dm_corr,
        "dates": idx,
        "manifest": manifest,
    }


def build_sleeve_returns(
    data: dict,
    tilt_scale: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct nominal and Fisher-deflated REAL monthly total returns for 7 sleeves + standalone benchmarks.

    tilt_scale in (0, 1] haircuts non-market factor exposures (SMB, HML, RMW, CMA, MOM) while keeping Mkt-RF intact,
    enabling brutal sensitivity stress testing against optimistic factor loadings.
    """
    regions = data["regions"]
    rf_nom = data["rf_nominal"]
    infl = data["inflation"]

    nom_cols: dict[str, pd.Series] = {}
    for ticker in ASSET_NAMES:
        reg_name, loadings = SLEEVE_FACTOR_SPECS[ticker]
        reg_df = regions[reg_name]
        excess = loadings["Mkt-RF"] * reg_df["Mkt-RF"]
        for f in ("SMB", "HML", "RMW", "CMA", "MOM"):
            excess = excess + (tilt_scale * loadings[f]) * reg_df[f]
        nom_ret = rf_nom + excess - (EXPENSE_RATIOS[ticker] / 12.0)
        nom_cols[ticker] = nom_ret

    nom_assets = pd.DataFrame(nom_cols, index=data["dates"])
    real_assets = (1.0 + nom_assets).div(1.0 + infl, axis=0) - 1.0

    # Standalone benchmarks (NEVER included inside optimizer investable matrix!)
    vt_nom = (
        rf_nom
        + VT_REGION_WEIGHTS["US"] * regions["US"]["Mkt-RF"]
        + VT_REGION_WEIGHTS["DM"] * regions["DM"]["Mkt-RF"]
        + VT_REGION_WEIGHTS["EM"] * regions["EM"]["Mkt-RF"]
        - (EXPENSE_RATIOS["VT"] / 12.0)
    )
    # AVGV gross-of-ER sleeves blended at Q1-2026 weights minus AVGV's own 0.26% ER (zero double fee!).
    avgv_gross = pd.Series(0.0, index=data["dates"])
    for tk, wt in AVGV_SLEEVE_WEIGHTS.items():
        gross_tk = nom_assets[tk] + (EXPENSE_RATIOS[tk] / 12.0)
        avgv_gross = avgv_gross + wt * gross_tk
    avgv_nom = avgv_gross - (EXPENSE_RATIOS["AVGV"] / 12.0)

    nom_bench = pd.DataFrame({"VOO": nom_assets["VOO"], "VT": vt_nom, "AVGV": avgv_nom}, index=data["dates"])
    real_bench = (1.0 + nom_bench).div(1.0 + infl, axis=0) - 1.0
    return nom_assets, real_assets, nom_bench, real_bench
