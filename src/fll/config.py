"""Single-source-of-truth configuration for Factor-Lifecycle Lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
OUT_DIR = ROOT / "output"

# Global equity sleeve universe (zero double-counting: AVGV & VT are standalone benchmarks ONLY).
ASSET_NAMES: tuple[str, ...] = ("VOO", "AVLV", "AVUV", "AVIV", "AVDV", "AVEM", "AVES")

# Documented 2026 issuer expense ratios (annual decimals).
EXPENSE_RATIOS: dict[str, float] = {
    "VOO": 0.0003,
    "AVLV": 0.0015,
    "AVUV": 0.0025,
    "AVIV": 0.0025,
    "AVDV": 0.0036,
    "AVEM": 0.0033,
    "AVES": 0.0036,
    "VT": 0.0007,
    "AVGV": 0.0026,
}

# Realistic one-way institutional ETF transaction costs (bid-ask half-spread + market impact, decimals).
ONE_WAY_TC: dict[str, float] = {
    "VOO": 0.0002,
    "AVLV": 0.0005,
    "AVUV": 0.0008,
    "AVIV": 0.0008,
    "AVDV": 0.0012,
    "AVEM": 0.0012,
    "AVES": 0.0015,
    "VT": 0.0003,
    "AVGV": 0.0008,
}

# Substantially-identical ETF equivalence groups for IRS +-30 calendar-day wash-sale enforcement.
WASH_SALE_GROUPS: dict[str, str] = {
    "VOO": "US_SP500",
    "SPY": "US_SP500",
    "IVV": "US_SP500",
    "SPLG": "US_SP500",
    "VTI": "US_TOTAL_MKT",
    "ITOT": "US_TOTAL_MKT",
    "AVLV": "US_LC_VALUE",
    "AVUV": "US_SC_VALUE",
    "AVIV": "DM_EXUS_LC_VALUE",
    "AVDV": "DM_EXUS_SC_VALUE",
    "AVEM": "EM_CORE",
    "AVES": "EM_VALUE",
    "VT": "GLOBAL_MKT",
    "AVGV": "GLOBAL_VALUE",
}

# Market-cap benchmark weights used ONLY for Black-Litterman equilibrium prior Pi = delta * Sigma * w_mkt
# (approximate MSCI ACWI / VT split: 63% US, 27% DM ex-US, 10% EM).
BL_MARKET_WEIGHTS: dict[str, float] = {
    "VOO": 0.48,
    "AVLV": 0.10,
    "AVUV": 0.05,
    "AVIV": 0.18,
    "AVDV": 0.09,
    "AVEM": 0.07,
    "AVES": 0.03,
}

# Conservative structural factor-tilt loadings relative to true Ken French regional 5F + MOM series.
# Every proxy computes: r_net = RF + sum_f(beta_f * f_region) - ER/12.
# Note: explicitly tested under 0.5x, 0.75x, and 1.0x tilt haircuts in lifecycle sensitivity stress tests!
SLEEVE_FACTOR_SPECS: dict[str, tuple[str, dict[str, float]]] = {
    "VOO": ("US", {"Mkt-RF": 1.00, "SMB": -0.05, "HML": -0.02, "RMW": 0.05, "CMA": 0.00, "MOM": 0.00}),
    "AVLV": ("US", {"Mkt-RF": 0.98, "SMB": -0.08, "HML": 0.35, "RMW": 0.25, "CMA": 0.15, "MOM": 0.05}),
    "AVUV": ("US", {"Mkt-RF": 1.02, "SMB": 0.85, "HML": 0.50, "RMW": 0.30, "CMA": 0.15, "MOM": 0.05}),
    "AVIV": ("DM", {"Mkt-RF": 0.98, "SMB": -0.08, "HML": 0.35, "RMW": 0.25, "CMA": 0.15, "MOM": 0.05}),
    "AVDV": ("DM", {"Mkt-RF": 1.02, "SMB": 0.85, "HML": 0.50, "RMW": 0.30, "CMA": 0.15, "MOM": 0.05}),
    "AVEM": ("EM", {"Mkt-RF": 1.00, "SMB": 0.15, "HML": 0.15, "RMW": 0.10, "CMA": 0.05, "MOM": 0.00}),
    "AVES": ("EM", {"Mkt-RF": 0.98, "SMB": 0.10, "HML": 0.45, "RMW": 0.25, "CMA": 0.15, "MOM": 0.05}),
}

# Standalone benchmark compositions (never mixed into optimizer investable set).
VT_REGION_WEIGHTS = {"US": 0.63, "DM": 0.27, "EM": 0.10}
# Accurate Q1-2026 Avantis All Equity Markets Value (AVGV) target sleeve weights (0% AVEM).
AVGV_SLEEVE_WEIGHTS = {"AVLV": 0.36, "AVUV": 0.24, "AVIV": 0.16, "AVDV": 0.14, "AVES": 0.10}


@dataclass(frozen=True)
class TaxConfig:
    st_rate: float = 0.408  # 37% federal top + 3.8% NIIT
    lt_rate: float = 0.238  # 20% federal LTCG + 3.8% NIIT
    lt_calendar_days: int = 366  # IRS strictly > 365 calendar days
    wash_window_days: int = 30  # IRS +-30 calendar days
    dividend_yield_annual: float = 0.018  # Qualified dividend drag proxy for taxable account comparison
    qualified_div_rate: float = 0.238
    lot_method: str = "HIFO"  # "HIFO" or "FIFO"


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 100_000.0
    train_window_min_months: int = 60
    rebalance_every_months: int = 3  # Quarterly rebalance
    max_weight: float = 0.45  # Prevent single-sleeve corner solutions
    risk_aversion_mvo: float = 3.5
    bl_tau: float = 0.05
    tc_multiplier: float = 1.0
    seed: int = 20261225
    n_bootstrap: int = 400
    bootstrap_block_months: int = 12
    n_mc_paths: int = 15_000
    mc_years: int = 35
    mc_monthly_contrib_real: float = 2_000.0
    mc_initial_real: float = 25_000.0
