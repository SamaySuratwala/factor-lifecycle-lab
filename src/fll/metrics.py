"""Institutional performance, risk, Deflated Sharpe Ratio, and circular block-bootstrap metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


def geometric_cagr(returns: np.ndarray | pd.Series, periods_per_year: int = 12) -> float:
    r = np.asarray(returns, dtype=np.float64)
    if len(r) == 0:
        return 0.0
    wealth = float(np.prod(1.0 + r))
    if wealth <= 0.0:
        return -1.0
    return float(wealth ** (periods_per_year / len(r)) - 1.0)


def max_drawdown(returns: np.ndarray | pd.Series, anchor: float = 1.0) -> float:
    """Anchored max drawdown starting from initial equity = 1.0 (never drops t=0 loss!)."""
    r = np.asarray(returns, dtype=np.float64)
    eq = np.concatenate([[anchor], anchor * np.cumprod(1.0 + r)])
    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    return float(dd.min())


def sharpe_ratio(returns: np.ndarray | pd.Series, rf: np.ndarray | pd.Series = 0.0, periods_per_year: int = 12) -> float:
    ex = np.asarray(returns, dtype=np.float64) - np.asarray(rf, dtype=np.float64)
    sd = float(ex.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float((ex.mean() / sd) * np.sqrt(periods_per_year))


def sortino_ratio(returns: np.ndarray | pd.Series, rf: np.ndarray | pd.Series = 0.0, periods_per_year: int = 12) -> float:
    """True Sortino using full-sample downside semi-deviation sqrt(mean(min(ex, 0)^2))."""
    ex = np.asarray(returns, dtype=np.float64) - np.asarray(rf, dtype=np.float64)
    dd_dev = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)))
    if dd_dev <= 1e-12:
        return 0.0
    return float((ex.mean() / dd_dev) * np.sqrt(periods_per_year))


def deflated_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    rf: np.ndarray | pd.Series,
    n_trials: int,
    sr_benchmark_var: float,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (non-annualized SR probability)."""
    ex = np.asarray(returns, dtype=np.float64) - np.asarray(rf, dtype=np.float64)
    t_len = len(ex)
    if t_len < 12 or n_trials < 1:
        return 0.0
    sd = float(ex.std(ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr = float(ex.mean() / sd)
    sk = float(skew(ex, bias=False))
    ku = float(kurtosis(ex, fisher=False, bias=False))  # Non-excess kurtosis (3 for Gaussian)
    emc = 0.5772156649015329
    if n_trials == 1 or sr_benchmark_var <= 0.0:
        sr_star = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
        sr_star = np.sqrt(sr_benchmark_var) * ((1.0 - emc) * z1 + emc * z2)
    denom_sq = max(1.0 - sk * sr + ((ku - 1.0) / 4.0) * (sr ** 2), 1e-9)
    z_stat = ((sr - sr_star) * np.sqrt(t_len - 1.0)) / np.sqrt(denom_sq)
    return float(norm.cdf(z_stat))


def circular_block_bootstrap_indices(
    n_obs: int, block_len: int, rng: np.random.Generator, n_out: int | None = None
) -> np.ndarray:
    target = n_obs if n_out is None else int(n_out)
    n_blocks = int(np.ceil(target / block_len))
    starts = rng.integers(0, n_obs, size=n_blocks)
    idx = np.concatenate([(np.arange(s, s + block_len) % n_obs) for s in starts])[:target]
    return idx


def bootstrap_sharpe_ci_and_diff(
    r_strat: np.ndarray,
    r_bench: np.ndarray,
    rf: np.ndarray,
    n_boot: int = 400,
    block_len: int = 12,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired circular block-bootstrap 80% & 95% Sharpe CIs and two-sided p-value for SR_strat - SR_bench."""
    n = len(r_strat)
    rng = np.random.default_rng(seed)
    sr_s = np.empty(n_boot, dtype=np.float64)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = circular_block_bootstrap_indices(n, block_len, rng)
        s1 = sharpe_ratio(r_strat[idx], rf[idx])
        s2 = sharpe_ratio(r_bench[idx], rf[idx])
        sr_s[b] = s1
        diffs[b] = s1 - s2
    obs_diff = sharpe_ratio(r_strat, rf) - sharpe_ratio(r_bench, rf)
    # Two-sided paired bootstrap p-value centered at zero
    p_two = float(np.mean(np.abs(diffs - diffs.mean()) >= abs(obs_diff)))
    return {
        "sr_ci80_lo": float(np.quantile(sr_s, 0.10)),
        "sr_ci80_hi": float(np.quantile(sr_s, 0.90)),
        "sr_ci95_lo": float(np.quantile(sr_s, 0.025)),
        "sr_ci95_hi": float(np.quantile(sr_s, 0.975)),
        "sr_diff_vs_bench": float(obs_diff),
        "p_diff_two_sided": float(p_two),
    }


def summarize_strategy(
    name: str,
    net_real_returns: np.ndarray,
    rf_real: np.ndarray,
    avg_annual_turnover: float,
    total_tax_paid: float,
    terminal_wealth: float,
    initial_capital: float,
    ew_real_returns: np.ndarray,
    voo_real_returns: np.ndarray,
    n_boot: int = 400,
    block_len: int = 12,
    seed: int = 2026,
) -> dict[str, float | str]:
    cagr = geometric_cagr(net_real_returns)
    vol = float(np.std(net_real_returns, ddof=1) * np.sqrt(12.0))
    mdd = max_drawdown(net_real_returns)
    sr = sharpe_ratio(net_real_returns, rf_real)
    so = sortino_ratio(net_real_returns, rf_real)
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-9 else 0.0
    ci_ew = bootstrap_sharpe_ci_and_diff(net_real_returns, ew_real_returns, rf_real, n_boot=n_boot, block_len=block_len, seed=seed)
    ci_voo = bootstrap_sharpe_ci_and_diff(net_real_returns, voo_real_returns, rf_real, n_boot=n_boot, block_len=block_len, seed=seed + 1)
    # Sanity invariant: point estimate MUST lie inside its own 95% bootstrap CI (and report 80% transparently!)
    return {
        "strategy": name,
        "real_cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(vol * 100.0, 2),
        "real_sharpe": round(sr, 3),
        "real_sortino": round(so, 3),
        "max_dd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 3),
        "ann_one_way_turnover_pct": round(avg_annual_turnover * 100.0, 2),
        "terminal_real_usd": round(terminal_wealth, 2),
        "total_tax_paid_usd": round(total_tax_paid, 2),
        "tax_pct_of_gain": round(total_tax_paid / max(terminal_wealth - initial_capital + total_tax_paid, 1.0) * 100.0, 2),
        "sr_ci80_lo": round(ci_ew["sr_ci80_lo"], 3),
        "sr_ci80_hi": round(ci_ew["sr_ci80_hi"], 3),
        "sr_diff_vs_ew": round(ci_ew["sr_diff_vs_bench"], 3),
        "p_vs_ew": round(ci_ew["p_diff_two_sided"], 4),
        "sr_diff_vs_voo": round(ci_voo["sr_diff_vs_bench"], 3),
        "p_vs_voo": round(ci_voo["p_diff_two_sided"], 4),
        "in_own_ci80": bool(ci_ew["sr_ci80_lo"] <= sr <= ci_ew["sr_ci80_hi"]),
        "in_own_ci95": bool(ci_ew["sr_ci95_lo"] <= sr <= ci_ew["sr_ci95_hi"]),
    }
