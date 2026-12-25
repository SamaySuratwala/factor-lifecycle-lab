"""Matched-unit walk-forward backtester (identical calendar, TC, IRS HIFO/wash-sale) & CRN lifecycle DCA MC."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from fll.config import ASSET_NAMES, ONE_WAY_TC, BacktestConfig, TaxConfig
from fll.estimators import (
    estimate_bayes_stein,
    estimate_black_litterman,
    estimate_ledoit_wolf_cov,
)
from fll.metrics import (
    circular_block_bootstrap_indices,
    deflated_sharpe_ratio,
    sharpe_ratio,
    summarize_strategy,
)
from fll.optimizers import (
    solve_crra_kelly,
    solve_cvar,
    solve_equal_weight,
    solve_erc_risk_parity,
    solve_gmv,
    solve_max_sharpe_charnes_cooper,
    solve_mvo,
)
from fll.tax import TaxLotLedger

WeightFn = Callable[[pd.DataFrame, pd.Series, np.ndarray | None], np.ndarray]


def _simulate_taxable_portfolio(
    nom_prices_df: pd.DataFrame,
    infl_s: pd.Series,
    target_weights_fn: WeightFn | None,
    fixed_ticker: str | None,
    cfg: BacktestConfig,
    tax_cfg: TaxConfig,
    start_idx: int,
) -> dict:
    """Simulate IDENTICALLY taxed, IDENTICALLY costed portfolio from month `start_idx` onward.

    Zero look-ahead: weights at start of month `t` use strictly `[:t]` historical rows (<= t-1)!
    Tracks real-dollar equity deflating cumulative CPI from start_idx.
    """
    tickers = [fixed_ticker] if fixed_ticker is not None else list(nom_prices_df.columns)
    dates = nom_prices_df.index
    # Build nominal total-return price levels (1.0 at index 0)
    rets_full = nom_prices_df[tickers]
    prices = (1.0 + rets_full).cumprod()
    # Adjust for qualified dividend cashflow approximation? Keep price total-return clean, tax div yield annually!
    infl_arr = infl_s.to_numpy(dtype=np.float64)
    cum_cpi = np.ones(len(dates), dtype=np.float64)
    for t in range(start_idx, len(dates)):
        cum_cpi[t] = cum_cpi[t - 1] * (1.0 + infl_arr[t])

    ledger = TaxLotLedger(config=tax_cfg)
    total_div_tax_paid = 0.0
    tc_vec = np.array([ONE_WAY_TC[tk] * cfg.tc_multiplier for tk in tickers], dtype=np.float64)

    # Buy initial portfolio at dates[start_idx - 1] using ONLY info <= start_idx - 1
    init_date = dates[start_idx - 1].date()
    p_init = {tk: float(prices.iloc[start_idx - 1][tk]) for tk in tickers}
    if fixed_ticker is not None:
        w_curr = np.array([1.0], dtype=np.float64)
    else:
        hist_r = rets_full.iloc[:start_idx]
        hist_rf = pd.Series(0.0, index=hist_r.index)
        w_curr = target_weights_fn(hist_r, hist_rf, None)

    for i, tk in enumerate(tickers):
        alloc = cfg.initial_capital * float(w_curr[i]) * (1.0 - tc_vec[i])
        if alloc > 1e-6:
            ledger.buy(tk, init_date, alloc / p_init[tk], p_init[tk])

    cash = 0.0
    prev_real_eq = cfg.initial_capital
    real_rets = []
    nom_rets = []
    turnovers = []
    weight_history = []
    eq_dates = []
    prev_nom_eq = cfg.initial_capital

    for t in range(start_idx, len(dates)):
        dt_pd = dates[t]
        dt = dt_pd.date()
        p_t = {tk: float(prices.iloc[t][tk]) for tk in tickers}
        pos = ledger.positions()
        vals = np.array([pos.get(tk, 0.0) * p_t[tk] for tk in tickers], dtype=np.float64)
        total_nom_eq = float(vals.sum() + cash)
        w_drift = vals / max(total_nom_eq, 1e-12)

        # Qualified dividend tax drag at December close (identical across ALL strategies & benchmarks!)
        if dt.month == 12 and tax_cfg.dividend_yield_annual > 0.0:
            div_tax = total_nom_eq * tax_cfg.dividend_yield_annual * tax_cfg.qualified_div_rate
            total_div_tax_paid += div_tax
            cap_gain_tax = ledger.settle_year_tax(dt.year)
            total_tax_due = div_tax + cap_gain_tax
            if total_tax_due > 0.0:
                # Pay tax pro-rata from cash then liquidation (realistic!)
                from_cash = min(cash, total_tax_due)
                cash -= from_cash
                need = total_tax_due - from_cash
                if need > 1e-6 and vals.sum() > 1e-6:
                    frac = min(1.0, need / vals.sum())
                    for i, tk in enumerate(tickers):
                        sh_sell = pos.get(tk, 0.0) * frac
                        if sh_sell > 1e-9:
                            ledger.sell(tk, dt, sh_sell, p_t[tk])
                            cash += sh_sell * p_t[tk] * (1.0 - tc_vec[i])
                    cash -= min(cash, need)

        # Re-evaluate equity after tax payment
        pos = ledger.positions()
        vals = np.array([pos.get(tk, 0.0) * p_t[tk] for tk in tickers], dtype=np.float64)
        total_nom_eq = float(vals.sum() + cash)
        real_eq = total_nom_eq / cum_cpi[t]

        nom_rets.append(total_nom_eq / max(prev_nom_eq, 1e-12) - 1.0)
        real_rets.append(real_eq / max(prev_real_eq, 1e-12) - 1.0)
        eq_dates.append(dt_pd)
        prev_nom_eq = total_nom_eq
        prev_real_eq = real_eq

        # Quarterly causal rebalance at end of month t for month t+1 (using ONLY [:t+1] data!)
        step_since_start = t - start_idx + 1
        one_way_to = 0.0
        if fixed_ticker is None and (t < len(dates) - 1) and (step_since_start % cfg.rebalance_every_months == 0):
            hist_r = rets_full.iloc[: t + 1]
            hist_rf = pd.Series(0.0, index=hist_r.index)
            w_tgt = target_weights_fn(hist_r, hist_rf, w_drift)
            diff_val = w_tgt * total_nom_eq - vals
            one_way_to = 0.5 * float(np.abs(w_tgt - w_drift).sum())

            # Execute sells first, then buys (realistic self-funding cash ledger!)
            for i, tk in enumerate(tickers):
                if diff_val[i] < -1e-3:
                    sh_sell = min(pos.get(tk, 0.0), abs(diff_val[i]) / p_t[tk])
                    if sh_sell > 1e-9:
                        ledger.sell(tk, dt, sh_sell, p_t[tk])
                        cash += sh_sell * p_t[tk] * (1.0 - tc_vec[i])
            buy_need = float(sum(max(0.0, d) for d in diff_val))
            scale_buy = min(1.0, cash / max(buy_need, 1e-12)) if buy_need > 1e-3 else 0.0
            for i, tk in enumerate(tickers):
                if diff_val[i] > 1e-3:
                    spend = diff_val[i] * scale_buy
                    if spend > 1e-3:
                        cash -= spend
                        net_alloc = spend * (1.0 - tc_vec[i])
                        ledger.buy(tk, dt, net_alloc / p_t[tk], p_t[tk])
            w_curr = w_tgt
        turnovers.append(one_way_to)
        weight_history.append(w_drift if fixed_ticker is None else np.array([1.0]))

    ann_to = float(np.sum(turnovers) * (12.0 / len(turnovers)))
    return {
        "dates": eq_dates,
        "real_returns": np.array(real_rets, dtype=np.float64),
        "nom_returns": np.array(nom_rets, dtype=np.float64),
        "ann_one_way_turnover": ann_to,
        "terminal_real_usd": float(prev_real_eq),
        "total_tax_paid_usd": float(ledger.total_tax_paid + total_div_tax_paid),
        "cap_gain_tax_paid_usd": float(ledger.total_tax_paid),
        "div_tax_paid_usd": float(total_div_tax_paid),
        "disallowed_wash_loss_usd": float(ledger.total_disallowed_wash_loss),
        "latest_weights": {tk: round(float(w), 4) for tk, w in zip(tickers, w_curr)},
        "n_months": len(real_rets),
    }


def make_strategy_registry(
    rf_nom_s: pd.Series,
    cfg: BacktestConfig,
) -> dict[str, WeightFn]:
    tc_arr = np.array([ONE_WAY_TC[tk] * cfg.tc_multiplier for tk in ASSET_NAMES], dtype=np.float64)

    def _rf_mean(hist: pd.DataFrame) -> float:
        return float(rf_nom_s.reindex(hist.index).dropna().mean())

    def _ew(hist: pd.DataFrame, _rf: pd.Series, _wp: np.ndarray | None) -> np.ndarray:
        return solve_equal_weight(hist.shape[1])

    def _gmv(hist: pd.DataFrame, _rf: pd.Series, _wp: np.ndarray | None) -> np.ndarray:
        return solve_gmv(estimate_ledoit_wolf_cov(hist.to_numpy(dtype=np.float64)), max_weight=cfg.max_weight)

    def _erc(hist: pd.DataFrame, _rf: pd.Series, _wp: np.ndarray | None) -> np.ndarray:
        return solve_erc_risk_parity(estimate_ledoit_wolf_cov(hist.to_numpy(dtype=np.float64)), max_weight=cfg.max_weight)

    def _mvo_bl(hist: pd.DataFrame, _rf: pd.Series, wp: np.ndarray | None) -> np.ndarray:
        cov = estimate_ledoit_wolf_cov(hist.to_numpy(dtype=np.float64))
        mu_bl, sig_bl = estimate_black_litterman(
            cov, rf_mean_monthly=_rf_mean(hist), risk_aversion=cfg.risk_aversion_mvo, tau=cfg.bl_tau
        )
        return solve_mvo(mu_bl, sig_bl, risk_aversion=cfg.risk_aversion_mvo, w_prev=wp, tc_one_way=tc_arr, max_weight=cfg.max_weight)

    def _mvo_bs(hist: pd.DataFrame, _rf: pd.Series, wp: np.ndarray | None) -> np.ndarray:
        arr = hist.to_numpy(dtype=np.float64)
        cov = estimate_ledoit_wolf_cov(arr)
        mu_bs, _ = estimate_bayes_stein(arr, cov)
        return solve_mvo(mu_bs, cov, risk_aversion=cfg.risk_aversion_mvo, w_prev=wp, tc_one_way=tc_arr, max_weight=cfg.max_weight)

    def _cvar(hist: pd.DataFrame, _rf: pd.Series, _wp: np.ndarray | None) -> np.ndarray:
        return solve_cvar(hist.to_numpy(dtype=np.float64), alpha=0.95, max_weight=cfg.max_weight)

    def _half_kelly(hist: pd.DataFrame, _rf: pd.Series, _wp: np.ndarray | None) -> np.ndarray:
        return solve_crra_kelly(hist.to_numpy(dtype=np.float64), gamma=2.0, max_weight=cfg.max_weight)

    def _max_sharpe(hist: pd.DataFrame, _rf: pd.Series, _wp: np.ndarray | None) -> np.ndarray:
        arr = hist.to_numpy(dtype=np.float64)
        cov = estimate_ledoit_wolf_cov(arr)
        mu_bs, _ = estimate_bayes_stein(arr, cov)
        return solve_max_sharpe_charnes_cooper(mu_bs, cov, rf_monthly=_rf_mean(hist), max_weight=cfg.max_weight)

    return {
        "Equal Weight (1/N)": _ew,
        "GMV (Ledoit-Wolf)": _gmv,
        "ERC Risk Parity": _erc,
        "MVO (Black-Litterman)": _mvo_bl,
        "MVO (Bayes-Stein)": _mvo_bs,
        "CVaR-95 (RU LP)": _cvar,
        "Half-Kelly (CRRA λ=2)": _half_kelly,
        "Max-Sharpe (BS-LW)": _max_sharpe,
    }


def run_walk_forward_backtest(
    nom_assets: pd.DataFrame,
    nom_bench: pd.DataFrame,
    infl: pd.Series,
    rf_real: pd.Series,
    rf_nom: pd.Series,
    cfg: BacktestConfig,
    tax_cfg: TaxConfig,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Run matched-unit causal walk-forward backtest across 8 optimizers + VOO/VT/AVGV standalone benchmarks."""
    start_idx = cfg.train_window_min_months
    registry = make_strategy_registry(rf_nom, cfg)

    raw_results: dict[str, dict] = {}
    for name, fn in registry.items():
        raw_results[name] = _simulate_taxable_portfolio(
            nom_assets, infl, fn, None, cfg, tax_cfg, start_idx
        )
    # Standalone benchmarks under IDENTICAL calendar, CPI, dividend tax & exit rules
    for b_tk in ("VOO", "VT", "AVGV"):
        raw_results[f"Bench: {b_tk}"] = _simulate_taxable_portfolio(
            nom_bench[[b_tk]], infl, None, b_tk, cfg, tax_cfg, start_idx
        )

    ew_r = raw_results["Equal Weight (1/N)"]["real_returns"]
    voo_r = raw_results["Bench: VOO"]["real_returns"]
    oos_dates = raw_results["Equal Weight (1/N)"]["dates"]
    rf_oos = rf_real.reindex(oos_dates).to_numpy(dtype=np.float64)

    # Monthly Sharpe variance across ALL 8 strategies for Bailey-LdP Deflated Sharpe Ratio
    monthly_srs = []
    for s_name in registry:
        ex = raw_results[s_name]["real_returns"] - rf_oos
        monthly_srs.append(float(ex.mean() / max(ex.std(ddof=1), 1e-12)))
    sr_var = float(np.var(monthly_srs, ddof=1))

    rows = []
    eq_curves = pd.DataFrame(index=oos_dates)
    for name, res in raw_results.items():
        row = summarize_strategy(
            name=name,
            net_real_returns=res["real_returns"],
            rf_real=rf_oos,
            avg_annual_turnover=res["ann_one_way_turnover"],
            total_tax_paid=res["total_tax_paid_usd"],
            terminal_wealth=res["terminal_real_usd"],
            initial_capital=cfg.initial_capital,
            ew_real_returns=ew_r,
            voo_real_returns=voo_r,
            n_boot=cfg.n_bootstrap,
            block_len=cfg.bootstrap_block_months,
            seed=cfg.seed,
        )
        row["dsr_prob"] = round(
            deflated_sharpe_ratio(res["real_returns"], rf_oos, n_trials=len(registry), sr_benchmark_var=sr_var), 4
        )
        row["cap_gain_tax_usd"] = round(res["cap_gain_tax_paid_usd"], 2)
        row["div_tax_usd"] = round(res["div_tax_paid_usd"], 2)
        row["disallowed_wash_usd"] = round(res["disallowed_wash_loss_usd"], 2)
        rows.append(row)
        eq_curves[name] = cfg.initial_capital * np.cumprod(1.0 + res["real_returns"])

    scorecard = pd.DataFrame(rows).sort_values("real_sharpe", ascending=False).reset_index(drop=True)
    # Record live latest weights from the final causal snapshot
    latest_weights = {k: v["latest_weights"] for k, v in raw_results.items() if not k.startswith("Bench:")}
    meta = {
        "oos_start": str(oos_dates[0].date()),
        "oos_end": str(oos_dates[-1].date()),
        "n_oos_months": len(oos_dates),
        "n_strategies_tested": len(registry),
        "sr_var_monthly": round(sr_var, 6),
        "ew_real_sharpe": round(sharpe_ratio(ew_r, rf_oos), 3),
        "voo_real_sharpe": round(sharpe_ratio(voo_r, rf_oos), 3),
        "latest_weights": latest_weights,
    }
    return scorecard, meta, eq_curves


def run_lifecycle_dca_mc(
    real_assets_by_scale: dict[float, pd.DataFrame],
    real_bench_by_scale: dict[float, pd.DataFrame],
    cfg: BacktestConfig,
) -> pd.DataFrame:
    """Fixed-seed CRN circular block-bootstrap 35-year real-dollar DCA Monte Carlo (ZERO iid Gaussian fallacy!).

    Evaluates 100% VOO, 100% VT, 100% AVGV, Equal Weight, and 60/40 US-SCV/DM-SCV tilted portfolios
    across 0.50x, 0.75x, and 1.00x factor-tilt haircuts to expose concentration & factor-premium uncertainty honestly.
    """
    n_months = cfg.mc_years * 12
    # Pre-generate COMMON RANDOM NUMBERS (CRN) block-bootstrap indices ONCE across all portfolios & scales!
    sample_len = len(next(iter(real_assets_by_scale.values())))
    rng = np.random.default_rng(cfg.seed)
    idx_mat = np.empty((cfg.n_mc_paths, n_months), dtype=np.int32)
    for p in range(cfg.n_mc_paths):
        idx_mat[p] = circular_block_bootstrap_indices(sample_len, cfg.bootstrap_block_months, rng, n_out=n_months)

    total_contrib_real = cfg.mc_initial_real + cfg.mc_monthly_contrib_real * n_months
    rows = []

    for scale, r_assets in sorted(real_assets_by_scale.items()):
        r_bench = real_bench_by_scale[scale]
        portfolios: dict[str, np.ndarray] = {
            "100% VOO": r_bench["VOO"].to_numpy(dtype=np.float64),
            "100% VT": r_bench["VT"].to_numpy(dtype=np.float64),
            "100% AVGV": r_bench["AVGV"].to_numpy(dtype=np.float64),
            "Global Factor EW (7)": r_assets.mean(axis=1).to_numpy(dtype=np.float64),
            "50% AVGV / 50% VT": (0.50 * r_bench["AVGV"] + 0.50 * r_bench["VT"]).to_numpy(dtype=np.float64),
            "60% AVUV / 40% AVDV": (0.60 * r_assets["AVUV"] + 0.40 * r_assets["AVDV"]).to_numpy(dtype=np.float64),
        }
        # Vectorized chunked DCA accumulation keeps RAM tiny (<200 MB!)
        chunk = 1500
        for p_name, r_vec in portfolios.items():
            term = np.empty(cfg.n_mc_paths, dtype=np.float64)
            for start in range(0, cfg.n_mc_paths, chunk):
                end = min(start + chunk, cfg.n_mc_paths)
                r_blk = r_vec[idx_mat[start:end]]  # (chunk, n_months)
                w_val = np.full(end - start, cfg.mc_initial_real, dtype=np.float64)
                for m in range(n_months):
                    w_val = (w_val + cfg.mc_monthly_contrib_real) * (1.0 + r_blk[:, m])
                term[start:end] = w_val
            p10, p25, p50, p75, p90 = np.quantile(term, [0.10, 0.25, 0.50, 0.75, 0.90])
            p05 = float(np.quantile(term, 0.05))
            cvar05 = float(term[term <= p05].mean())
            rows.append(
                {
                    "tilt_scale": scale,
                    "portfolio": p_name,
                    "total_contrib_real_usd": round(total_contrib_real, 0),
                    "p10_real_usd": round(float(p10), 0),
                    "p25_real_usd": round(float(p25), 0),
                    "p50_median_real_usd": round(float(p50), 0),
                    "p75_real_usd": round(float(p75), 0),
                    "p90_real_usd": round(float(p90), 0),
                    "cvar05_real_usd": round(cvar05, 0),
                    "prob_below_contrib_pct": round(float(np.mean(term < total_contrib_real) * 100.0), 2),
                }
            )
    return pd.DataFrame(rows)
