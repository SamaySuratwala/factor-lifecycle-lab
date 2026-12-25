from datetime import date

import numpy as np

from fll.config import ASSET_NAMES, TaxConfig
from fll.data import build_sleeve_returns, load_factor_data
from fll.estimators import estimate_bayes_stein, estimate_black_litterman, estimate_ledoit_wolf_cov
from fll.metrics import deflated_sharpe_ratio, max_drawdown
from fll.optimizers import (
    solve_crra_kelly,
    solve_cvar,
    solve_erc_risk_parity,
    solve_gmv,
    solve_max_sharpe_charnes_cooper,
    solve_mvo,
)
from fll.tax import TaxLotLedger


def test_true_developed_ex_us_and_fisher_deflation() -> None:
    data = load_factor_data()
    assert data["us_dm_mkt_corr"] < 0.85, "DM file must be TRUE Developed ex-US!"
    # Exact Fisher check: (1 + r_real) * (1 + infl) == (1 + r_nom)
    nom_a, real_a, _, _ = build_sleeve_returns(data, tilt_scale=1.0)
    lhs = (1.0 + real_a["VOO"]) * (1.0 + data["inflation"])
    rhs = 1.0 + nom_a["VOO"]
    assert np.allclose(lhs.to_numpy(), rhs.to_numpy(), atol=1e-12)
    assert list(nom_a.columns) == list(ASSET_NAMES)


def test_black_litterman_and_bayes_stein() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.007, 0.04, size=(120, len(ASSET_NAMES)))
    cov = estimate_ledoit_wolf_cov(x)
    assert np.allclose(cov, cov.T)
    assert float(np.linalg.eigvalsh(cov).min()) > 0.0

    mu_bl, sig_bl = estimate_black_litterman(cov, rf_mean_monthly=0.002)
    assert mu_bl.shape == (len(ASSET_NAMES),)
    assert float(np.linalg.eigvalsh(sig_bl).min()) > 0.0
    # Prior equilibrium w/ no views differs from posterior w/ factor views
    mu_prior, _ = estimate_black_litterman(cov, rf_mean_monthly=0.002, views=[])
    assert not np.allclose(mu_bl, mu_prior)

    mu_bs, alpha = estimate_bayes_stein(x, cov)
    assert 0.0 < alpha < 1.0
    assert mu_bs.shape == (len(ASSET_NAMES),)


def test_optimizers_simplex_and_distinct_kelly() -> None:
    rng = np.random.default_rng(42)
    # Create distinct expected return dispersion so Full vs Half Kelly and MaxSharpe vs GMV diverge cleanly
    means = np.array([0.006, 0.008, 0.015, 0.007, 0.013, 0.009, 0.012])
    stds = np.array([0.04, 0.045, 0.09, 0.045, 0.085, 0.06, 0.075])
    z = rng.normal(size=(240, 7))
    x = means + z * stds
    cov = estimate_ledoit_wolf_cov(x)

    w_gmv = solve_gmv(cov, max_weight=0.45)
    w_erc = solve_erc_risk_parity(cov, max_weight=0.45)
    w_mvo = solve_mvo(means, cov, risk_aversion=3.5, max_weight=0.45)
    w_cvar = solve_cvar(x, alpha=0.95, max_weight=0.45)
    w_k1 = solve_crra_kelly(x, gamma=1.0, max_weight=0.45)
    w_k2 = solve_crra_kelly(x, gamma=2.0, max_weight=0.45)
    w_ms = solve_max_sharpe_charnes_cooper(means, cov, rf_monthly=0.002, max_weight=0.45)

    for w in (w_gmv, w_erc, w_mvo, w_cvar, w_k1, w_k2, w_ms):
        assert np.isclose(w.sum(), 1.0, atol=1e-5)
        assert w.min() >= -1e-6
        assert w.max() <= 0.45 + 1e-5

    # Verify NO degenerate duplicate optimizers (fixing v4's mv_kelly == mv1 & System C's dead gamma=1==gamma=2!)
    assert np.linalg.norm(w_k1 - w_k2) > 0.02, "Full Kelly (gamma=1) must differ from Half Kelly (gamma=2)!"
    assert np.linalg.norm(w_ms - w_gmv) > 0.05, "Max-Sharpe must differ from GMV!"

    # Verify ERC actually equalizes marginal risk contributions (within cap)
    if w_erc.max() < 0.44:
        rc = w_erc * (cov @ w_erc)
        rc_frac = rc / rc.sum()
        assert np.max(np.abs(rc_frac - 1.0 / 7.0)) < 0.02


def test_tax_wash_sale_cross_ticker_and_st_lt_boundary() -> None:
    # 1) Cross-ticker wash sale: sell VOO at loss, buy substantially-identical SPY 10 days later
    led = TaxLotLedger(TaxConfig())
    led.buy("VOO", date(2024, 1, 10), 10.0, 100.0)
    recs = led.sell("VOO", date(2024, 6, 1), 10.0, 80.0)  # -$200 loss
    assert np.isclose(recs[0].realized_gain_raw, -200.0)
    # Buy SPY 10 calendar days later -> triggers forward wash sale!
    rep = led.buy("SPY", date(2024, 6, 11), 10.0, 82.0)
    assert np.isclose(recs[0].disallowed_wash_loss, 200.0)
    assert np.isclose(recs[0].taxable_gain, 0.0)
    assert np.isclose(rep.cost_basis_per_share, 102.0)  # 82 + 200/10 disallowed basis added!
    assert rep.acquired_date == date(2024, 1, 10)  # Original holding period tacked!

    # 2) Exact IRS calendar-day ST (<=365d) vs LT (>=366d) boundary
    led2 = TaxLotLedger(TaxConfig())
    led2.buy("AVUV", date(2024, 1, 1), 1.0, 100.0)
    r_365 = led2.sell("AVUV", date(2024, 12, 31), 1.0, 120.0)  # 2024 leap year: 365 days -> ST!
    assert not r_365[0].is_long_term
    led2.buy("AVUV", date(2024, 1, 1), 1.0, 100.0)
    r_366 = led2.sell("AVUV", date(2025, 1, 1), 1.0, 120.0)  # 366 days -> LT!
    assert r_366[0].is_long_term

    # 3) HIFO vs FIFO tax savings on rising lots
    h = TaxLotLedger(TaxConfig(lot_method="HIFO"))
    f = TaxLotLedger(TaxConfig(lot_method="FIFO"))
    for lx in (h, f):
        lx.buy("VOO", date(2022, 1, 1), 10.0, 50.0)
        lx.buy("VOO", date(2024, 1, 1), 10.0, 90.0)
        lx.sell("VOO", date(2025, 6, 1), 10.0, 100.0)
    assert h.settle_year_tax(2025) < f.settle_year_tax(2025)


def test_anchored_max_drawdown_and_dsr() -> None:
    # First month drop of -15% MUST be captured (fixing v2's unanchored MDD bug!)
    r = np.array([-0.15, 0.05, 0.02, 0.01])
    assert np.isclose(max_drawdown(r), -0.15)
    # Higher mean at same vol => higher DSR
    rng = np.random.default_rng(1)
    r_hi = rng.normal(0.012, 0.03, size=120)
    r_lo = rng.normal(0.001, 0.03, size=120)
    assert deflated_sharpe_ratio(r_hi, 0.002, n_trials=8, sr_benchmark_var=0.01) > deflated_sharpe_ratio(
        r_lo, 0.002, n_trials=8, sr_benchmark_var=0.01
    )
