"""Covariance, true Black-Litterman equilibrium, and multivariate Jorion Bayes-Stein estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from fll.config import ASSET_NAMES, BL_MARKET_WEIGHTS


def estimate_ledoit_wolf_cov(returns_train: np.ndarray) -> np.ndarray:
    """Symmetric positive-semidefinite Ledoit-Wolf shrinkage covariance matrix (monthly units)."""
    x = np.asarray(returns_train, dtype=np.float64)
    lw = LedoitWolf(assume_centered=False).fit(x)
    cov = 0.5 * (lw.covariance_ + lw.covariance_.T)
    # Minimal jitter only if numerical eigenfloor dips slightly below 0
    min_eig = float(np.linalg.eigvalsh(cov).min())
    if min_eig < 1e-10:
        cov = cov + np.eye(cov.shape[0]) * (1e-10 - min_eig)
    return cov


def market_weights_vector(asset_names: tuple[str, ...] = ASSET_NAMES) -> np.ndarray:
    w = np.array([BL_MARKET_WEIGHTS[a] for a in asset_names], dtype=np.float64)
    return w / w.sum()


def estimate_black_litterman(
    cov: np.ndarray,
    rf_mean_monthly: float,
    risk_aversion: float = 3.5,
    tau: float = 0.05,
    asset_names: tuple[str, ...] = ASSET_NAMES,
    views: list[tuple[dict[str, float], float]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """True Black-Litterman equilibrium prior Pi = delta * Sigma * w_mkt + He-Litterman posterior.

    Views are expressed in MONTHLY excess returns (matching `cov` units!).
    Default modest, disciplined factor views (relative annualized tilts converted to /12):
      - US Small Value (AVUV) vs US Large Core (VOO): +1.0%/yr relative excess
      - DM ex-US Small Value (AVDV) vs DM ex-US Large Value (AVIV): +0.75%/yr relative excess
      - EM Value (AVES) vs EM Core (AVEM): +0.75%/yr relative excess
    """
    n = cov.shape[0]
    w_mkt = market_weights_vector(asset_names)
    pi_excess = risk_aversion * (cov @ w_mkt)  # Equilibrium excess return vector (monthly)

    if views is None:
        views = [
            ({"AVUV": 1.0, "VOO": -1.0}, 0.0100 / 12.0),
            ({"AVDV": 1.0, "AVIV": -1.0}, 0.0075 / 12.0),
            ({"AVES": 1.0, "AVEM": -1.0}, 0.0075 / 12.0),
        ]
    if not views:
        return pi_excess + rf_mean_monthly, cov * (1.0 + tau)

    k = len(views)
    P = np.zeros((k, n), dtype=np.float64)
    Q = np.zeros(k, dtype=np.float64)
    idx_map = {a: i for i, a in enumerate(asset_names)}
    for r_i, (weights_dict, q_val) in enumerate(views):
        for tk, coeff in weights_dict.items():
            P[r_i, idx_map[tk]] = float(coeff)
        Q[r_i] = float(q_val)

    tau_cov = tau * cov
    omega = np.diag(np.maximum(np.diag(P @ tau_cov @ P.T), 1e-12))
    tau_cov_inv = np.linalg.inv(tau_cov)
    omega_inv = np.linalg.inv(omega)
    post_prec = tau_cov_inv + P.T @ omega_inv @ P
    post_cov_mu = np.linalg.inv(post_prec)
    mu_excess_bl = post_cov_mu @ (tau_cov_inv @ pi_excess + P.T @ omega_inv @ Q)
    sigma_post = cov + post_cov_mu
    sigma_post = 0.5 * (sigma_post + sigma_post.T)
    return mu_excess_bl + rf_mean_monthly, sigma_post


def estimate_bayes_stein(returns_train: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, float]:
    """Multivariate Jorion (1986) Bayes-Stein empirical-Bayes mean shrinkage toward GMV portfolio mean.

    Returns (shrunk_mu_monthly, shrinkage_alpha_in_[0,1]).
    """
    x = np.asarray(returns_train, dtype=np.float64)
    t_len, n = x.shape
    mu_hat = x.mean(axis=0)
    if t_len <= n + 3:
        return np.full(n, float(mu_hat.mean())), 1.0

    cov_inv = np.linalg.inv(cov)
    ones = np.ones(n, dtype=np.float64)
    denom_gmv = float(ones @ cov_inv @ ones)
    w_gmv = (cov_inv @ ones) / denom_gmv
    mu_gmv = float(w_gmv @ mu_hat)

    diff = mu_hat - mu_gmv
    # Unbiased finite-sample inverse covariance scaling factor (T - N - 2) / (T - 1)
    quad = max(float(diff @ cov_inv @ diff), 1e-12)
    alpha = (n + 2.0) / ((n + 2.0) + max(1.0, float(t_len - n - 2)) * quad)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    mu_bs = (1.0 - alpha) * mu_hat + alpha * mu_gmv
    return mu_bs, alpha


def estimate_sample_inputs(returns_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    arr = returns_df.to_numpy(dtype=np.float64)
    return arr.mean(axis=0), estimate_ledoit_wolf_cov(arr)
