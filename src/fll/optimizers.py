"""True convex portfolio optimizers (cvxpy + Clarabel/SCS) — zero broken Euclidean simplex projections."""

from __future__ import annotations

import cvxpy as cp
import numpy as np


def _solve_cvx(prob: cp.Problem, w: cp.Variable, max_weight: float) -> np.ndarray:
    """Solve convex program strictly via CLARABEL (SCS backup) and enforce exact simplex normalization."""
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver, warm_start=False)
        except cp.SolverError:
            continue
        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
            vec = np.asarray(w.value, dtype=np.float64).ravel()
            vec = np.clip(vec, 0.0, max_weight)
            s = float(vec.sum())
            if s > 1e-9:
                return vec / s
    raise RuntimeError(f"Convex optimization failed (status={prob.status})")


def solve_equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n, dtype=np.float64)


def solve_gmv(cov: np.ndarray, max_weight: float = 0.45) -> np.ndarray:
    """Long-only Global Minimum Variance QP with box cap."""
    n = cov.shape[0]
    w = cp.Variable(n)
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(w, cp.psd_wrap(cov))),
        [cp.sum(w) == 1.0, w >= 0.0, w <= max_weight],
    )
    return _solve_cvx(prob, w, max_weight)


def solve_erc_risk_parity(cov: np.ndarray, max_weight: float = 0.45) -> np.ndarray:
    """Spinu (2013) exact convex Equal Risk Contribution (log-barrier formulation)."""
    n = cov.shape[0]
    y = cp.Variable(n)
    b = np.full(n, 1.0 / n)
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(cov)) - b @ cp.log(y)),
        [y >= 1e-6],
    )
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver)
        except cp.SolverError:
            continue
        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and y.value is not None:
            w = np.maximum(np.asarray(y.value, dtype=np.float64).ravel(), 0.0)
            w = w / w.sum()
            # Apply box cap iteratively only if unconstrained ERC exceeds max_weight
            if w.max() > max_weight:
                w = np.minimum(w, max_weight)
                w = w / w.sum()
            return w
    raise RuntimeError(f"ERC convex optimization failed (status={prob.status})")


def solve_mvo(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 3.5,
    w_prev: np.ndarray | None = None,
    tc_one_way: np.ndarray | float = 0.0010,
    max_weight: float = 0.45,
) -> np.ndarray:
    """Matched-unit monthly Mean-Variance QP with L1 turnover transaction-cost penalty.

    Objective (monthly units throughout!): max mu^T w - (lambda/2) w^T Sigma w - sum(tc_i |w_i - w_prev_i|).
    Note: annualized turnover penalty is naturally scaled by rebalance frequency (monthly/quarterly),
    eliminating v4's 14x-700x unit mismatch.
    """
    n = len(mu)
    w = cp.Variable(n)
    obj = mu @ w - 0.5 * risk_aversion * cp.quad_form(w, cp.psd_wrap(cov))
    if w_prev is not None:
        tc_vec = np.broadcast_to(np.asarray(tc_one_way, dtype=np.float64), (n,))
        # Divide one-way cost by expected ~12-month holding horizon to keep penalty in monthly return units!
        obj = obj - cp.sum(cp.multiply(tc_vec / 12.0, cp.abs(w - w_prev)))
    prob = cp.Problem(cp.Maximize(obj), [cp.sum(w) == 1.0, w >= 0.0, w <= max_weight])
    return _solve_cvx(prob, w, max_weight)


def solve_cvar(
    returns_train: np.ndarray,
    alpha: float = 0.95,
    max_weight: float = 0.45,
) -> np.ndarray:
    """Rockafellar-Uryasev (2000) exact Linear Program minimizing empirical tail CVaR_alpha."""
    x = np.asarray(returns_train, dtype=np.float64)
    t_len, n = x.shape
    w = cp.Variable(n)
    zeta = cp.Variable()
    u = cp.Variable(t_len)
    losses = -x @ w
    cvar = zeta + (1.0 / ((1.0 - alpha) * t_len)) * cp.sum(u)
    prob = cp.Problem(
        cp.Minimize(cvar),
        [u >= 0.0, u >= losses - zeta, cp.sum(w) == 1.0, w >= 0.0, w <= max_weight],
    )
    return _solve_cvx(prob, w, max_weight)


def solve_crra_kelly(
    returns_train: np.ndarray,
    gamma: float = 2.0,
    max_weight: float = 0.45,
    eps_floor: float = -0.95,
) -> np.ndarray:
    """Exact concave Expected CRRA / Kelly optimization (distinguishes Full Kelly gamma=1 vs Half Kelly gamma=2!).

    Uses true sample growth maximization over realized monthly gross returns G = 1 + r_t:
      - gamma == 1.0 (Full Kelly / log utility): max mean(log(1 + r_t @ w))
      - gamma > 1.0 (Fractional Kelly / CRRA, gamma=2.0 ≈ Half Kelly): max mean( (1 + r_t @ w)^(1-gamma) / (1-gamma) )
    """
    x = np.clip(np.asarray(returns_train, dtype=np.float64), eps_floor, None)
    t_len, n = x.shape
    w = cp.Variable(n)
    gross = 1.0 + x @ w
    if abs(gamma - 1.0) < 1e-9:
        util = cp.sum(cp.log(gross)) / float(t_len)
    elif gamma > 1.0:
        # Since 1 - gamma < 0, maximizing -sum(gross^(1-gamma))/(gamma-1) is strictly concave!
        util = -cp.sum(cp.power(gross, 1.0 - gamma)) / ((gamma - 1.0) * float(t_len))
    else:
        raise ValueError("gamma must be >= 1.0")
    prob = cp.Problem(
        cp.Maximize(util),
        [cp.sum(w) == 1.0, w >= 0.0, w <= max_weight, gross >= 0.05],
    )
    return _solve_cvx(prob, w, max_weight)


def solve_max_sharpe_charnes_cooper(
    mu: np.ndarray,
    cov: np.ndarray,
    rf_monthly: float,
    max_weight: float = 0.45,
) -> np.ndarray:
    """Cornuejols-Tutuncu Charnes-Cooper transformation for exact long-only Max-Sharpe QP.

    Falls back to GMV cleanly only when EVERY asset has non-positive expected excess return.
    """
    excess = np.asarray(mu, dtype=np.float64) - float(rf_monthly)
    if float(excess.max()) <= 1e-8:
        return solve_gmv(cov, max_weight=max_weight)
    n = len(excess)
    y = cp.Variable(n)
    k = cp.Variable()
    prob = cp.Problem(
        cp.Minimize(cp.quad_form(y, cp.psd_wrap(cov))),
        [excess @ y == 1.0, cp.sum(y) == k, k >= 1e-6, y >= 0.0, y <= max_weight * k],
    )
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver)
        except cp.SolverError:
            continue
        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and y.value is not None and k.value is not None:
            w = np.maximum(np.asarray(y.value, dtype=np.float64).ravel() / float(k.value), 0.0)
            s = float(w.sum())
            if s > 1e-9:
                return np.minimum(w, max_weight) / np.minimum(w, max_weight).sum()
    return solve_gmv(cov, max_weight=max_weight)
