import logging

import tqdm
import numpy as np
import pandas as pd

from typing import List, Tuple
from numpy.typing import NDArray

# Get the logger
logger = logging.getLogger(__name__)


def iterative_proportional_fitting_tri_margins(
    a_shares: NDArray,
    b_shares: NDArray,
    c_shares: NDArray,
    grand_total: float,
    max_iter: int = 1_000,
    tol: float = 1e-8,
    normalize: bool = True,
    verbose: bool = True,
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
    """
    Fit a 3D contingency table with IPF in the form

        X[i, j, k] = alpha[i] * beta[j] * gamma[k] * T[i, j, k]

    where T is a nonnegative seed tensor and alpha/beta/gamma are
    multiplicative scaling factors chosen so that X matches the
    requested one-way marginals.

    Target marginals are:
    - sum_{j,k} X[i,j,k] = population * a_shares[i]
    - sum_{i,k} X[i,j,k] = population * b_shares[j]
    - sum_{i,j} X[i,j,k] = population * c_shares[k]

    Parameters
    ----------
    a_shares : ArrayLike, shape (A,)
        Target shares for dimension A.
    b_shares : ArrayLike, shape (B,)
        Target shares for dimension B.
    c_shares : ArrayLike, shape (C,)
        Target shares for dimension C.
    grand_total : float
        Grand total. Must be finite and non-negative.
    tol : float, default=1e-8
        Convergence tolerance on the maximum absolute marginal residual.
    max_iter : int, default=1000
        Maximum number of IPF iterations.
    normalize : bool, default=True
        If True, normalize share vectors to sum to 1.
        If False, require them to already sum to 1 within tolerance.

    Returns
    -------
    NDArray[np.float64], shape (A, B, C)
        Fitted tensor X.

    Raises
    ------
    ValueError
        If inputs are invalid or the seed is incompatible with the targets.
    """
    #
    a_shares = np.asarray(a_shares, dtype=np.float64)
    b_shares = np.asarray(b_shares, dtype=np.float64)
    c_shares = np.asarray(c_shares, dtype=np.float64)

    # Validate inputs
    for name, arr in {
        "a_shares": a_shares,
        "b_shares": b_shares,
        "c_shares": c_shares,
    }.items():
        if arr.ndim != 1:
            raise ValueError(f"`{name}` must be 1D")
        if arr.size == 0:
            raise ValueError(f"`{name}` must be non-empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"`{name}` must be all finite values")
        if not np.all(arr >= 0):
            raise ValueError(f"`{name}` must be all positive values")
        if not arr.sum() > 0:
            raise ValueError(f"`{name}` must have positive sum")

    if not np.isfinite(grand_total) or grand_total <= 0:
        raise ValueError("`grand_total` must be finite and non-negative")
    if not tol > 0:
        raise ValueError("`tol` must be positive")
    if not max_iter > 0:
        raise ValueError("`max_iter` must be positive")

    if normalize:
        a_shares = a_shares / a_shares.sum()
        b_shares = b_shares / b_shares.sum()
        c_shares = c_shares / c_shares.sum()
    else:
        if not np.isclose(a_shares.sum(), 1.0, rtol=1e-9, atol=1e-12):
            raise ValueError(f"a_shares sum to {a_shares.sum():.12f}, not 1")
        if not np.isclose(b_shares.sum(), 1.0, rtol=1e-9, atol=1e-12):
            raise ValueError(f"b_shares sum to {b_shares.sum():.12f}, not 1")
        if not np.isclose(c_shares.sum(), 1.0, rtol=1e-9, atol=1e-12):
            raise ValueError(f"weights sum to {c_shares.sum():.12f}, not 1")

    A = a_shares.size
    B = b_shares.size
    C = c_shares.size

    # Initial targets
    target_a = grand_total * a_shares
    target_b = grand_total * b_shares
    target_c = grand_total * c_shares

    # Multiplicative factors in X = alpha * beta * gamma * T
    alpha = np.ones(A, dtype=np.float64)
    beta  = np.ones(B, dtype=np.float64)
    gamma = np.ones(C, dtype=np.float64)

    # Scale T so the fitted table starts near the right grand total.
    T = np.ones((A, B, C), dtype=np.float64)
    T = T * (grand_total / T.sum())
    X = T.copy()

    iterator = tqdm.tqdm(range(max_iter), desc="IPF iterations", disable=not verbose)
    for _ in iterator:
        X_prev = X.copy()

        # Update alpha to match A marginals
        denom_a = np.sum(T * beta[None, :, None] * gamma[None, None, :], axis = (1, 2))
        alpha = np.divide(target_a, denom_a, out=np.ones_like(target_a), where = denom_a > 0)

        # Update beta to match B marginals
        denom_b = np.sum(T * alpha[:, None, None] * gamma[None, None, :], axis = (0, 2))
        beta = np.divide(target_b, denom_b, out = np.ones_like(target_b), where = denom_b > 0)

        # Update gamma to match C marginals
        denom_c = np.sum(T * alpha[:, None, None] * beta[None, :, None], axis=(0, 1))
        gamma = np.divide(target_c, denom_c, out = np.ones_like(target_c), where = denom_c > 0)

        X = T * alpha[:, None, None] * beta[None, :, None] * gamma[None, None, :]

        # Error
        rel_change = np.abs(X - X_prev) / np.maximum(X_prev, 1e-12)
        max_rel_change = np.max(rel_change)

        max_margin_err = max(
            np.max(np.abs(X.sum(axis=(1, 2)) - target_a)),
            np.max(np.abs(X.sum(axis=(0, 2)) - target_b)),
            np.max(np.abs(X.sum(axis=(0, 1)) - target_c)),
        )

        if verbose:
            iterator.set_postfix(max_relative_change = f"{max_rel_change:.3e}, max_margin_err = {max_margin_err:.3e}")

        if (max_rel_change < tol) and (max_margin_err < tol):
            return X, alpha, beta, gamma

    logging.warning("IPF did not converge in %d iterations (tol=%g)", max_iter, tol)
    return X, alpha, beta, gamma
# ======================================================================================================================