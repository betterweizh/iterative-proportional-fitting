import logging

import tqdm
import numpy as np
import pandas as pd

from typing import List, Tuple
from numpy.typing import NDArray


# Get the logger
logger = logging.getLogger(__name__)


def _check_ipf_inputs(
    build_df: pd.DataFrame,
    zone_df: pd.DataFrame,
    age_groups: List[str],
    transport_modes: List[str],
    build_zone_col: str,
    build_weight_col: str,
    normalize: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate (and optionally normalize) inputs for IPF.

    Parameters
    ----------
    build_df : pd.DataFrame
        Must contain columns:
          • build_zone_col   — linking each building to a zone
          • build_weight_col — nonnegative building weights
    zone_df : pd.DataFrame
        Must contain columns:
          • zone_population_col — total population per zone
          • each name in `age_groups` — zone‐level age‐group shares
          • each name in `transport_modes` — zone‐level transport shares
    age_groups : List[str]
        Column names in `zone_df` for age‐group shares.
    transport_modes : List[str]
        Column names in `zone_df` for transport‐mode shares.
    normalize : bool
        If True, renormalize any vector of shares or weights that doesn’t sum to 1.
        If False, raise ValueError on any mismatch.

    Returns
    -------
    (build_df, zone_df) : Tuple[pd.DataFrame, pd.DataFrame]
        The (possibly modified) DataFrames for downstream IPF.
    """
    build_df = build_df.copy()
    zone_df = zone_df.copy()

    # 1) Required columns
    for col in [build_zone_col, build_weight_col]:
        if col not in build_df.columns:
            raise KeyError(f"'build_df' is missing columns: '{col!r}'")

    for col in age_groups:
        if col not in zone_df.columns:
            raise KeyError(f"'zone_df' is missing age-group column: '{col!r}'")

    for col in transport_modes:
        if col not in zone_df.columns:
            raise KeyError(f"'zone_df' is missing transport-mode column: '{col!r}'")

    # 2) Normalize / validate zone‐level shares
    for zid in zone_df.index:
        age_sh = zone_df.loc[zid, age_groups].to_numpy(dtype=float)
        mode_sh = zone_df.loc[zid, transport_modes].to_numpy(dtype=float)

        if not np.isclose(age_sh.sum(), 1.0):
            if normalize:
                zone_df.loc[zid, age_groups] = age_sh / age_sh.sum()
                logging.warning(f"Renormalized age shares in zone {zid}")
            else:
                raise ValueError(f"Zone {zid} age shares sum to {age_sh.sum():.4f}, not 1")

        if not np.isclose(mode_sh.sum(), 1.0):
            if normalize:
                zone_df.loc[zid, transport_modes] = mode_sh / mode_sh.sum()
                logging.warning(f"Renormalized transport shares in zone {zid}")
            else:
                raise ValueError(f"Zone {zid} transport shares sum to {mode_sh.sum():.4f}, not 1")

    # 3) Normalize / validate building‐level weights
    for zid, zone_row in zone_df.iterrows():
        subset = build_df[build_df[build_zone_col] == zid].copy()

        if len(subset) <= 1:
            logging.info(f"Zone {zid} has no buildings; it will be skipped in IPF.")
            continue

        # Building weights
        w = subset[build_weight_col].astype(float).to_numpy()

        if not np.isclose(w.sum(), 1.0):

            if normalize:
                logging.warning(f"Renormalized building weights in zone {zid}, with the gap of {w.sum() - 1:.8f}")

                new_w = w / w.sum()
                build_df.loc[subset.index, build_weight_col] = new_w

            else:
                raise ValueError(f"Zone {zid} building weights sum to {w.sum():.8f}, not 1")

    return build_df, zone_df
# ====================================================================================================
def ipf_zone_building_demographic(
    weights: NDArray[np.float_],
    age_shares: NDArray[np.float_],
    mode_shares: NDArray[np.float_],
    population: float,
    tol: float = 1e-6,
    max_iter: int = 1_000,
) -> NDArray[np.float_]:
    """
    Perform IPF for a single subzone: distribute total `population` across
    N buildings × A age-groups × B transport‐modes.

    Parameters
    ----------
    weights : NDArray[float], shape (N,)
        Relative weights for each of the N buildings (should sum ≈ 1).
    age_shares : NDArray[float], shape (A,)
        Zone‐level age‐group shares (sum ≈ 1).
    mode_shares : NDArray[float], shape (B,)
        Zone‐level transport‐mode shares (sum ≈ 1).
    population : float
        Total population in this subzone.
    tol : float
        Convergence tolerance on relative change.
    max_iter : int
        Maximum number of IPF iterations.

    Returns
    -------
    X : NDArray[float], shape (N, A, B)
        Estimated counts for each (building, age_group, mode).
    """
    # Dimensions
    N = weights.shape[0]
    A = age_shares.shape[0]
    B = mode_shares.shape[0]

    # Compute marginals
    D = population * age_shares   # shape (A,)
    M = population * mode_shares  # shape (B,)

    # Initialization: X[i,a,b] = w_i * (D[a] * M[b] / population)
    base = np.outer(D, M) / population  # shape (A, B)
    X = weights[:, None, None] * base[None, :, :]  # broadcast to (N, A, B)

    # IPF loop
    for it in range(1, max_iter + 1):
        X_prev = X.copy()

        # 1) Enforce age margins
        age_totals = X.sum(axis=(0, 2))     # (A,)
        alpha = np.ones(A)
        nz = age_totals > 0
        alpha[nz] = D[nz] / age_totals[nz]
        X *= alpha[None, :, None]

        # 2) Enforce transport margins
        mode_totals = X.sum(axis=(0, 1))    # (B,)
        beta = np.ones(B)
        nz2 = mode_totals > 0
        beta[nz2] = M[nz2] / mode_totals[nz2]
        X *= beta[None, None, :]

        # 3) Enforce building totals
        build_totals = X.sum(axis=(1, 2))   # (N,)
        gamma = np.ones(N)
        nz3 = build_totals > 0
        gamma[nz3] = (population * weights)[nz3] / build_totals[nz3]
        X *= gamma[:, None, None]

        # 4) Check convergence
        rel_err = np.abs((X - X_prev) / np.where(X_prev == 0, 1, X_prev))
        if np.all(rel_err < tol):
            break
    else:
        logging.warning(
            "IPF did not converge in %d iterations (tol=%g)", max_iter, tol
        )

    return X
# ====================================================================================================
def ipf_building_demographic(
    build_df: pd.DataFrame,
    zone_df: pd.DataFrame,
    age_groups: List[str],
    transport_modes: List[str],
    build_zone_col: str = "zone_id",
    build_weight_col: str = "weights",
    zone_population_col: str = "population",
    normalize: bool = True,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> pd.Series:
    """
    Estimate building-level age × transport-mode population counts via IPF.

    Parameters
    ----------
    build_df : pd.DataFrame
        Index: building_id
        Required columns:
          • build_zone_col: key linking each building to a zone
          • build_weight_col: building's relative weight within its zone
    zone_df : pd.DataFrame
        Index: zone_id
        Required columns:
          • zone_population_col: total population in the zone
          • one column per name in `age_groups`: shares summing to 1
          • one column per name in `transport_modes`: shares summing to 1
    age_groups : List[str]
        Column names in `zone_df` for age‐group shares.
    transport_modes : List[str]
        Column names in `zone_df` for transport‐mode shares.
    normalize : bool
        If True, renormalize any weight/share vector that doesn’t sum to 1.
    tol : float
        Convergence tolerance (relative change).
    max_iter : int
        Maximum IPF iterations per zone.

    Returns
    -------
    pd.Series
        MultiIndex (building_id, age_group, transport_mode) → estimated counts.
    """
    # 1) Check inputs
    build_df, zone_df = _check_ipf_inputs(
        build_df = build_df,
        zone_df = zone_df,
        age_groups = age_groups,
        transport_modes = transport_modes,
        build_zone_col = build_zone_col,
        build_weight_col = build_weight_col,
        normalize = normalize,)

    # 2) Prepare output structure
    records = []
    for zid, zone_row in tqdm.tqdm(zone_df.iterrows(), desc="IPF zones...", total=len(zone_df)):
        pop_j   = zone_row[zone_population_col]
        age_sh  = zone_row[age_groups].astype(float).to_numpy()
        mode_sh = zone_row[transport_modes].astype(float).to_numpy()

        buildings = build_df[build_df[build_zone_col] == zid].copy()
        if len(buildings) <=1 :
            logging.warning(f"Zone {zid} has no buildings; it will be skipped in IPF.")
            continue

        # Building weights
        weights = buildings[build_weight_col].astype(float).to_numpy()

        # Iterative Proportional Fitting (IPF)
        X = ipf_zone_building_demographic(
            weights = weights,
            age_shares = age_sh,
            mode_shares = mode_sh,
            population = pop_j,
            tol = tol,
            max_iter = max_iter,)

        for i, bid in enumerate(buildings.index):
            for ai, age in enumerate(age_groups):
                for bi, mode in enumerate(transport_modes):
                    records.append((zid, bid, age, mode, float(X[i, ai, bi])))

    res = pd.DataFrame.from_records(
        records,
        columns=['zone_id', 'building_id', 'age_group', 'transport_mode', 'population'],)
    return res
# ===================================================================================================
