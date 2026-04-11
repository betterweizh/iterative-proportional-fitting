
import tqdm
import numpy as np
import pandas as pd

from ..core.ipf import iterative_proportional_fitting_tri_margins

from typing import Sequence, List, Tuple


def _convert_matrix_result_to_df(
    X: np.ndarray,
    margin_names: Tuple[str, str, str],
    margins_1: List[str],
    margins_2: List[str],
    margins_3: List[str],
) -> pd.DataFrame:

    rows = []
    for i, m1_name in enumerate(margins_1):
        for j, m2_name in enumerate(margins_2):
            for k, m3_name in enumerate(margins_3):
                row = {
                    margin_names[0]: m1_name,
                    margin_names[1]: m2_name,
                    margin_names[2]: m3_name,
                    "estimated_count": float(X[i, j, k]),
                }
                rows.append(row)
    # Columns = [margin_names + "estimated_count"]
    return pd.DataFrame(rows)

# -------------------------------------------------------------------------------
def _select_zone_row(
    zone_df: pd.DataFrame,
    zone_cols: str | List[str],
    zone_keys: str | Tuple[str],
    verify_unique: bool = True,
) -> pd.Series:
    """
    Select a single zone row from `zone_df` by matching one or more zone columns.

    Parameters
    ----------
    zone_df : pd.DataFrame
        Source table containing zone-level records.
    zone_cols : str | Sequence[str]
        Column name or ordered sequence of column names that define the zone.
    zone_key : str | Sequence[str]
        Value or ordered sequence of values corresponding to `zone_cols`.
    verify_unique : bool, default=True
        If True, require exactly one matching row.
        If False, return the first matching row.

    Returns
    -------
    pd.Series
        The selected row.

    Raises
    ------
    ValueError
        If inputs are invalid, no row matches, or multiple rows match when
        `verify_unique=True`.
    KeyError
        If one or more zone columns are not present in `zone_df`.
    """
    zone_df = zone_df.copy()

    zone_filter = pd.Series(True, index=zone_df.index)
    for col, val in zip(zone_cols, zone_keys):
        zone_filter &= zone_df[col].eq(val)
    matches = zone_df.loc[zone_filter]

    zone_desc = ", ".join(f"{c}={v!r}" for c, v in zip(zone_cols, zone_keys))
    if matches.empty:
        print(f"Warning: No row found for zone ({zone_desc})")
        return pd.Series(dtype=float)  # empty series
    if verify_unique and len(matches) > 1:
        print(f"Warning: Expected a unique row for zone ({zone_desc}), got {len(matches)} rows")
        return matches.iloc[0]  # return first match if not unique

    return matches.iloc[0]

# -------------------------------------------------------------------------------------------------
def estimate_building_level_cross_demographic(
    build: pd.DataFrame,
    zone_margins: pd.DataFrame,
    build_id_col: str,
    zone_cols: str | List[str],
    build_weight_col: str,
    population_col: str,
    demo_margins_1: List[str],
    demo_margins_2: List[str],
    max_iter: int = 100,
    tol: float = 1e-6,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Allocate zone-level cross-demographic population to buildings using IPF.

    For each zone defined by `zone_cols`, this function:
    1. collects the buildings and their relative weights,
    2. reads zone-level demographic shares from `subzone_demo`,
    3. fits a 3D tensor of shape:
           (n_buildings, len(demo_margins_1), len(demo_margins_2))
       using tri-margin IPF,
    4. returns a tidy building-level table with one row per
       (building, demo_1, demo_2) cell.

    Parameters
    ----------
    build : pd.DataFrame
        Building-level input table.
    zone_margins : pd.DataFrame
        Zone-level demographic shares and total population.
    build_id_col : str, default="build_id"
        Building ID column in `build`.
    zone_cols : sequence[str], default=("SUBZONE_C", "dwelling_type")
        Columns defining each zone.
    build_weight_col : str, default="build_weight"
        Building sample-weight column in `build`.
    population_col : str, default="population"
        Population column in `subzone_demo`.
    demo_margins_1 : sequence[str], default=("male", "female")
        First demographic margin columns in `subzone_demo`.
    demo_margins_2 : sequence[str], default=("age_0_20", "age_20_44", "age_45_64", "age_65_over")
        Second demographic margin columns in `subzone_demo`.
    max_iter : int, default=100
        Maximum number of IPF iterations.
    tol : float, default=1e-6
        Convergence tolerance passed to IPF.
    verbose : bool, default=False
        Whether to enable verbose IPF output.

    Returns
    -------
    pd.DataFrame
        Tidy building-level cross-demographic table with columns:
        - zone columns
        - build_id
        - demo_1
        - demo_2
        - estimated_count
    """
    # Validate input columns
    if isinstance(zone_cols, str):
        zone_cols = list(zone_cols)
    demo_margins_1 = list(demo_margins_1)
    demo_margins_2 = list(demo_margins_2)

    required_build_cols = set(zone_cols + [build_id_col, build_weight_col])
    required_demo_cols  = set(zone_cols + [population_col] + demo_margins_1 + demo_margins_2)
    missing_build = required_build_cols - set(build.columns)
    if missing_build:
        raise ValueError(f"`build` is missing columns: {sorted(missing_build)}")
    missing_demo = required_demo_cols - set(zone_margins.columns)
    if missing_demo:
        raise ValueError(f"`zone_margins` is missing columns: {sorted(missing_demo)}")

    iterator = build.groupby(zone_cols, dropna=False, sort=False)
    if verbose:
        iterator = tqdm.tqdm(iterator, desc="IPF for zones...")

    results: list[pd.DataFrame] = []
    for zone_keys, build_group in iterator:
        # 'zone_keys' is a tuple if zone_cols is a list in groupby
        zone_margins_row = _select_zone_row(
            zone_df = zone_margins,
            zone_cols = zone_cols,
            zone_keys = zone_keys,
            verify_unique = True,
        )
        if zone_margins_row.empty:
            continue  # skip zones with no margin data

        build_group = build_group.sort_values(by=build_id_col).reset_index(drop=True)
        build_weight = np.asarray(build_group[build_weight_col].values, dtype=float)
        demo_1_share = np.asarray(zone_margins_row[demo_margins_1].values, dtype=float)
        demo_2_share = np.asarray(zone_margins_row[demo_margins_2].values, dtype=float)
        population = float(zone_margins_row[population_col])
        if population <= 0:
            continue

        X, _, _, _ = iterative_proportional_fitting_tri_margins(
            a_shares = build_weight,
            b_shares = demo_1_share,
            c_shares = demo_2_share,
            grand_total = population,
            max_iter = max_iter,
            tol = tol,
            normalize = True,
            verbose = False,
        )
        # X shape: (n_buildings, len(demo_margins_1), len(demo_margins_2))
        res = _convert_matrix_result_to_df(
            X = X,
            margin_names = ("build_id", "demo_1", "demo_2"),
            margins_1 = build_group[build_id_col].to_list(),
            margins_2 = demo_margins_1,
            margins_3 = demo_margins_2,
        )

        # Add zone columns to result
        for col, key in zip(zone_cols, zone_keys):
            res[col] = key

        results.append(res)

    out = pd.concat(results, ignore_index=True)
    # Nice column order
    out = out[zone_cols + [build_id_col, "demo_1", "demo_2", "estimated_count"]]
    return out

# -------------------------------------------------------------------------------