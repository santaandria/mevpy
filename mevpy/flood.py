"""Selection of independent flood peaks from a daily streamflow series.

Contributed by Arianna Miniussi, after the methodology of Miniussi, Marani &
Villarini (2020).

The ordinary events of a flood MEVD are the peaks returned here; a block is
usually a water year.  Attach the block label of each peak through the
``index`` column (position in the input series), as in
``examples/flood_example.py``.
"""
from __future__ import annotations

import bisect
import math

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def select_independent_peaks(
    dates: pd.DatetimeIndex | np.ndarray,
    discharge: np.ndarray,
    drainage_area: float,
    area_units: str = "km2",
    n_days: float = 5.0,
    min_drop_ratio: float = 0.75
):
    """
    Select independent ordinary flood peaks following the methodology in Miniussi et al. (2020)

    Local maxima are visited in descending order of discharge.  One is kept if
    it is more than theta = ceil(n_days + ln(A)) days (A in mi^2) away from
    the nearest kept peak on each side, and the discharge in between drops to
    at most ``min_drop_ratio`` times the smaller peak.

    Parameters
    ----------
    dates : array-like of datetime
        Timestamps corresponding to the daily discharge series, in increasing
        order.
    discharge : array-like of float
        Streamflow / discharge values (NaN = missing).
    drainage_area : float
        Catchment drainage area.
    area_units : {'km2', 'mi2'}, default 'km2'
        Units of `drainage_area`.
    n_days : float, default 5.0
        Base separation in days (5.0 for Lang's formula with area in mi^2).
    min_drop_ratio : float, default 0.75
        Maximum allowed intermediate flow fraction relative to the smaller peak.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['date', 'discharge', 'index'] for retained peaks.
    """
    q = np.asarray(discharge, dtype=float)
    t = pd.to_datetime(dates)
    if isinstance(t, pd.Series):
        t = t.reset_index(drop=True)    # positions, whatever the labels
    days = (t - t[0]).to_numpy(dtype="timedelta64[s]").astype(float) / 86400.0

    if area_units == "mi2":
        theta_days = math.ceil(n_days + math.log(drainage_area))
    elif area_units == "km2":
        # 1 mi^2 ~ 2.59 km^2
        theta_days = math.ceil(n_days + math.log(drainage_area / 2.59))
    else:
        raise ValueError("area_units must be 'km2' or 'mi2'")

    # 1. Detect all local maxima first 
    # among the observed days, so that the edge of a gap is compared across it
    observed = np.flatnonzero(~np.isnan(q))
    local_max_idx = observed[find_peaks(q[observed])[0]]

    # 2. Sort local maxima in descending order of discharge
    order = np.argsort(-q[local_max_idx], kind="mergesort")
    sorted_idx = local_max_idx[order]

    kept_idx: list[int] = []

    for cand in sorted_idx:
        pos = bisect.bisect_left(kept_idx, cand)
        cand_day = days[cand]
        cand_q = q[cand]  

        # Check against immediate kept peak to the left (earlier in time)
        if pos > 0:
            left = kept_idx[pos - 1]
            if (cand_day - days[left]) <= theta_days:
                continue
            if np.nanmin(q[left : cand + 1]) > min_drop_ratio * cand_q:
                continue

        # Check against immediate kept peak to the right (later in time)
        if pos < len(kept_idx):
            right = kept_idx[pos]
            if (days[right] - cand_day) <= theta_days:
                continue
            if np.nanmin(q[cand : right + 1]) > min_drop_ratio * cand_q:
                continue

        kept_idx.insert(pos, int(cand))

    result = pd.DataFrame(
        {"date": t[kept_idx], "discharge": q[kept_idx], "index": kept_idx}
    )

    return result
