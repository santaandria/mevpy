"""Monte Carlo cross-validation of MEVD quantiles against independent block maxima.

Scheme (Zorzetto et al. 2016; Miniussi et al. 2020)
------
Each iteration draws n_cal of the M blocks without replacement, fits the MEVD
to them with :func:`mevpy.fit_windowed` (``window=1``: one fit per block, as
``MEVD.fit``), and keeps the L = M - n_cal other blocks for validation.  Their
maxima, sorted, x_(1) <= ... <= x_(L), get the Weibull plotting positions
F_k = k / (L + 1), i.e. the return periods T_k = 1 / (1 - F_k), and are
compared with the quantiles q_k = ppf(F_k) of that iteration's MEVD:

    relative error              e_k = (q_k - x_(k)) / x_(k)
    fractional standard error   FSE(T_k) = sqrt(mean over iterations of e_k ** 2)

Errors are paired: q_k and x_(k) come from the same iteration.  Return periods
are in block units; the largest that can be tested is L + 1.

Split
-----
``cal_fraction`` (between 0.5 and 0.8) is the fraction of blocks used for
calibration; n_cal is rounded to whole windows and stored (e.g. 0.5 of 75
years with 5-year windows gives 40).  A larger fraction calibrates on more
blocks, but leaves fewer validation blocks: the tested return periods end at
L + 1 and each observed quantile is noisier.

Validation maxima
-----------------
The largest event of each validation block (as in ``fit_windowed``).  This is
the block maximum when every observation that can be the maximum is an event,
e.g. the daily depths above the threshold (``rainfall.py``) or the independent
peaks (``flood.py``).

Failures
--------
An iteration with a window that cannot be fitted is NaN throughout and counted
in ``n_failed``; a quantile whose inversion fails is NaN.  They are left out
only of the statistics they affect; ``summary`` reports the number of valid
iterations per return period.

All iterations are subsets of the same M blocks: the errors measure the
predictive performance of samples of n_cal blocks, not the confidence interval
of an estimate from all M blocks (use ``bootstrap`` or ``bootstrap_windowed``).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .core import FitError, InversionError, _index_blocks
from .windows import WindowedFits, fit_windowed

CAL_FRACTION_RANGE = (0.5, 0.8)


def _quantiles(task):
    """ppf of one iteration's model at F; NaN where the inversion fails."""
    model, F = task
    out = np.full(F.size, np.nan)
    if model is None:
        return out
    try:
        return np.asarray(model.ppf(F), dtype=float)
    except InversionError:
        for k, p in enumerate(F):
            try:
                out[k] = model.ppf(p)
            except InversionError:
                pass
        return out


@dataclass
class CrossValidation:
    """Result of :func:`cross_validate` (n_iter iterations, L = n_val validation blocks)."""
    n_cal: int
    n_val: int
    window: int
    F: np.ndarray                  # (L,) plotting positions k / (L + 1)
    estimates: np.ndarray          # (n_iter, L) MEVD quantiles at F, NaN where failed
    observed: np.ndarray           # (n_iter, L) sorted validation maxima
    n_failed: int                  # iterations with a window that could not be fitted
    fits: WindowedFits

    @property
    def cal_fraction(self):
        return self.n_cal / (self.n_cal + self.n_val)

    @property
    def return_periods(self):
        return 1.0 / (1.0 - self.F)

    @property
    def errors(self):
        """Relative errors (n_iter, L): estimate / observed - 1."""
        return self.estimates / self.observed - 1.0

    def summary(self):
        """DataFrame with one row per return period: FSE, bias (mean error), 5th,
        50th and 95th percentiles of the error, valid iterations."""
        import pandas as pd
        e = self.errors
        ok = np.isfinite(e)
        n = ok.sum(axis=0)
        e0 = np.where(ok, e, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            fse = np.sqrt((e0 ** 2).sum(axis=0) / n)
            bias = e0.sum(axis=0) / n
        pct = np.full((3, e.shape[1]), np.nan)
        for k in np.flatnonzero(n):
            pct[:, k] = np.percentile(e[ok[:, k], k], [5, 50, 95])
        return pd.DataFrame({"F": self.F, "fse": fse, "bias": bias, "error_p05": pct[0],
                             "error_p50": pct[1], "error_p95": pct[2], "n_valid": n},
                            index=pd.Index(self.return_periods, name="T"))

    def plot_fse(self, ax=None, label=None, **kwargs):
        """FSE against return period (log axis).  Returns the axes."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        s = self.summary()
        if label is None:
            label = f"calibration {self.n_cal}, validation {self.n_val} blocks"
        ax.plot(s.index, s["fse"], label=label, **kwargs)
        ax.set(xscale="log", xlabel="return period [blocks]", ylabel="FSE")
        return ax

    def plot_qq(self, ax=None, **kwargs):
        """Paired Q-Q plot: MEVD quantile against observed validation maximum, one
        point per (iteration, rank), with the 1:1 line.  Returns the axes."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        ok = np.isfinite(self.estimates)
        x, y = self.observed[ok], self.estimates[ok]
        kw = dict(s=2, alpha=0.05, color="k", linewidths=0, rasterized=True)
        ax.scatter(x, y, **{**kw, **kwargs})
        lim = (min(x.min(), y.min()), max(x.max(), y.max()))
        ax.plot(lim, lim, color="#FF2C00", lw=1)
        ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="observed validation maximum",
               ylabel="MEVD quantile")
        return ax


def cross_validate(values, blocks, distribution, cal_fraction=0.5, window=1, n_iter=1000,
                   random_state=None, min_events=5, block_index=None, n_jobs=1):
    """Monte Carlo cross-validation of the MEVD (see module docstring).

    values, blocks, block_index : as in :meth:`mevpy.MEVD.fit`.
    distribution : ordinary distribution, e.g. ``WeibullPWM(loc=threshold)``.
    cal_fraction : fraction of blocks used for calibration, 0.5 to 0.8;
                   rounded to whole windows.
    window       : blocks per estimation window (1 = one fit per block).
    min_events   : windows with fewer events are not fitted.
    random_state : anything ``numpy.random.default_rng`` accepts.
    n_jobs       : processes for the quantile inversions; the draws are made
                   first, so results do not depend on it.
    """
    lo, hi = CAL_FRACTION_RANGE
    if not lo <= cal_fraction <= hi:
        raise ValueError(f"cal_fraction must be between {lo} and {hi}, got {cal_fraction}")
    if int(window) != window or window < 1:
        raise ValueError("window must be a positive integer")
    window = int(window)
    m = _index_blocks(values, blocks, block_index)[1].size
    n_cal = window * int(cal_fraction * m / window + 0.5)
    if not 0 < n_cal < m:
        raise ValueError(f"{m} blocks cannot be split with cal_fraction={cal_fraction} "
                         f"in windows of {window}")
    fits = fit_windowed(values, blocks, distribution, n_cal=n_cal, window=window, n_iter=n_iter,
                        random_state=random_state, min_events=min_events, block_index=block_index)
    models = []
    for i in range(n_iter):
        try:
            models.append(fits.model(i))
        except FitError:
            models.append(None)
    L = m - n_cal
    F = np.arange(1, L + 1) / (L + 1)
    tasks = [(model, F) for model in models]
    if n_jobs == 1:
        rows = list(map(_quantiles, tasks))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            rows = list(pool.map(_quantiles, tasks, chunksize=max(1, n_iter // (4 * n_jobs))))
    estimates = np.vstack(rows) if rows else np.empty((0, L))
    observed = np.sort(fits.validation_maxima, axis=1)
    n_failed = sum(model is None for model in models)
    return CrossValidation(n_cal, L, window, F, estimates, observed, n_failed, fits)
