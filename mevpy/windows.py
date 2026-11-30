"""Multi-annual estimation windows on random calibration samples of blocks.

Contributed by Arianna Miniussi.

Scheme
------
Each iteration draws ``n_cal`` of the M blocks without replacement and cuts
them, in the order drawn, into non-overlapping windows of ``window`` blocks.
The events of a window are pooled and one theta is fitted to them; every block
of the window keeps its own event count n_j and gets the window's theta.  The
blocks not drawn are the validation sample; their maxima are returned.

The order drawn is random, so a window holds randomly chosen blocks, not
consecutive years.  Unlike ``MEVD.fit``, events ARE pooled here, within
windows only.

This is a random calibration/validation split: the spread over iterations is
that of samples of ``n_cal`` blocks, not the uncertainty of an estimate from
all M blocks.

Bootstrap
---------
:func:`bootstrap_windowed` gives that uncertainty.  Each replicate draws M
whole blocks with replacement, cuts them, in the order drawn, into windows,
refits theta on the pooled events of every window (each drawn block keeps its
own n_j; repeated draws are separate blocks) and computes the return levels.
Refitting is necessary because theta is shared within windows, so resampling
the fitted (n_j, theta_j) pairs, as ``bootstrap`` does for block-by-block
fits, understates the uncertainty; ``bootstrap`` rejects windowed models.
The point estimate uses all blocks, with windows in the order of the labels
(``block_index``).  M must be a multiple of ``window``: no block is dropped
silently; choose the blocks to leave out explicitly.  Draws, percentile
interval and failure reporting are those of ``bootstrap.py``; with
``window=1`` the result is that of ``MEVD.fit`` and ``bootstrap``.

Failed windows
--------------
A window with fewer than ``min_events`` events, or whose fit raises or returns
non-finite values, has NaN parameters and a status giving the reason; it is
counted in ``n_skipped`` and listed by ``failures()``.  ``model(i)`` raises
FitError for an iteration with failed windows, unless
``drop_failed=True``: their blocks are then left out, which changes M.
In ``bootstrap_windowed`` a failed window makes the whole replicate NaN, with
the reason in its status; a failure in the point estimate raises FitError.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .bootstrap import _check_arguments, _result, bootstrap_indices, return_levels_with_status
from .core import MEVD, FitError, _index_blocks

OK = "ok"


@dataclass
class WindowedFits:
    """Result of :func:`fit_windowed`.

    n_iter iterations, n_cal calibration blocks, n_val validation blocks, k
    parameters, n_win = n_cal / window.
    """
    distribution: object
    param_names: tuple
    window: int
    blocks: np.ndarray             # (n_iter, n_cal) calibration labels, in the order drawn
    n: np.ndarray                  # (n_iter, n_cal) event counts
    params: np.ndarray             # (n_iter, n_cal, k) window parameters, NaN where failed
    status: np.ndarray             # (n_iter, n_win) "ok" or the reason of the failure
    validation_blocks: np.ndarray  # (n_iter, n_val) labels not drawn
    validation_maxima: np.ndarray  # (n_iter, n_val) their maximum event
    qq: list | None = None         # (estimated, empirical) quantiles per fitted window

    @property
    def n_skipped(self):
        return int(np.sum(self.status != OK))

    def failures(self):
        """DataFrame with one row per failed (iteration, window)."""
        import pandas as pd
        i, w = np.nonzero(self.status != OK)
        return pd.DataFrame({"iteration": i, "window": w, "status": self.status[i, w]})

    def model(self, i, drop_failed=False):
        """MEVD of iteration ``i`` (see "Failed windows" in the module docstring)."""
        ok = np.repeat(self.status[i] == OK, self.window)
        if not ok.any() or not (ok.all() or drop_failed):
            raise FitError(f"iteration {i}: {int(np.sum(self.status[i] != OK))} of "
                           f"{self.status.shape[1]} windows could not be fitted")
        return MEVD(self.distribution, self.blocks[i, ok], self.n[i, ok], self.params[i, ok],
                    window=self.window)


def _fit_window(sample, distribution, min_events):
    """theta of the pooled events of one window, and its status."""
    if sample.size < min_events:
        return None, "too_few_events"
    try:
        theta = np.asarray(distribution.fit(sample), dtype=float).ravel()
    except Exception as exc:
        return None, f"fit_error: {exc}"
    if not np.all(np.isfinite(theta)):
        return None, "fit_error: non-finite parameters"
    return theta, OK


def fit_windowed(values, blocks, distribution, n_cal=20, window=5, n_iter=1000, random_state=None,
                 min_events=5, block_index=None, return_qq=False):
    """Fit windows on random calibration samples of blocks (see module docstring).

    values, blocks, block_index : as in :meth:`mevpy.MEVD.fit`.
    distribution : ordinary distribution, e.g. ``GammaLMOM()``.
    n_cal        : calibration blocks per iteration, a multiple of ``window``.
    window       : blocks per estimation window.
    min_events   : windows with fewer events are not fitted.
    random_state : anything ``numpy.random.default_rng`` accepts.
    return_qq    : also return the Q-Q pairs of every fitted window.
    """
    if window <= 0 or n_cal <= 0 or n_cal % window != 0:
        raise ValueError(f"calibration sample size (n_cal={n_cal}) must be a positive multiple "
                         f"of the estimation window (window={window})")
    values, labels, codes, n = _index_blocks(values, blocks, block_index)
    m = labels.size
    if m < n_cal:
        raise ValueError(f"number of blocks available ({m}) is not enough "
                         f"(calibration sample = {n_cal} blocks)")
    events = [values[codes == j] for j in range(m)]
    maxima = np.array([e.max() for e in events])
    k = len(distribution.param_names)
    params = np.full((n_iter, n_cal, k), np.nan)
    status = np.full((n_iter, n_cal // window), OK, dtype=object)
    cal = np.empty((n_iter, n_cal), dtype=int)
    val = np.empty((n_iter, m - n_cal), dtype=int)
    qq = [] if return_qq else None

    rng = np.random.default_rng(random_state)
    for i in range(n_iter):
        cal[i] = rng.choice(m, size=n_cal, replace=False)
        val[i] = np.setdiff1d(np.arange(m), cal[i])
        for w in range(n_cal // window):
            sel = slice(w * window, (w + 1) * window)
            sample = np.concatenate([events[j] for j in cal[i, sel]])
            theta, status[i, w] = _fit_window(sample, distribution, min_events)
            if theta is None:
                continue
            params[i, sel] = theta
            if return_qq:
                p = np.arange(1, sample.size + 1) / (sample.size + 1)
                qq.append((distribution.ppf(p, *theta), np.sort(sample)))
    return WindowedFits(copy.deepcopy(distribution), tuple(distribution.param_names), int(window),
                        labels[cal], n[cal], params, status, labels[val], maxima[val], qq)


def _windowed_model(events, labels, n, order, distribution, window, min_events):
    """MEVD of the blocks at positions ``order``, cut into windows in that order."""
    params = []
    for a in range(0, order.size, window):
        sample = np.concatenate([events[j] for j in order[a:a + window]])
        theta, status = _fit_window(sample, distribution, min_events)
        if theta is None:
            raise FitError(f"window {labels[order[a:a + window]].tolist()} ({sample.size} events): {status}")
        params += [theta] * window
    return MEVD(distribution, labels[order], n[order], np.vstack(params), window=window)


def bootstrap_windowed(values, blocks, distribution, return_periods, window=5, n_boot=1000,
                       ci_level=0.90, random_state=None, min_events=5, block_index=None,
                       min_valid_count=10, min_valid_frac=0.90):
    """Bootstrap percentile intervals of return levels with window fits.

    Draws whole blocks with replacement and refits the windows in every
    replicate (see "Bootstrap" in the module docstring).  Returns a
    :class:`mevpy.BootstrapResult`.

    values, blocks, block_index : as in :meth:`mevpy.MEVD.fit`.
    window     : blocks per estimation window; must divide the number of blocks.
    min_events : windows with fewer events cannot be fitted.
    The other arguments are those of :func:`mevpy.bootstrap`.
    """
    T = _check_arguments(return_periods, n_boot, ci_level)
    values, labels, codes, n = _index_blocks(values, blocks, block_index)
    m = labels.size
    if int(window) != window or window <= 0 or m % window != 0:
        raise ValueError(f"the number of blocks ({m}) must be a multiple of the estimation "
                         f"window ({window}); leave blocks out explicitly if needed")
    window = int(window)
    events = [values[codes == j] for j in range(m)]
    model = _windowed_model(events, labels, n, np.arange(m), distribution, window, min_events)
    est, est_status = return_levels_with_status(model, T)
    idx = bootstrap_indices(m, int(n_boot), random_state)
    reps = np.full((idx.shape[0], T.size), np.nan)
    status = np.empty((idx.shape[0], T.size), dtype=object)
    for b, rows in enumerate(idx):
        try:
            rep = _windowed_model(events, labels, n, rows, distribution, window, min_events)
        except FitError as exc:
            status[b] = f"fit_error: {exc}"
        else:
            reps[b], status[b] = return_levels_with_status(rep, T)
    return _result(T, est, est_status, reps, status, idx, ci_level, min_valid_count, min_valid_frac)
