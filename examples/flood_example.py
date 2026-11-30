"""Flood example: independent peaks, windowed Gamma fits, MEV-Gamma quantiles and
bootstrap return levels.

Contributed by Arianna Miniussi.

Data
  data/USGS_01076500_daily_Q.csv (default): daily mean discharge [ft3/s] of the
  Pemigewasset River at Plymouth, NH (USGS 01076500, 622 mi2), water years
  1951-2025.  Columns Year, Month, Day, WY (water year), Daily_Avg_Q.  All
  discharges in the outputs are daily means in m3/s.

Method
  events     independent peaks of the daily series (mevpy.flood), selected in
             the units of the data (--units) and then converted to m3/s.
  blocks     water years.
  fits       --n-iter random samples of --n-cal water years; a Gamma is fitted
             by L-moments to the pooled peaks of every --window sampled years,
             and each year keeps its own number of peaks (mevpy.windows).
  MEV        one MEVD per iteration.  Its quantiles at i / (n_val + 1) are
             compared with the sorted maxima of the years not sampled.  Blocks
             of windows that could not be fitted are left out and counted.
             The spread over iterations is that of --n-cal year samples, not a
             confidence interval of the full record.
  bootstrap  return levels from all years, with percentile intervals
             (--ci-level 0.90): whole water years are resampled with
             replacement and the windows refitted in each replicate.

Run
  python examples/flood_example.py
  python examples/flood_example.py --outdir examples/output/flood/

Outputs in --outdir (default ./mevpy_output/flood/)
  independent_peaks.csv   date, discharge, index (row of the series), WY
  flood_quantiles.csv     per non-exceedance probability: median and 5-95 %
                          range over iterations of the MEV-Gamma quantile and
                          of the validation maxima
  flood_cdf.csv           median and 5-95 % range of the MEV-Gamma CDF
  flood_quantiles.pdf     the quantiles of flood_quantiles.csv
  flood_return_levels.csv return levels from all years with bootstrap intervals
  flood_return_levels.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                   # run without installing
from mevpy import FitError, GammaLMOM, InversionError, bootstrap_windowed, fit_windowed  # noqa: E402
from mevpy.flood import select_independent_peaks  # noqa: E402

DATA = ROOT / "data" / "USGS_01076500_daily_Q.csv"
TO_M3S = {"ft3/s": 0.3048 ** 3, "m3/s": 1.0}
Q_LABEL = "daily mean discharge [m$^3$/s]"


def read_daily(path):
    """Daily table in date order, with a ``date`` column."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df[["Year", "Month", "Day"]])
    return df.sort_values("date").reset_index(drop=True)


def select_peaks(df, drainage_area=622.0, area_units="mi2"):
    """Independent peaks with their water year."""
    peaks = select_independent_peaks(dates=df["date"], discharge=df["Daily_Avg_Q"],
                                     drainage_area=drainage_area, area_units=area_units)
    peaks["WY"] = df["WY"].to_numpy()[peaks["index"].to_numpy()]
    return peaks


def mev_gamma(fits, F, x):
    """MEV quantiles at ``F`` and CDF at ``x`` for every iteration.

    Returns arrays (n_iter, len(F)), (n_iter, len(x)) and the number of failed
    inversions; NaN where no window was fitted or the inversion failed.
    """
    n_iter = fits.blocks.shape[0]
    quantiles = np.full((n_iter, len(F)), np.nan)
    cdfs = np.full((n_iter, len(x)), np.nan)
    failed = 0
    for i in range(n_iter):
        try:
            model = fits.model(i, drop_failed=True)
        except FitError:
            continue
        cdfs[i] = model.cdf(x)
        for j, p in enumerate(F):
            try:
                quantiles[i, j] = model.ppf(p)
            except InversionError:
                failed += 1
    return quantiles, cdfs, failed


def band(a, prefix):
    lo, mid, hi = np.nanpercentile(a, [5, 50, 95], axis=0)
    return {f"{prefix}_median": mid, f"{prefix}_p05": lo, f"{prefix}_p95": hi}


def plot(q, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3), dpi=200)
    T = 1.0 / (1.0 - q.index.to_numpy())
    ax.fill_between(T, q["mev_p05"], q["mev_p95"], color="#FF2C00", alpha=0.2, lw=0)
    ax.plot(T, q["mev_median"], color="#FF2C00", label="MEV-Gamma, calibration samples (median, 5-95 %)")
    ax.plot(T, q["obs_median"], "k.", ms=3, label="validation maxima (median)")
    ax.set(xscale="log", xlabel="return period [years]", ylabel=Q_LABEL)
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_return_levels(boot, amax, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3), dpi=200)
    ax.fill_between(boot.return_periods, boot.lower, boot.upper, color="#FF2C00", alpha=0.2, lw=0)
    ax.plot(boot.return_periods, boot.estimate, color="#FF2C00",
            label=f"MEV-Gamma, all years ({boot.ci_level:.0%} bootstrap CI)")
    x = np.sort(amax)
    ax.plot((x.size + 1) / (x.size - np.arange(x.size)), x, "k.", ms=3, label="annual maxima")
    ax.set(xscale="log", xlabel="return period [years]", ylabel=Q_LABEL,
           xlim=(1, boot.return_periods.max() * 1.1))
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="MEV-Gamma flood example (A. Miniussi)")
    p.add_argument("--data", default=DATA, help=f"daily discharge CSV (default: data/{DATA.name})")
    p.add_argument("--outdir", default="mevpy_output/flood")
    p.add_argument("--area", type=float, default=622.0, help="drainage area")
    p.add_argument("--area-units", choices=("mi2", "km2"), default="mi2")
    p.add_argument("--units", choices=tuple(TO_M3S), default="ft3/s", help="discharge units of the data")
    p.add_argument("--n-cal", type=int, default=20, help="calibration years per iteration")
    p.add_argument("--window", type=int, default=5, help="years per estimation window")
    p.add_argument("--n-iter", type=int, default=1000)
    p.add_argument("--nboot", type=int, default=1000)
    p.add_argument("--ci-level", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=5)
    a = p.parse_args(argv)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Independent peaks
    df = read_daily(a.data)
    peaks = select_peaks(df, a.area, a.area_units)
    # converted after the selection: rounding could flip ties of its 75 % rule
    peaks["discharge"] *= TO_M3S[a.units]
    amax = df.groupby("WY")["Daily_Avg_Q"].max().to_numpy() * TO_M3S[a.units]
    peaks.to_csv(out / "independent_peaks.csv", index=False)
    print(f"{len(df)} days, {df['WY'].nunique()} water years, {len(peaks)} independent peaks")

    # 2. Gamma fits on random calibration samples, pooled over windows
    fits = fit_windowed(peaks["discharge"], peaks["WY"], GammaLMOM(), n_cal=a.n_cal, window=a.window,
                        n_iter=a.n_iter, random_state=a.seed, block_index=np.unique(df["WY"]))
    print(f"{fits.status.size} windows, {fits.n_skipped} skipped")

    # 3. MEV-Gamma quantiles and CDF
    n_val = fits.validation_maxima.shape[1]
    F = np.arange(1, n_val + 1) / (n_val + 1)            # Weibull plotting positions
    x = np.linspace(0, amax.max() * 1.1, 400)
    quantiles, cdfs, failed = mev_gamma(fits, F, x)
    print(f"failed quantile inversions: {failed}")
    q = pd.DataFrame({**band(quantiles, "mev"), **band(np.sort(fits.validation_maxima, axis=1), "obs")},
                     index=pd.Index(F, name="F"))
    q.to_csv(out / "flood_quantiles.csv")
    pd.DataFrame(band(cdfs, "cdf"), index=pd.Index(x, name="x")).to_csv(out / "flood_cdf.csv")
    plot(q, out / "flood_quantiles.pdf")
    print("Quantiles [m3/s]:")
    print(q.iloc[[n_val // 2, int(0.9 * n_val), n_val - 1]].round(1).to_string())

    # 4. Return levels from all years, with bootstrap intervals
    T = np.array([2, 5, 10, 20, 50, 100, 200])
    boot = bootstrap_windowed(peaks["discharge"], peaks["WY"], GammaLMOM(), T, window=a.window,
                              n_boot=a.nboot, ci_level=a.ci_level, random_state=a.seed,
                              block_index=np.unique(df["WY"]))
    s = boot.summary()
    s.to_csv(out / "flood_return_levels.csv")
    plot_return_levels(boot, amax, out / "flood_return_levels.pdf")
    print(f"\nReturn levels [m3/s], {a.ci_level:.0%} bootstrap CI ({a.nboot} replicates):")
    print(s.round(1).to_string())
    print(f"failed replicate estimates: {len(boot.failures())}")
    print(f"Results written to {out.resolve()}")


if __name__ == "__main__":
    main()
