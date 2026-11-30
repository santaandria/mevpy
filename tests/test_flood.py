"""Flood peaks, Gamma L-moment fit, windowed fits and the flood example.

The regression tests compare with results of the original code contributed by
A. Miniussi, stored in ``tests/reference/gamma_flood.npz`` without using mevpy.

Tolerances
  exact        integers, selected positions, draws, and maxima (copied values).
  RTOL_FIT     1e-12: same formulas, sums ordered differently (~1e-15 seen).
               1e-9 for the synthetic samples, where 1 - l2/l1 or l2 loses
               digits by cancellation (1.7e-10 seen for a = 0.05).
  ATOL_CDF     1e-12: same formula through logarithms (~1e-15 seen).
  RTOL_Q       1e-8: fsolve of the original stops at xtol = 1.49e-8 (relative
               step); its residuals here are < 1e-13 (checked below).
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from mevpy import (MEVD, FitError, GammaLMOM, WeibullPWM, bootstrap,  # noqa: E402
                   bootstrap_windowed, fit_windowed)
from mevpy.flood import select_independent_peaks  # noqa: E402

REFERENCE = ROOT / "tests" / "reference" / "gamma_flood.npz"
DATA = ROOT / "data" / "USGS_01076500_daily_Q.csv"
needs_reference = unittest.skipUnless(REFERENCE.exists() and DATA.exists(),
                                      "reference results or USGS data not available")
RTOL_FIT, ATOL_CDF, RTOL_Q = 1e-12, 1e-12, 1e-8


class _Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(REFERENCE) as f:
            cls.ref = {k: f[k] for k in f.files}
        import flood_example
        cls.example = flood_example
        cls.df = flood_example.read_daily(DATA)
        cls.peaks = flood_example.select_peaks(cls.df)

    def check_fits(self, fits, tag, n_iter=None):
        r, sel = self.ref, slice(n_iter)
        np.testing.assert_array_equal(fits.n[sel], r[f"{tag}_n"])
        np.testing.assert_array_equal(fits.validation_maxima[sel], r[f"{tag}_val_maxima"])
        # NaN in the same places (assert_allclose checks it)
        np.testing.assert_allclose(fits.params[sel, :, 0], r[f"{tag}_shapes"], rtol=RTOL_FIT)
        np.testing.assert_allclose(fits.params[sel, :, 1], r[f"{tag}_scales"], rtol=RTOL_FIT)
        self.assertEqual(fits.n_skipped, int(r[f"{tag}_skipped"]))


@needs_reference
class TestPeaksRegression(_Reference):
    def test_example_peaks(self):
        r = self.ref
        np.testing.assert_array_equal(self.peaks["index"], r["ex_peak_index"])
        np.testing.assert_array_equal(self.peaks["discharge"], r["ex_peak_discharge"])
        np.testing.assert_array_equal(self.peaks["WY"], r["ex_peak_wy"])
        self.assertEqual(self.peaks["date"].dt.strftime("%Y-%m-%d").tolist(), r["ex_peak_date"].tolist())

    def test_other_settings(self):
        import pandas as pd
        t, q = pd.DatetimeIndex(self.df["date"]), self.df["Daily_Avg_Q"].to_numpy()
        for tag, kw in (("km2", dict(drainage_area=622.0)),
                        ("km2b", dict(drainage_area=1611.0, area_units="km2")),
                        ("drop50", dict(drainage_area=622.0, area_units="mi2", min_drop_ratio=0.5)),
                        ("days20", dict(drainage_area=622.0, area_units="mi2", n_days=20.0)),
                        ("small", dict(drainage_area=0.5, area_units="mi2")),
                        ("km2edge", dict(drainage_area=2845.0, area_units="km2"))):
            with self.subTest(tag):
                np.testing.assert_array_equal(select_independent_peaks(t, q, **kw)["index"],
                                              self.ref[f"peaks_{tag}"])

    def test_missing_values(self):
        import pandas as pd
        q = self.df["Daily_Avg_Q"].to_numpy(float, copy=True)
        q[self.ref["peaks_nan_mask"]] = np.nan
        res = select_independent_peaks(pd.DatetimeIndex(self.df["date"]), q, 622.0, "mi2")
        # Intended difference from the original (gap edges): two edges of a gap that are
        # lower than the next observed day are no longer peaks, and a peak that one of
        # them suppressed, present in the complete series, is selected.
        got, ref = set(res["index"]), set(self.ref["peaks_nan"])
        self.assertEqual((ref - got, got - ref), ({16989, 23266}, {16983}))
        obs = np.flatnonzero(~np.isnan(q))
        for i, is_peak in ((16989, False), (23266, False), (16983, True)):
            k = np.searchsorted(obs, i)
            self.assertEqual(q[i] >= max(q[obs[k - 1]], q[obs[k + 1]]), is_peak)
        self.assertIn(16983, self.ref["ex_peak_index"])


@needs_reference
class TestGammaRegression(_Reference):
    def test_lmoment_fit_and_parameter_convention(self):
        r = self.ref                                        # reference order: a, loc, scale
        samples = np.split(r["gam_data"], np.cumsum(r["gam_len"])[:-1])
        got = np.array([GammaLMOM().fit(s) for s in samples])
        np.testing.assert_allclose(got, r["gam_params"][:, [0, 2]], rtol=1e-9)
        self.assertTrue(np.all(r["gam_params"][:, 1] == 0))  # loc = 0 in the original too
        np.testing.assert_allclose(GammaLMOM().cdf(r["gam_x"], 0.7, 5.0), r["gam_cdf"], atol=ATOL_CDF)

    def mixture(self):
        r = self.ref
        return MEVD(GammaLMOM(), np.arange(4), r["mix_n"], np.c_[r["mix_shape"], r["mix_scale"]])

    def test_mev_cdf_and_quantile(self):
        r, m = self.ref, self.mixture()
        np.testing.assert_allclose(m.cdf(r["mix_x"]), r["mix_cdf"], atol=ATOL_CDF)
        self.assertFalse(r["mix_flags"].any())
        np.testing.assert_allclose(m.ppf(r["mix_F"]), r["mix_quantile"], rtol=RTOL_Q)

    def test_no_initial_guess_needed(self):
        # with x0 = 5e5 the original flags every quantile and returns non-roots
        r, m = self.ref, self.mixture()
        self.assertTrue(r["bad_flags"].all())
        self.assertTrue(np.all(np.abs(m.cdf(r["bad_quantile"]) - r["mix_F"]) > 1e-3))
        np.testing.assert_allclose(m.cdf(m.ppf(r["mix_F"])), r["mix_F"], rtol=1e-9)


@needs_reference
class TestWindowsRegression(_Reference):
    def run_fit(self, n_iter=20, random_state=5, **kw):
        return fit_windowed(self.peaks["discharge"], self.peaks["WY"], GammaLMOM(), n_iter=n_iter,
                            random_state=random_state, **kw)

    def test_window_lengths_and_seeds(self):
        self.check_fits(self.run_fit(n_cal=20, window=1, min_events=14), "w1")
        self.check_fits(self.run_fit(n_cal=30, window=10, random_state=11), "w10")
        self.check_fits(self.run_fit(n_cal=20, window=20, random_state=0), "wall")
        self.check_fits(self.run_fit(n_cal=20, window=2, min_events=28), "skip")
        self.check_fits(self.run_fit(n_cal=75, window=5), "allcal")
        self.check_fits(self.run_fit(n_cal=20, window=1, min_events=1, random_state=2), "lowmin")

    def test_skipped_windows_are_exercised(self):
        for tag in ("w1", "skip", "sparse1", "sparse2"):
            self.assertGreater(int(self.ref[f"{tag}_skipped"]), 0)

    def test_sparse_record_failed_fits(self):
        q, yr = self.ref["sparse_q"], self.ref["sparse_yr"]      # unsorted rows
        for tag, w in (("sparse1", 1), ("sparse2", 2)):
            fits = fit_windowed(q, yr, GammaLMOM(), n_cal=10, window=w, n_iter=30, random_state=5,
                                min_events=2)
            self.check_fits(fits, tag)
            reasons = fits.failures()["status"]
            self.assertEqual(len(reasons), fits.n_skipped)
            self.assertTrue(reasons.str.contains("fit_error").any())

    def test_qq(self):
        fits = self.run_fit(n_cal=20, window=5, return_qq=True)
        self.check_fits(fits, "qq")
        np.testing.assert_array_equal([e.size for e, _ in fits.qq], self.ref["qq_len"])
        np.testing.assert_allclose(np.concatenate([e for e, _ in fits.qq]), self.ref["qq_est"], rtol=1e-10)
        np.testing.assert_array_equal(np.concatenate([o for _, o in fits.qq]), self.ref["qq_emp"])


@needs_reference
class TestExampleRegression(_Reference):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.fits = fit_windowed(cls.peaks["discharge"], cls.peaks["WY"], GammaLMOM(), n_cal=20,
                                window=5, n_iter=1000, random_state=5,
                                block_index=np.unique(cls.df["WY"]))

    def test_fits_all_iterations(self):
        self.check_fits(self.fits, "ex", n_iter=50)
        np.testing.assert_allclose(self.fits.params.sum(axis=1)[:, 0], self.ref["ex_shapes_rowsum"], rtol=RTOL_FIT)
        np.testing.assert_allclose(self.fits.params.sum(axis=1)[:, 1], self.ref["ex_scales_rowsum"], rtol=RTOL_FIT)
        np.testing.assert_array_equal(self.fits.n.sum(axis=1), self.ref["ex_n_rowsum"])
        np.testing.assert_allclose(self.fits.validation_maxima.sum(axis=1), self.ref["ex_val_maxima_rowsum"], rtol=1e-14)

    def test_quantiles_and_cdf(self):
        r, n = self.ref, 50
        F = np.arange(1, self.fits.validation_maxima.shape[1] + 1)
        np.testing.assert_array_equal(F / (F.size + 1), r["ex_F"])
        x = np.linspace(0, self.df.groupby("WY")["Daily_Avg_Q"].max().max() * 1.1, 400)
        np.testing.assert_allclose(x, r["ex_x"], rtol=1e-15)
        self.assertFalse(r["ex_flags"].any())
        q, c, failed = self.example.mev_gamma(
            fit_windowed(self.peaks["discharge"], self.peaks["WY"], GammaLMOM(), n_iter=n, random_state=5),
            r["ex_F"], r["ex_x"])
        self.assertEqual(failed, 0)
        np.testing.assert_allclose(q, r["ex_quantiles"], rtol=RTOL_Q)
        np.testing.assert_allclose(c, r["ex_cdfs"], atol=ATOL_CDF)
        # the original's quantiles are roots of our H (so RTOL_Q is not hiding anything)
        for i in range(n):
            np.testing.assert_allclose(self.fits.model(i).cdf(r["ex_quantiles"][i]), r["ex_F"], atol=1e-10)

    def test_cdf_all_iterations(self):
        c = np.array([self.fits.model(i).cdf(self.ref["ex_x"]).sum() for i in range(1000)])
        np.testing.assert_allclose(c, self.ref["ex_cdfs_rowsum"], atol=400 * ATOL_CDF)

    def test_script_runs_from_any_directory(self):
        import os
        import contextlib
        import io
        import tempfile
        import pandas as pd
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.example.main(["--n-iter", "5", "--nboot", "20", "--outdir", "out"])
            finally:
                os.chdir(cwd)
            out = Path(tmp) / "out"
            for name in ("independent_peaks.csv", "flood_quantiles.csv", "flood_cdf.csv",
                         "flood_quantiles.pdf", "flood_return_levels.csv", "flood_return_levels.pdf"):
                self.assertTrue((out / name).stat().st_size > 0)
            peaks = pd.read_csv(out / "independent_peaks.csv")
            np.testing.assert_array_equal(peaks["index"], self.ref["ex_peak_index"])
            # outputs in m3/s, from data (and reference) in ft3/s
            np.testing.assert_allclose(peaks["discharge"], self.ref["ex_peak_discharge"] * 0.3048 ** 3, rtol=1e-12)


class TestPeaks(unittest.TestCase):
    def test_separation_and_drop(self):
        import pandas as pd
        t = pd.date_range("2000-01-01", periods=60)
        q = np.full(60, 10.0)
        q[10], q[14], q[40] = 100.0, 90.0, 50.0             # 4 days apart: not independent
        q[30:40] = 40.0                                      # plateau before the third peak
        q[25] = 49.0
        res = select_independent_peaks(t, q, 1.0, "mi2")     # theta = 5 days
        self.assertEqual(res["index"].tolist(), [10, 25, 40])
        q[26:40] = 48.0                                      # discharge stays > 0.75 * 49
        res = select_independent_peaks(t, q, 1.0, "mi2")
        self.assertEqual(res["index"].tolist(), [10, 40])

    def test_gap_edges(self):
        import pandas as pd
        t = pd.date_range("2000-01-01", periods=60)
        q = np.linspace(1.0, 50.0, 60)
        q[40:45] = np.nan                                    # rise with a gap: no peak
        self.assertEqual(len(select_independent_peaks(t, q, 1.0, "mi2")), 0)
        q = np.full(60, 10.0)
        q[30], q[31] = 100.0, np.nan                         # a real peak next to a gap
        self.assertEqual(select_independent_peaks(t, q, 1.0, "mi2")["index"].tolist(), [30])

    def test_dates_index_is_ignored(self):
        import pandas as pd
        t = pd.date_range("2000-01-01", periods=60)
        q = np.full(60, 10.0)
        q[20], q[45] = 100.0, 80.0
        ref = select_independent_peaks(t, q, 1.0, "mi2")
        self.assertEqual(ref["index"].tolist(), [20, 45])
        for index in (np.arange(60), np.arange(60)[::-1], np.arange(1000, 1060), t):
            res = select_independent_peaks(pd.Series(t, index=index), q, 1.0, "mi2")
            self.assertEqual(res["date"].tolist(), ref["date"].tolist())
            self.assertEqual(res["index"].tolist(), ref["index"].tolist())

    def test_bad_units(self):
        import pandas as pd
        with self.assertRaises(ValueError):
            select_independent_peaks(pd.date_range("2000", periods=3), np.array([1.0, 2.0, 1.0]), 1.0, "ha")


class TestGammaLMOM(unittest.TestCase):
    def test_scipy_convention(self):
        d, x = GammaLMOM(), np.array([-1.0, 0.0, 0.5, 4.0, 80.0])
        np.testing.assert_allclose(d.cdf(x, 0.7, 5.0), stats.gamma.cdf(x, 0.7, loc=0, scale=5.0), atol=1e-14)
        p = np.array([0.01, 0.5, 0.999])
        np.testing.assert_allclose(d.ppf(p, 0.7, 5.0), stats.gamma.ppf(p, 0.7, scale=5.0), rtol=1e-12)
        np.testing.assert_allclose(d.isf(p, 0.7, 5.0), stats.gamma.isf(p, 0.7, scale=5.0), rtol=1e-12)
        np.testing.assert_allclose(np.exp(d.logcdf(x[1:], 0.7, 5.0)), d.cdf(x[1:], 0.7, 5.0), rtol=1e-13)
        self.assertAlmostEqual(-d.logcdf(250.0, 0.7, 5.0) / stats.gamma.sf(250.0, 0.7, scale=5.0), 1.0, places=9)

    def test_recovers_lmoments(self):
        # fitted (a, scale) reproduce l1 exactly and l2 to the approximation's accuracy
        from mevpy.gev import _sample_lmoments
        for a in (0.3, 1.0, 3.0, 40.0):
            x = np.random.default_rng(1).gamma(a, 10.0, 200)
            ah, s = GammaLMOM().fit(x)
            l1, l2, _ = _sample_lmoments(x)
            self.assertAlmostEqual(ah * s / l1, 1.0, places=12)
            l2_fit = s * np.exp(gammaln(ah + 0.5) - gammaln(ah)) / np.sqrt(np.pi)
            self.assertLess(abs(l2_fit / l2 - 1), 7e-5)

    def test_invalid_samples(self):
        for bad in ([1.0, 2.0, 3.0], np.full(8, 3.3), [-5.0, -1.0, 1.0, 2.0]):
            with self.assertRaises(ValueError):
                GammaLMOM().fit(bad)

    def test_in_mevd(self):
        rng = np.random.default_rng(4)
        v, b = rng.gamma(1.2, 9.0, 300), np.repeat(np.arange(10), 30)
        m = MEVD.fit(v, b, GammaLMOM())
        self.assertEqual(list(m.to_frame().columns), ["block", "n", "a", "scale"])
        T = np.array([2.0, 100.0, 1e6])
        np.testing.assert_allclose(m.sf(m.return_level(T)), 1 / T, rtol=1e-6)


class TestWindows(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = rng.integers(8, 20, 24)
        self.v = rng.gamma(1.5, 20.0, n.sum())
        self.b = np.repeat(1990 + np.arange(24), n)

    def fit(self, dist=None, **kw):
        kw = {**dict(n_cal=10, window=5, n_iter=6, random_state=1), **kw}
        return fit_windowed(self.v, self.b, dist or GammaLMOM(), **kw)

    def test_windows_pool_their_blocks_only(self):
        f = self.fit()
        for i in range(6):
            for w in (0, 5):
                blocks = f.blocks[i, w:w + 5]
                theta = GammaLMOM().fit(self.v[np.isin(self.b, blocks)])
                np.testing.assert_allclose(f.params[i, w:w + 5], np.tile(theta, (5, 1)), rtol=1e-12)
                np.testing.assert_array_equal(f.n[i, w:w + 5], [np.sum(self.b == y) for y in blocks])
            self.assertEqual(np.unique(f.blocks[i]).size, 10)                     # without replacement
            self.assertEqual(set(f.blocks[i]) | set(f.validation_blocks[i]), set(self.b))
            np.testing.assert_array_equal(f.validation_maxima[i],
                                          [self.v[self.b == y].max() for y in f.validation_blocks[i]])

    def test_random_state(self):
        a, b = self.fit(), self.fit(random_state=np.random.default_rng(1))
        np.testing.assert_array_equal(a.params, b.params)
        self.assertFalse(np.array_equal(a.blocks, self.fit(random_state=2).blocks))
        # more iterations extend the same sequence
        np.testing.assert_array_equal(self.fit(n_iter=9).blocks[:6], a.blocks)

    def test_other_distribution(self):
        f = self.fit(WeibullPWM(0.0))
        self.assertEqual(f.param_names, ("C", "W"))
        self.assertEqual(f.n_skipped, 0)
        self.assertAlmostEqual(f.model(0).cdf(f.model(0).ppf(0.9)), 0.9, places=10)

    def test_failed_windows_are_reported(self):
        f = self.fit(min_events=10 ** 6)
        self.assertEqual(f.n_skipped, 12)
        self.assertTrue((f.failures()["status"] == "too_few_events").all())
        for kw in ({}, {"drop_failed": True}):
            with self.assertRaises(FitError):
                f.model(0, **kw)
        f = self.fit()
        f.status[0, 1], f.params[0, 5:] = "too_few_events", np.nan
        with self.assertRaisesRegex(FitError, "1 of 2 windows"):
            f.model(0)
        self.assertEqual(f.model(0, drop_failed=True).n_blocks, 5)

    def test_invalid_input(self):
        for kw in (dict(n_cal=10, window=3), dict(window=0), dict(n_cal=0), dict(n_cal=30, window=5)):
            with self.assertRaises(ValueError):
                self.fit(**kw)
        with self.assertRaisesRegex(ValueError, "missing observations"):
            fit_windowed(np.r_[self.v, np.nan], np.r_[self.b, 1990], GammaLMOM())
        with self.assertRaisesRegex(FitError, "zero-event"):
            self.fit(block_index=1990 + np.arange(25))


class TestBootstrapWindowed(unittest.TestCase):
    T = [2.0, 10.0, 100.0]

    def setUp(self):
        rng = np.random.default_rng(3)
        self.n = rng.integers(8, 20, 20)
        self.v = rng.gamma(1.5, 20.0, self.n.sum())
        self.b = np.repeat(1990 + np.arange(20), self.n)

    def boot(self, **kw):
        kw = {**dict(window=5, n_boot=40, random_state=1), **kw}
        return bootstrap_windowed(self.v, self.b, GammaLMOM(), self.T, **kw)

    def by_hand(self, order):
        """Return levels of the years ``order``, written out step by step."""
        theta = []
        for w in range(0, 20, 5):
            pooled = np.concatenate([self.v[self.b == 1990 + j] for j in order[w:w + 5]])
            theta += [GammaLMOM().fit(pooled)] * 5
        return MEVD(GammaLMOM(), order, self.n[order], theta).return_level(self.T)

    def test_replicates_draw_window_refit(self):
        r = self.boot()
        np.testing.assert_array_equal(r.indices, np.random.default_rng(1).integers(0, 20, (40, 20)))
        self.assertTrue(any(np.unique(row).size < 20 for row in r.indices))     # with replacement
        for b in range(40):
            np.testing.assert_allclose(r.replicates[b], self.by_hand(r.indices[b]), rtol=1e-12)
        np.testing.assert_allclose(r.estimate, self.by_hand(np.arange(20)), rtol=1e-12)
        self.assertTrue(r.valid.all())

    def test_percentile_interval(self):
        r = self.boot(n_boot=200, ci_level=0.8)
        np.testing.assert_array_equal(r.lower, np.percentile(r.replicates, 10, axis=0))
        np.testing.assert_array_equal(r.upper, np.percentile(r.replicates, 90, axis=0))
        self.assertEqual(r.ci_status.tolist(), ["ok"] * 3)

    def test_window_one_equals_bootstrap(self):
        r = self.boot(window=1)
        s = bootstrap(MEVD.fit(self.v, self.b, GammaLMOM()), self.T, n_boot=40, random_state=1)
        for name in ("estimate", "replicates", "lower", "upper", "indices"):
            np.testing.assert_array_equal(getattr(r, name), getattr(s, name))

    def test_spread_is_larger_than_without_refitting(self):
        fits = fit_windowed(self.v, self.b, GammaLMOM(), n_cal=20, n_iter=1, random_state=0)
        m = fits.model(0)
        unmarked = MEVD(m.distribution, m.blocks, m.n, m.params)
        pairs = bootstrap(unmarked, [100], n_boot=200, random_state=0).replicates.std()
        self.assertGreater(bootstrap_windowed(self.v, self.b, GammaLMOM(), [100], n_boot=200,
                                              random_state=0).replicates.std(), 1.3 * pairs)

    def test_bootstrap_rejects_windowed_models(self):
        fits = fit_windowed(self.v, self.b, GammaLMOM(), n_cal=10, n_iter=2, random_state=0)
        m = fits.model(0)
        self.assertEqual(m.window, 5)
        for model in (m, m._take([0, 1, 2]), MEVD(m.distribution, m.blocks, m.n, m.params, window=5)):
            with self.assertRaisesRegex(ValueError, "bootstrap_windowed"):
                bootstrap(model, self.T, n_boot=5)
        one = fit_windowed(self.v, self.b, GammaLMOM(), n_cal=10, window=1, n_iter=1, random_state=0)
        bootstrap(one.model(0), self.T, n_boot=5)                              # block-by-block fits
        self.assertEqual(MEVD.fit(self.v, self.b, GammaLMOM()).window, 1)
        for bad in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                MEVD(m.distribution, m.blocks, m.n, m.params, window=bad)

    def test_failures_reported(self):
        # one year holds most events: a replicate without it has windows below min_events
        n = np.r_[60, np.full(9, 4)]
        v = np.random.default_rng(0).gamma(1.5, 20.0, n.sum())
        b = np.repeat(np.arange(10), n)
        with self.assertRaisesRegex(FitError, "too_few_events"):
            bootstrap_windowed(v, b, GammaLMOM(), [10], window=5, n_boot=5, min_events=30)
        r = bootstrap_windowed(v, b, GammaLMOM(), [10], window=10, n_boot=100, min_events=50,
                               random_state=0)
        failed = ~(r.indices == 0).any(axis=1)                        # 40 events only
        self.assertTrue(0 < failed.sum() < 100)
        np.testing.assert_array_equal(~r.valid[:, 0], failed)
        self.assertTrue(np.isnan(r.replicates[failed]).all())
        self.assertTrue(r.failures()["status"].str.contains("too_few_events").all())
        self.assertEqual(r.ci_status[0], "insufficient_valid_fraction")

    def test_invalid_input(self):
        for kw in (dict(window=3), dict(window=0), dict(window=2.5), dict(n_boot=-1), dict(ci_level=1.0)):
            with self.assertRaises(ValueError):
                self.boot(**kw)
        with self.assertRaises(ValueError):
            bootstrap_windowed(self.v, self.b, GammaLMOM(), [1.0])


if __name__ == "__main__":
    unittest.main()
