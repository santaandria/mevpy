"""Gamma distribution fitted by L-moments, for flood peaks.

The MEV-Gamma model of flood peaks, with L-moment estimation, was contributed by
Arianna Miniussi.

Parameters follow scipy with the location fixed at 0:

    F(x; a, scale) = P(a, x / scale),   x >= 0   (mean = a * scale),

P being the regularised lower incomplete gamma function.  theta = (a, scale).

L-moment estimator (Hosking 1990): l1 = a scale and
l2 / l1 = Gamma(a + 1/2) / (sqrt(pi) Gamma(a + 1)).  The second equation is
solved for a with Hosking's rational approximation; the relative error of a is
below 7e-5 (checked for 1e-3 <= a <= 1e3).
"""
from __future__ import annotations

import numpy as np
from scipy import special as sc

from .gev import _sample_lmoments
from .ordinary import OrdinaryDistribution


class GammaLMOM(OrdinaryDistribution):
    """Gamma(shape a, scale) with location 0, fitted by L-moments.

    theta = (a, scale).  ``fit`` raises if the sample has fewer than 4 events
    or its L-moments are invalid for a Gamma, i.e. not 0 < l2 < l1 (e.g. all
    events equal).
    """

    name = "gamma_lmom"
    param_names = ("a", "scale")
    min_events = 4

    def fit(self, sample):
        x = np.asarray(sample, dtype=float)
        if x.size < self.min_events:
            raise ValueError(f"L-moment Gamma fit needs >= {self.min_events} events, got {x.size}")
        if np.all(x == x[0]):
            raise ValueError("invalid L-moments (all events equal)")
        l1, l2, _ = _sample_lmoments(x)
        if not 0 < l2 < l1:
            raise ValueError(f"invalid L-moments for a Gamma: l1={l1}, l2={l2}")
        cv = l2 / l1
        if cv < 0.5:
            z = np.pi * cv ** 2
            a = (1.0 - 0.3080 * z) / (z * (1.0 + z * (-0.05812 + 0.01765 * z)))
        else:
            z = 1.0 - cv
            a = z * (0.7213 - 0.5947 * z) / (1.0 + z * (-2.1817 + 1.2113 * z))
        return float(a), float(l1 / a)

    def _z(self, x, scale):
        return np.maximum(np.asarray(x, dtype=float), 0.0) / scale

    def cdf(self, x, a, scale):
        return sc.gammainc(a, self._z(x, scale))

    def logcdf(self, x, a, scale):
        z = self._z(x, scale)
        sf = sc.gammaincc(a, z)                       # accurate in the upper tail
        with np.errstate(divide="ignore"):
            return np.where(sf < 0.5, np.log1p(-sf), np.log(sc.gammainc(a, z)))

    def ppf(self, p, a, scale):
        return scale * sc.gammaincinv(a, p)

    def isf(self, s, a, scale):
        return scale * sc.gammainccinv(a, s)

    def support(self, a, scale):
        shape = np.broadcast(np.asarray(a), np.asarray(scale)).shape
        return np.zeros(shape), np.full(shape, np.inf)
