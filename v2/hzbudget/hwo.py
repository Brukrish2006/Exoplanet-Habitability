"""Single-visit detectability of an Earth-size planet for a direct-imaging survey.

For a circular orbit of semi-major axis a around a star at distance d, with
isotropic orbit orientation and uniform orbital phase, a planet is counted as
detectable when its projected separation exceeds the inner working angle (IWA)
and its reflected-light contrast exceeds a floor C_min:

    s >= IWA * d                      s = a sqrt(cos^2 phi + sin^2 phi cos^2 i)
    A_g Phi(beta) (R_p / a)^2 >= C_min
    cos beta = sin phi sin i,         Phi(beta) = [sin beta + (pi - beta) cos beta] / pi  (Lambert)

The completeness c(a) is the fraction of orientations and phases that pass
both. It depends on two numbers only, x = IWA d / a and y = C_min a^2 / (A_g R_p^2),
so it is tabulated once on an (x, y) grid. This is the geometric part of a
yield calculation (Brown 2004-style completeness); it leaves out exposure
time, exozodiacal light and revisits.
"""
from __future__ import annotations

import numpy as np

R_EARTH_AU = 6.371e6 / 1.495978707e11
A_GEOM = 0.2           # geometric albedo of an exoEarth candidate (Stark et al. 2024 baseline)


def lambert(beta):
    return (np.sin(beta) + (np.pi - beta) * np.cos(beta)) / np.pi


class Completeness:
    def __init__(self, n=400000, seed=1, nx=301, ny=301):
        rng = np.random.default_rng(seed)
        cosi = rng.uniform(-1, 1, n)
        sini = np.sqrt(1 - cosi ** 2)
        phi = rng.uniform(0, 2 * np.pi, n)
        u = np.sqrt(np.cos(phi) ** 2 + np.sin(phi) ** 2 * cosi ** 2)      # s / a
        beta = np.arccos(np.clip(np.sin(phi) * sini, -1, 1))
        ph = lambert(beta)                                                  # 0..1
        # c(x, y) = P(u >= x and ph >= y) on a grid; u and ph lie in [0, 1]
        self.x = np.linspace(0, 1, nx)
        self.y = np.linspace(0, 1, ny)
        h, _, _ = np.histogram2d(u, ph, bins=[np.append(self.x, 1.0 + 1e-9)[0:], np.append(self.y, 1.0 + 1e-9)[0:]])
        # h[i, j] counts samples with x_i <= u < x_{i+1}, y_j <= ph < y_{j+1}; reverse cumulative sums
        c = h[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1] / n
        self.c = np.vstack([c, np.zeros((1, c.shape[1]))])[:nx, :ny]

    def __call__(self, x, y):
        """Completeness at thresholds x = IWA d / a and y = C_min a^2 / (A_g R_p^2)."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        out = np.zeros(x.shape)
        ok = (x < 1) & (y < 1)
        xi = np.clip(x[ok], 0, 1) * (len(self.x) - 1)
        yi = np.clip(y[ok], 0, 1) * (len(self.y) - 1)
        i0, j0 = np.floor(xi).astype(int), np.floor(yi).astype(int)
        i1, j1 = np.minimum(i0 + 1, len(self.x) - 1), np.minimum(j0 + 1, len(self.y) - 1)
        fx, fy = xi - i0, yi - j0
        c = self.c
        out[ok] = ((1 - fx) * (1 - fy) * c[i0, j0] + fx * (1 - fy) * c[i1, j0]
                   + (1 - fx) * fy * c[i0, j1] + fx * fy * c[i1, j1])
        return out

    def of_orbit(self, a_au, d_pc, iwa_mas, cmin, rp_earth=1.0, ag=A_GEOM):
        x = (iwa_mas / 1000.0) * d_pc / a_au
        y = cmin * a_au ** 2 / (ag * (rp_earth * R_EARTH_AU) ** 2)
        return self(x, y)
