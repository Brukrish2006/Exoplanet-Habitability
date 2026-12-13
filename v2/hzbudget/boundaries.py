"""Published habitable-zone boundaries, one function per boundary.

Every coefficient here is copied from the source named next to it. Nothing
is fitted or tuned in this module. All S_eff values are stellar fluxes in
units of the present solar constant at Earth.

Polynomial boundaries use the quartic form of Kopparapu et al. (2013):
    S_eff(Teff) = S_sun + a T + b T^2 + c T^3 + d T^4,  T = Teff - 5780 K.

Sources
-------
K13  Kopparapu et al. 2013, ApJ 765, 131, coefficients from the erratum,
     ApJ 770, 82 (corrected Table 3). Valid 2600-7200 K.
K14  Kopparapu et al. 2014, ApJL 787, L29, Table 1 (coefficients as in the
     authors' hzcalc.py). Valid 2600-7200 K; runaway limit for 0.1, 1, 5 M_E.
HM26 Haqq-Misra, Wolf & Kopparapu 2026, ApJ 1011, 253 (ExoColumn), Table 1.
     Valid 2000-7200 K. Solar runaway limits for 0.1, 1, 5 M_E from their
     Section 4 text: 0.998, 1.072, 1.141.
L13  Leconte et al. 2013, Nature 504, 268: 3-D runaway threshold of about
     375 W/m^2 mean insolation versus 341 W/m^2 for present Earth.
K17  Kopparapu et al. 2017, ApJ 845, 5, Table 1: last converged 3-D
     solutions for synchronously rotating planets, 2600-4500 K.
T23  Turbet et al. 2023, A&A 679, A126, Table 2: water condensation limit
     as a present-day flux for system ages 0.5, 1, 4.5 and 10 Gyr.
"""
from __future__ import annotations

import numpy as np

TSUN = 5780.0

# ---------------------------------------------------------------- coefficients
# (S_sun, a, b, c, d)
K13 = {
    "recent_venus": (1.7763, 1.4335e-4, 3.3954e-9, -7.6364e-12, -1.1950e-15),
    "runaway":      (1.0385, 1.2456e-4, 1.4612e-8, -7.6345e-12, -1.7511e-15),
    "moist":        (1.0146, 8.1884e-5, 1.9394e-9, -4.3618e-12, -6.8260e-16),
    "max_gh":       (0.3507, 5.9578e-5, 1.6707e-9, -3.0058e-12, -5.1925e-16),
    "early_mars":   (0.3207, 5.4471e-5, 1.5275e-9, -2.1709e-12, -3.8282e-16),
}
K14 = {
    "recent_venus": (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
    "runaway_1":    (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
    "runaway_5":    (1.188, 1.433e-4, 1.707e-8, -8.968e-12, -2.084e-15),
    "runaway_0.1":  (0.990, 1.209e-4, 1.404e-8, -7.418e-12, -1.713e-15),
    "max_gh":       (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
    "early_mars":   (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16),
}
HM26 = {
    "runaway": (1.0684, 9.1544e-5, 1.6309e-8, 1.7962e-12, 1.2497e-16),
    "moist":   (1.0636, 8.7628e-5, 5.7056e-9, -3.2355e-12, -5.3193e-16),
    "max_gh":  (0.3851, 7.1906e-5, 3.2723e-9, -3.2530e-12, -5.4811e-16),
}
HM26_MASS_SOLAR = {0.1: 0.998, 1.0: 1.072, 5.0: 1.141}

# ExoColumn per-mass runaway limits (S_eff), from the files
# reference/planet_mass/hz_mass_m{0.1,1,5}.npz of the public ExoColumn
# repository (commit 2a6b4f7; copies in data/exocolumn_reference/).
# Gravity g = 9.80616 M^0.375 m/s^2 and p_N2 = M^0.75 bar.
HM26_GRID_TEFF = np.array([2000., 2200., 2400., 2600., 3000., 3300., 3700.,
                           4000., 4500., 4800., 5780., 7200.])
HM26_GRID_RUNAWAY = {
    0.1: np.array([0.862861, 0.870630, 0.875136, 0.877130, 0.885645, 0.894382,
                   0.906229, 0.915737, 0.935836, 0.950539, 0.997647, 1.168733]),
    1.0: np.array([0.884562, 0.890951, 0.895236, 0.898386, 0.909525, 0.920579,
                   0.935801, 0.948334, 0.975646, 0.996735, 1.071978, 1.237044]),
    5.0: np.array([0.930707, 0.933230, 0.935587, 0.938518, 0.948908, 0.959806,
                   0.975485, 0.988563, 1.018766, 1.044033, 1.141391, 1.316968]),
}

L13_SOLAR_3D = 375.0 / 341.0           # = 1.0997

K17_TEFF = np.array([2600., 3000., 3300., 3700., 4000., 4500.])
K17_LAST_STABLE = np.array([0.992, 1.158, 1.250, 1.397, 1.470, 1.691])

T23_TEFF = np.arange(2300., 6501., 100.)
_nan = np.nan
T23_WCL = {  # columns of Table 2; NaN where the table is blank
    "zams": [0.772, 0.774, 0.777, 0.779, 0.782, 0.784, 0.787, 0.790, 0.793, 0.796,
             0.799, 0.803, 0.806, 0.810, 0.814, 0.817, 0.820, 0.824, 0.828, 0.832,
             0.838, 0.843, 0.849, 0.856, 0.863, 0.871, 0.879, 0.888, 0.896, 0.904,
             0.911, 0.919, 0.927, 0.935, 0.943, 0.951, 0.959, 0.968, 0.976, 0.984,
             0.992, 1.000, 1.008],
    0.5:    [_nan] * 6 + [0.787, 0.790, 0.793, 0.796, 0.799, 0.803, 0.806, 0.810,
             0.814, 0.817, 0.820, 0.824, 0.828, 0.832, 0.838, 0.843, 0.850, 0.858,
             0.866, 0.875, 0.884, 0.894, 0.903, 0.912, 0.922, 0.932, 0.943, 0.962,
             0.988, 1.014, 1.040, 1.071, 1.101, 1.130, 1.156, _nan, _nan],
    1.0:    [0.772, 0.774, 0.777, 0.779, 0.782, 0.784, 0.787, 0.790, 0.793, 0.796,
             0.800, 0.806, 0.831, 0.830, 0.824, 0.827, 0.831, 0.836, 0.843, 0.850,
             0.859, 0.867, 0.875, 0.885, 0.895, 0.905, 0.916, 0.929, 0.941, 0.953,
             0.971, 0.992, 1.014, 1.036, 1.066, 1.096, 1.126, 1.164, 1.203, 1.242,
             1.281, _nan, _nan],
    4.5:    [0.772, 0.774, 0.778, 0.781, 0.783, 0.784, 0.789, 0.792, 0.795, 0.800,
             0.816, 0.845, 0.858, 0.854, 0.849, 0.856, 0.863, 0.872, 0.884, 0.896,
             0.910, 0.923, 0.939, 0.957, 0.976, 0.995, 1.016, 1.046, 1.076, 1.105,
             1.134, 1.186, 1.241, 1.297, 1.354, 1.455, 1.565, 1.709] + [_nan] * 5,
    10.0:   [0.775, 0.778, 0.781, 0.783, 0.786, 0.788, 0.791, 0.795, 0.800, 0.808,
             0.838, 0.881, 0.880, 0.876, 0.875, 0.890, 0.905, 0.921, 0.942, 0.964,
             0.988, 1.011, 1.037, 1.075, 1.114, 1.155, 1.196, 1.240, 1.325, 1.412,
             1.499, 1.588] + [_nan] * 11,
}
T23_WCL = {k: np.array(v, float) for k, v in T23_WCL.items()}
for _k, _v in T23_WCL.items():
    assert len(_v) == len(T23_TEFF), (_k, len(_v))

VALID = {"K13": (2600., 7200.), "K14": (2600., 7200.), "HM26": (2000., 7200.),
         "K17": (2600., 4500.), "T23": (2300., 6500.)}


# ---------------------------------------------------------------- primitives
def poly(teff, coeffs):
    """Quartic Kopparapu form. teff in K, scalar or array."""
    t = np.asarray(teff, float) - TSUN
    s, a, b, c, d = coeffs
    return s + a * t + b * t**2 + c * t**3 + d * t**4


def _loginterp_mass(mass, m_nodes, v_nodes):
    """Interpolate values defined at planet masses m_nodes linearly in log M,
    clipped to the end nodes (no extrapolation)."""
    lm = np.log10(np.clip(np.asarray(mass, float), m_nodes[0], m_nodes[-1]))
    return np.interp(lm, np.log10(m_nodes), v_nodes)


# ---------------------------------------------------------------- inner edges
def k13_runaway(teff, mass=None):
    return poly(teff, K13["runaway"])


def k13_moist(teff, mass=None):
    return poly(teff, K13["moist"])


def k14_runaway(teff, mass=1.0):
    """K14 runaway limit, interpolated in log planet mass between the
    published 0.1, 1 and 5 M_E fits; masses outside are clipped."""
    teff = np.asarray(teff, float)
    mass = np.broadcast_to(np.asarray(mass, float), np.broadcast(teff, mass).shape)
    s01 = poly(teff, K14["runaway_0.1"])
    s1 = poly(teff, K14["runaway_1"])
    s5 = poly(teff, K14["runaway_5"])
    lm = np.log10(np.clip(mass, 0.1, 5.0))
    lo = lm <= 0.0
    w_lo = (lm - (-1.0)) / 1.0                 # 0 at 0.1, 1 at 1 M_E
    w_hi = lm / np.log10(5.0)                  # 0 at 1, 1 at 5 M_E
    return np.where(lo, s01 + w_lo * (s1 - s01), s1 + w_hi * (s5 - s1))


def hm26_mass_ratio(teff, mass=1.0):
    """S_runaway(M, Teff) / S_runaway(1 M_E, Teff) from the ExoColumn per-mass
    grid: linear in Teff (clipped to 2000-7200 K) and linear in log M
    (clipped to 0.1-5 M_E)."""
    teff = np.clip(np.asarray(teff, float), HM26_GRID_TEFF[0], HM26_GRID_TEFF[-1])
    m = np.array(sorted(HM26_GRID_RUNAWAY))
    ratios = np.array([np.interp(teff, HM26_GRID_TEFF,
                                 HM26_GRID_RUNAWAY[k] / HM26_GRID_RUNAWAY[1.0])
                       for k in m])                       # shape (3, ...)
    lm = np.log10(np.clip(np.asarray(mass, float), m[0], m[-1]))
    lnodes = np.log10(m)
    # piecewise-linear interpolation in log M between the three nodes
    w_hi = lm >= lnodes[1]
    f_lo = (lm - lnodes[0]) / (lnodes[1] - lnodes[0])
    f_hi = (lm - lnodes[1]) / (lnodes[2] - lnodes[1])
    lo = ratios[0] + f_lo * (ratios[1] - ratios[0])
    hi = ratios[1] + f_hi * (ratios[2] - ratios[1])
    return np.where(w_hi, hi, lo)


def hm26_runaway(teff, mass=1.0):
    """ExoColumn runaway: the published 1 M_E polynomial times the ratio of
    the per-mass grid runs (hm26_mass_ratio). At 1 M_E this is the polynomial
    itself."""
    return poly(teff, HM26["runaway"]) * hm26_mass_ratio(teff, mass)


def hm26_moist(teff, mass=None):
    return poly(teff, HM26["moist"])


def l13_3d_fast(teff, mass=None):
    """3-D runaway for a rapidly rotating Earth-like planet. Leconte et al.
    give the threshold for the Sun only (375 vs 341 W/m^2); we carry it to
    other stars with the Teff shape of the K13 runaway fit."""
    return poly(teff, K13["runaway"]) * (L13_SOLAR_3D / K13["runaway"][0])


def k17_3d_sync(teff, mass=None):
    """3-D inner edge (last converged solution) for synchronously rotating
    planets, linear in Teff between the K17 Table 1 cases. NaN outside
    2600-4500 K."""
    teff = np.asarray(teff, float)
    out = np.interp(teff, K17_TEFF, K17_LAST_STABLE)
    return np.where((teff >= K17_TEFF[0]) & (teff <= K17_TEFF[-1]), out, np.nan)


def t23_wcl(teff, age_gyr=4.5):
    """Water condensation limit as a present-day flux for a system of the
    given age, interpolated linearly in Teff and in log(age) between the
    Table 2 columns (0.5, 1, 4.5, 10 Gyr). Ages outside 0.5-10 Gyr are
    clipped. Where the table is blank (star already evolved) returns NaN."""
    teff, age = np.broadcast_arrays(np.asarray(teff, float), np.asarray(age_gyr, float))
    shape = teff.shape
    t, a = teff.ravel(), np.clip(age.ravel(), 0.5, 10.0)
    ages = np.array([0.5, 1.0, 4.5, 10.0])
    cols = np.vstack([np.interp(t, T23_TEFF, T23_WCL[x], left=np.nan, right=np.nan)
                      for x in ages])                     # (4, n)
    la, lages = np.log10(a), np.log10(ages)
    j = np.clip(np.searchsorted(lages, la, side="right") - 1, 0, 2)
    w = (la - lages[j]) / (lages[j + 1] - lages[j])
    idx = np.arange(t.size)
    lo, hi = cols[j, idx], cols[j + 1, idx]
    out = np.where(w <= 0, lo, np.where(w >= 1, hi, lo + w * (hi - lo)))
    return out.reshape(shape)


def wcl_inner(teff, age_gyr=4.5):
    """Inner edge for a planet that started with a steam atmosphere: it must
    lie below both the condensation limit and the 3-D runaway threshold
    (Turbet et al. 2023 recommend using the WCL alongside the usual inner
    edge)."""
    return np.fmin(t23_wcl(teff, age_gyr), l13_3d_fast(teff))


# ---------------------------------------------------------------- outer edges
def k14_max_greenhouse(teff):
    return poly(teff, K14["max_gh"])


def hm26_max_greenhouse(teff):
    return poly(teff, HM26["max_gh"])


# ---------------------------------------------------------------- registry
# key: (function, definition, model family, valid Teff range, needs)
INNER = {
    "K13-RG":   (k13_runaway,  "runaway",       "K13",  VALID["K13"]),
    "K13-MG":   (k13_moist,    "moist",         "K13",  VALID["K13"]),
    "K14-RG":   (k14_runaway,  "runaway",       "K14",  VALID["K14"]),
    "HM26-RG":  (hm26_runaway, "runaway",       "HM26", VALID["HM26"]),
    "HM26-MG":  (hm26_moist,   "moist",         "HM26", VALID["HM26"]),
    "3D-fast":  (l13_3d_fast,  "3-D fast rotator", "L13", VALID["K13"]),
    "3D-sync":  (k17_3d_sync,  "3-D synchronous",  "K17", VALID["K17"]),
    "WCL":      (wcl_inner,    "condensation",  "T23",  VALID["T23"]),
}
ONE_D = ["K13-RG", "K13-MG", "K14-RG", "HM26-RG", "HM26-MG"]
RUNAWAY_FAMILY = ["K13-RG", "K14-RG", "HM26-RG"]
BEYOND_1D = ["3D-fast", "3D-sync", "WCL"]


def inner_edge(key, teff, mass=1.0, age_gyr=4.5):
    """S_eff of the inner edge `key` for arrays of Teff, planet mass and age."""
    f = INNER[key][0]
    if key == "WCL":
        return f(teff, age_gyr)
    return f(teff, mass)
