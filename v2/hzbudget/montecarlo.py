"""Per-planet Monte Carlo: P(HZ) under each inner-edge model, and the split
of the HZ-indicator variance into a measurement part and a model part.

For a planet, let I be 1 when a draw lies inside the HZ. With models m
given weights w_m (summing to one; equal by default),
    Var(I) = E_m[Var(I | m)] + Var_m(E[I | m])
           = sum_m w_m P_m (1 - P_m) + sum_m w_m (P_m - Pbar)^2,
the first term being measurement uncertainty and the second the choice of
inner-edge model or definition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import boundaries as B

# Chen & Kipping (2017, ApJ 834, 17), Table 1: R = 1.008 M^0.279 (Terran),
# R proportional to M^0.589 (Neptunian), transition 2.04 M_E;
# fractional radius scatter 4.03% and 14.6%.
CK_C, CK_S1, CK_S2, CK_T1 = 1.008, 0.2790, 0.589, 2.04
CK_SIG1, CK_SIG2 = 0.0403, 0.146
CK_RT = CK_C * CK_T1 ** CK_S1

TEFF_SUN_IAU = 5772.0
FALLBACK_FRAC = 0.10       # fractional sigma for insolation and semi-major axis when no error is given
FALLBACK_TEFF = 100.0      # K
FALLBACK_LOGL = 0.04       # dex, archive luminosity
FALLBACK_RSTAR_FRAC = 0.05  # stellar radius, when L is computed from R and Teff
FALLBACK_MSTAR_FRAC = 0.10  # stellar mass, when a is computed from the period
FALLBACK_ECC = 0.05
FALLBACK_MASS_FRAC = 0.30
FALLBACK_RAD_FRAC = 0.05

OUTER = {"K14": B.k14_max_greenhouse, "HM26": B.hm26_max_greenhouse}


def split_normal(value, err_hi, err_lo, n, rng, fallback):
    """Two-piece normal with sigma = err_hi above and |err_lo| below the value.
    A missing or zero error falls back to `fallback` (absolute)."""
    sh = err_hi if _ok(err_hi) and err_hi > 0 else fallback
    sl = abs(err_lo) if _ok(err_lo) and err_lo != 0 else fallback
    z = rng.standard_normal(n)
    return np.where(z >= 0, value + z * sh, value + z * sl)


def mass_from_radius(r, rng):
    """Chen & Kipping forecast of mass from radius draws, with intrinsic scatter."""
    terran = r <= CK_RT
    m_mean = np.where(terran, (r / CK_C) ** (1 / CK_S1), CK_T1 * (r / CK_RT) ** (1 / CK_S2))
    sig_lnm = np.where(terran, CK_SIG1 / CK_S1, CK_SIG2 / CK_S2)
    return m_mean * np.exp(sig_lnm * rng.standard_normal(r.size))


def _ok(v):
    """True for a finite number; False for None, NaN or a missing value."""
    try:
        return v is not None and bool(np.isfinite(v))
    except TypeError:
        return False


def flux_route(row, flux_pref="archive"):
    """Which quantities the insolation comes from: ('archive', None, None) for the
    archive's pl_insol, else ('la', L source, a source) with L from 'st_lum' or
    'R,Teff' and a from 'pl_orbsmax' or 'P,M*'."""
    g = row.get
    l_src = "st_lum" if _ok(g("st_lum")) else ("R,Teff" if _ok(g("st_rad")) and _ok(g("st_teff")) else None)
    a_src = "pl_orbsmax" if _ok(g("pl_orbsmax")) else ("P,M*" if _ok(g("pl_orbper")) and _ok(g("st_mass")) else None)
    can_la = l_src is not None and a_src is not None
    if _ok(g("pl_insol")) and (flux_pref == "archive" or not can_la):
        return "archive", None, None
    if can_la:
        return "la", l_src, a_src
    return None, None, None


def planet_draws(row, n, rng, flux_pref="archive", fallback_scale=1.0, fix_mass=False, floors=None,
                 precision_scale=None):
    """Draw Teff, orbit-averaged insolation S, planet mass and system age.

    flux_pref='archive' uses the archive's pl_insol when present and otherwise
    L/a^2; 'recompute' does the reverse. L comes from the archive luminosity
    or, where none is given, from the stellar radius and the same Teff draws;
    a comes from the archive semi-major axis or, where none is given, from the
    period and stellar mass by Kepler's third law.

    fallback_scale multiplies every default error used where the archive
    gives none (sensitivity test). Two further sensitivity tests: fix_mass
    holds the planet mass at the median of its draws, and floors =
    (teff_frac, s_lnfrac) adds lognormal scatter of these sizes to Teff and S
    (systematic floors, added in quadrature). Their random draws come after
    all others, so the other draws do not change. precision_scale = f shrinks
    every planet's scatter in Teff, ln S and ln M about its median by f, as if
    all measurements were f times as uncertain (forecasts of better data); a
    tuple (f_Teff, f_S, f_M) shrinks each by its own factor. It uses no random
    draws."""
    g = row.get
    k = fallback_scale
    route, l_src, a_src = flux_route(row, flux_pref)
    teff = split_normal(g("st_teff"), g("st_tefferr1"), g("st_tefferr2"), n, rng, k * FALLBACK_TEFF)
    e = g("pl_orbeccen")
    if _ok(e):
        ed = np.clip(split_normal(e, g("pl_orbeccenerr1"), g("pl_orbeccenerr2"), n, rng, k * FALLBACK_ECC), 0, 0.95)
    else:
        ed = np.zeros(n)
    if route == "la":
        if l_src == "st_lum":
            ll = split_normal(g("st_lum"), g("st_lumerr1"), g("st_lumerr2"), n, rng, k * FALLBACK_LOGL)
        else:
            rs = np.clip(split_normal(g("st_rad"), g("st_raderr1"), g("st_raderr2"), n, rng,
                                      k * FALLBACK_RSTAR_FRAC * g("st_rad")), 1e-3, None)
            ll = np.log10(rs ** 2 * (np.clip(teff, 500, None) / TEFF_SUN_IAU) ** 4)
        if a_src == "pl_orbsmax":
            a = split_normal(g("pl_orbsmax"), g("pl_orbsmaxerr1"), g("pl_orbsmaxerr2"), n, rng,
                             k * FALLBACK_FRAC * g("pl_orbsmax"))
        else:
            ms = np.clip(split_normal(g("st_mass"), g("st_masserr1"), g("st_masserr2"), n, rng,
                                      k * FALLBACK_MSTAR_FRAC * g("st_mass")), 1e-3, None)
            p_yr = split_normal(g("pl_orbper"), g("pl_orbpererr1"), g("pl_orbpererr2"), n, rng,
                                1e-6 * g("pl_orbper")) / 365.25
            a = (ms * np.clip(p_yr, 1e-8, None) ** 2) ** (1.0 / 3.0)
        s_circ = 10 ** ll / np.clip(a, 1e-4, None) ** 2
    else:
        s0 = g("pl_insol")
        s_circ = split_normal(s0, g("pl_insolerr1"), g("pl_insolerr2"), n, rng, k * FALLBACK_FRAC * s0)
    s = np.clip(s_circ, 1e-6, None) / np.sqrt(1 - ed ** 2)
    is_limit = _ok(g("pl_bmasselim")) and g("pl_bmasselim") != 0
    if _ok(g("pl_bmasse")) and g("pl_bmasse") > 0 and not is_limit:
        m = split_normal(g("pl_bmasse"), g("pl_bmasseerr1"), g("pl_bmasseerr2"), n, rng,
                         k * FALLBACK_MASS_FRAC * g("pl_bmasse"))
        m = np.clip(m, 0.05, None)
    elif _ok(g("pl_rade")):
        r = np.clip(split_normal(g("pl_rade"), g("pl_radeerr1"), g("pl_radeerr2"), n, rng,
                                 k * FALLBACK_RAD_FRAC * g("pl_rade")), 0.3, None)
        m = mass_from_radius(r, rng)
    else:
        m = np.ones(n)
    age = g("st_age") if _ok(g("st_age")) and g("st_age") > 0 else 4.5
    if fix_mass:
        m = np.full(n, float(np.median(m)))
    if floors is not None:
        teff = teff * np.exp(rng.normal(0.0, floors[0], n))
        s = s * np.exp(rng.normal(0.0, floors[1], n))
    if precision_scale is not None:
        # one factor for all three quantities, or (f_Teff, f_S, f_M)
        fT, fS, fM = (precision_scale if np.ndim(precision_scale) else (precision_scale,) * 3)
        if fT != 1.0:
            tm = np.median(teff)
            teff = tm + fT * (teff - tm)
        if fS != 1.0:
            ls = np.log(s)
            s = np.exp(np.median(ls) + fS * (ls - np.median(ls)))
        if fM != 1.0:
            lm = np.log(m)
            m = np.exp(np.median(lm) + fM * (lm - np.median(lm)))
    return teff, s, m, age


def fallbacks_used(row, flux_pref="archive"):
    """Names of the quantities whose archive error bar is missing (on either
    side), so that planet_draws uses a default error for them."""
    g = row.get
    def missing(e1, e2):
        a, b = g(e1), g(e2)
        return not (_ok(a) and a > 0) or not (_ok(b) and b != 0)
    out = []
    if missing("st_tefferr1", "st_tefferr2"):
        out.append("Teff")
    route, l_src, a_src = flux_route(row, flux_pref)
    if route == "la":
        if l_src == "st_lum" and missing("st_lumerr1", "st_lumerr2"):
            out.append("L")
        if l_src == "R,Teff" and missing("st_raderr1", "st_raderr2"):
            out.append("R*")
        if a_src == "pl_orbsmax" and missing("pl_orbsmaxerr1", "pl_orbsmaxerr2"):
            out.append("a")
        if a_src == "P,M*" and missing("st_masserr1", "st_masserr2"):
            out.append("M*")
    elif route == "archive" and missing("pl_insolerr1", "pl_insolerr2"):
        out.append("S")
    if _ok(g("pl_orbeccen")) and missing("pl_orbeccenerr1", "pl_orbeccenerr2"):
        out.append("e")
    is_limit = _ok(g("pl_bmasselim")) and g("pl_bmasselim") != 0
    if _ok(g("pl_bmasse")) and g("pl_bmasse") > 0 and not is_limit:
        if missing("pl_bmasseerr1", "pl_bmasseerr2"):
            out.append("M")
    elif _ok(g("pl_rade")) and missing("pl_radeerr1", "pl_radeerr2"):
        out.append("R")
    return out


def variance_split(p, w=None):
    """p: P(HZ | m) over models (NaN ignored); w: weights over the same models
    (renormalized over the finite entries; equal if None). Returns
    (P_mean, total, measurement part, model part)."""
    p = np.asarray(p, float)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    ok = np.isfinite(p) & (w > 0)
    if not ok.any():
        return (np.nan,) * 4
    p, w = p[ok], w[ok] / w[ok].sum()
    pm = float(np.sum(w * p))
    meas = float(np.sum(w * p * (1 - p)))
    model = float(np.sum(w * (p - pm) ** 2))
    return pm, pm * (1 - pm), meas, model


# Tidal locking (Gladman et al. 1996, Icarus 122, 166, their eq. 9 with I = alpha m R^2):
#   t_lock = omega0 a^6 alpha m Q / (3 G M*^2 k2 R^3)
# alpha = 0.33 and k2 = 0.3 (Earth-like interior); tidal Q and the initial
# rotation period are drawn log-uniformly over the ranges below.
G_SI, MSUN_KG, MEARTH_KG, REARTH_M, AU_M, YR_S = 6.674e-11, 1.989e30, 5.972e24, 6.371e6, 1.496e11, 3.156e7
LOCK_ALPHA, LOCK_K2 = 0.33, 0.3
LOCK_Q = (10.0, 100.0)
LOCK_P0_H = (10.0, 100.0)


def lock_geometry(row):
    """Nominal semi-major axis (au) and stellar mass (Msun) for the locking time:
    archive a, else Kepler's law from the period; archive M*, else M* = L^(1/4)."""
    g = row.get
    lum = g("st_lum") if _ok(g("st_lum")) else (
        np.log10(g("st_rad") ** 2 * (g("st_teff") / TEFF_SUN_IAU) ** 4) if _ok(g("st_rad")) and _ok(g("st_teff")) else 0.0)
    ms = g("st_mass") if _ok(g("st_mass")) and g("st_mass") > 0 else 10 ** (lum / 4.0)
    if _ok(g("pl_orbsmax")) and g("pl_orbsmax") > 0:
        a = g("pl_orbsmax")
    elif _ok(g("pl_orbper")):
        a = (ms * (g("pl_orbper") / 365.25) ** 2) ** (1.0 / 3.0)
    else:
        a = np.nan
    return a, ms


def locked_draws(row, m, age_gyr, rng):
    """Boolean per draw: is the planet tidally locked by the system age? Uses the
    mass draws m, the archive radius (or the Chen & Kipping radius of each mass
    draw when none is given), and log-uniform draws of Q and the initial period."""
    n = m.size
    a, ms = lock_geometry(row)
    if not np.isfinite(a):
        return np.zeros(n, bool), np.nan
    r = row.get("pl_rade")
    rad = np.full(n, r) if _ok(r) and r > 0 else np.where(m <= 2.04, CK_C * m ** CK_S1, CK_RT * (m / CK_T1) ** CK_S2)
    q = 10 ** rng.uniform(*np.log10(LOCK_Q), n)
    p0 = 10 ** rng.uniform(*np.log10(LOCK_P0_H), n) * 3600.0
    t_lock = (2 * np.pi / p0) * (a * AU_M) ** 6 * LOCK_ALPHA * m * MEARTH_KG * q / (
        3 * G_SI * (ms * MSUN_KG) ** 2 * LOCK_K2 * (rad * REARTH_M) ** 3) / YR_S
    return t_lock < age_gyr * 1e9, float(np.median(t_lock))


def rotation_aware_3d(teff, locked):
    """3-D inner edge chosen per draw by rotation state: K17 synchronous for a
    locked draw (NaN above 4500 K, where no published synchronous edge exists),
    L13 fast rotator otherwise."""
    return np.where(locked, B.k17_3d_sync(teff), B.l13_3d_fast(teff))


def run_planet(row, n=20000, seed=0, models=None, flux_pref="archive", fallback_scale=1.0, outer="K14",
               rotation=True, atmosphere=None, fix_mass=False, floors=None, precision_scale=None):
    """P(HZ) for each inner edge. With rotation=True also P for the rotation-aware
    3-D edge ('3D-rot'); its extra random draws come after all others, so the
    other columns do not depend on it. atmosphere, if given, is an
    AtmosphereGrid: P is then also computed for each 1-D edge in each
    atmosphere state (columns of run_atmosphere)."""
    models = models or list(B.INNER)
    rng = np.random.default_rng(seed)
    teff, s, m, age = planet_draws(row, n, rng, flux_pref, fallback_scale, fix_mass, floors, precision_scale)
    s_out = OUTER[outer](teff)
    out = {}
    nominal_teff, nominal_s = float(np.median(teff)), float(np.median(s))
    for k in models:
        s_in = B.inner_edge(k, teff, m, age)
        valid = np.isfinite(s_in)
        if valid.mean() < 0.5:
            out[f"P_{k}"] = np.nan
            out[f"Sin_{k}"] = np.nan
            continue
        inside = (s <= s_in) & (s >= s_out) & valid
        out[f"P_{k}"] = inside[valid].mean()
        out[f"Pbeyond_{k}"] = float((s[valid] > s_in[valid]).mean())     # past this inner edge
        out[f"Sin_{k}"] = float(np.nanmedian(s_in))
    if rotation:
        locked, t_med = locked_draws(row, m, age, rng)
        s_in = rotation_aware_3d(teff, locked)
        valid = np.isfinite(s_in)
        out["P_locked"] = float(locked.mean())
        out["t_lock_median_yr"] = t_med
        if valid.mean() < 0.5:
            out["P_3D-rot"], out["Sin_3D-rot"] = np.nan, np.nan
        else:
            out["P_3D-rot"] = float(((s <= s_in) & (s >= s_out) & valid)[valid].mean())
            out["Sin_3D-rot"] = float(np.nanmedian(s_in))
    if atmosphere is not None:
        out.update(atmosphere.planet_probabilities(teff, s, m, age, s_out))
    # current fractional precision and the precision needed so that each
    # model's verdict is settled at about 95% one-sided (1.645 sigma)
    sig_lns = 0.5 * (np.percentile(np.log(s), 84.13) - np.percentile(np.log(s), 15.87))
    def needed(keys):
        e = [out[f"Sin_{k}"] for k in keys if np.isfinite(out.get(f"Sin_{k}", np.nan))]
        e.append(float(np.median(s_out)))
        return float(np.abs(np.log(nominal_s) - np.log(np.array(e))).min() / 1.645)
    out.update(teff_med=nominal_teff, S_med=nominal_s, S_out=float(np.median(s_out)),
               mass_med=float(np.median(m)), age_used=age, sigma_lnS=sig_lns,
               sigma_lnS_needed=needed(models),
               sigma_lnS_needed_oneD=needed([k for k in models if k in B.ONE_D]))
    return out


def summarize(res, sets, weights=None, suffix=""):
    """Add variance-split columns for each named model set. weights maps a set
    name to weights aligned with that set's keys (equal where not given);
    suffix is appended to the column names (for alternative weightings)."""
    res = res.copy()
    weights = weights or {}
    for name, keys in sets.items():
        cols = [f"P_{k}" for k in keys]
        w = weights.get(name)
        vs = np.array([variance_split(r, w) for r in res[cols].to_numpy(float)])
        tag = f"{name}{suffix}"
        res[f"Pmean_{tag}"], res[f"Var_{tag}"] = vs[:, 0], vs[:, 1]
        res[f"Vmeas_{tag}"], res[f"Vmodel_{tag}"] = vs[:, 2], vs[:, 3]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = vs[:, 3] / vs[:, 1]
        res[f"fmodel_{tag}"] = frac
        cls = np.where(vs[:, 1] < 0.01, "settled",
                       np.where(frac > 0.5, "model-limited", "measurement-limited"))
        res[f"class_{tag}"] = cls
    return res
