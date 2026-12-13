"""Unit tests: every boundary function must return the published value at the
published reference points. Run with `python -m pytest v2/tests` from the
repository root (or `python v2/tests/test_boundaries.py`)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hzbudget import boundaries as B  # noqa: E402


def close(x, y, tol=5e-5):
    return abs(float(x) - float(y)) <= tol


def test_k13_solar():
    assert close(B.k13_runaway(5780), 1.0385)
    assert close(B.k13_moist(5780), 1.0146)
    assert close(B.poly(5780, B.K13["max_gh"]), 0.3507)


def test_k13_runaway_3000K_regression():
    # the rejected manuscript used d = -1.1511e-15 by mistake, giving 0.900
    assert close(B.k13_runaway(3000), 0.86459, 1e-4)


def test_k14_mass_nodes():
    assert close(B.k14_runaway(5780, 1.0), 1.107)
    assert close(B.k14_runaway(5780, 0.1), 0.990)
    assert close(B.k14_runaway(5780, 5.0), 1.188)
    assert close(B.k14_runaway(5780, 50.0), 1.188)   # clipped, no extrapolation
    assert close(B.k14_max_greenhouse(5780), 0.356)


def test_hm26():
    assert close(B.hm26_runaway(5780, 1.0), 1.0684)
    assert close(B.hm26_moist(5780), 1.0636)
    assert close(B.hm26_max_greenhouse(5780), 0.3851)
    # mass dependence follows the published ExoColumn per-mass grid
    assert close(B.hm26_runaway(5780, 0.1), 1.0684 * 0.997647 / 1.071978)
    assert close(B.hm26_runaway(5780, 5.0), 1.0684 * 1.141391 / 1.071978)
    assert close(B.hm26_mass_ratio(2600, 0.1), 0.877130 / 0.898386)
    assert close(B.hm26_mass_ratio(2600, 5.0), 0.938518 / 0.898386)
    # the grid's 1 M_E runs agree with the published polynomial within 1%
    g1 = B.HM26_GRID_RUNAWAY[1.0]
    t = B.HM26_GRID_TEFF
    ok = (t >= 2600) & (t <= 7200)
    assert np.all(np.abs(B.poly(t[ok], B.HM26["runaway"]) / g1[ok] - 1) < 0.01)


def test_3d_and_wcl():
    assert close(B.l13_3d_fast(5780), 375 / 341)
    assert close(B.k17_3d_sync(3300), 1.250)
    assert close(B.k17_3d_sync(4500), 1.691)
    assert np.isnan(B.k17_3d_sync(5000))
    assert close(B.t23_wcl(5800, 4.5), 1.455)
    assert close(B.t23_wcl(3000, 1.0), 0.790)
    assert close(B.t23_wcl(3000, 10.0), 0.795)
    assert np.isnan(B.t23_wcl(6200, 4.5))
    # vectorised call with per-element ages
    v = B.t23_wcl(np.array([3000., 5800.]), np.array([1.0, 4.5]))
    assert close(v[0], 0.790) and close(v[1], 1.455)


def test_wcl_inner_takes_the_lower_edge():
    t = np.array([3000., 5800.])
    v = B.wcl_inner(t, 4.5)
    assert np.all(v <= B.l13_3d_fast(t) + 1e-12)


def test_physical_scalings():
    # Kepler's third law route of the Monte Carlo: 1 yr around 1 M_sun gives 1 au
    from hzbudget import montecarlo as MC
    import pandas as pd
    row = pd.Series({"st_teff": 5772.0, "st_rad": 1.0, "st_mass": 1.0, "pl_orbper": 365.25, "pl_orbsmax": np.nan,
                     "st_lum": np.nan, "pl_insol": np.nan, "pl_orbeccen": 0.0, "pl_bmasse": 1.0, "pl_bmasselim": 0,
                     "pl_rade": 1.0, "st_age": 4.5})
    assert MC.flux_route(row) == ("la", "R,Teff", "P,M*")
    rng = np.random.default_rng(0)
    teff, s, m, age = MC.planet_draws(row, 4000, rng, fallback_scale=1e-6)
    assert abs(np.median(s) - 1.0) < 1e-3
    # weighted variance split adds up and reduces to the equal-weight form
    p = np.array([0.1, 0.5, 0.9])
    for w in (None, [0.2, 0.3, 0.5]):
        pm, tot, meas, mod = MC.variance_split(p, w)
        assert abs(tot - (meas + mod)) < 1e-12
    assert abs(MC.variance_split(p)[3] - np.var(p)) < 1e-12


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)


def test_revision_helpers():
    """Locking time, orbit time in the HZ, atmosphere-prior weights and BHAC15 tracks."""
    import os
    from hzbudget import atmosphere as AT
    from hzbudget import history as HI
    from hzbudget import montecarlo as MC
    # Earth at 1 au from the Sun, Q = 10, initial period 10 h: Gladman locking time ~ 2e10 yr
    row = {"pl_orbsmax": 1.0, "st_mass": 1.0, "pl_rade": 1.0, "st_lum": 0.0}
    a, ms = MC.lock_geometry(row)
    assert (a, ms) == (1.0, 1.0)
    w = 2 * np.pi / (10 * 3600.0)
    t = w * MC.AU_M ** 6 * MC.LOCK_ALPHA * MC.MEARTH_KG * 10 / (3 * MC.G_SI * MC.MSUN_KG ** 2 * MC.LOCK_K2 * MC.REARTH_M ** 3) / MC.YR_S
    assert 1e10 < t < 3e10
    # a circular orbit spends all or none of its time in the HZ
    assert HI.time_in_hz(1.0, 0.0, 1.1, 0.3) == 1.0 and HI.time_in_hz(1.2, 0.0, 1.1, 0.3) == 0.0
    # an eccentric orbit straddling the edge spends part of its time inside
    assert 0 < HI.time_in_hz(1.0, 0.3, 1.0, 0.3) < 1
    # trapezoid weights of a log-uniform prior
    wts = AT._trapz_weights(np.array([0.5, 1.0, 2.0, 5.0]), (0.5, 5.0), "log")
    assert abs(wts.sum() - 1) < 1e-12 and np.all(wts > 0)
    # BHAC15: the 1 Msun track reaches log L ~ 0 near the solar age
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tracks",
                        "BHAC15_tracks_structure.txt")
    if os.path.exists(path):
        tr = HI.Tracks(path)
        logl, teff = tr.at(1.0, np.array([np.log10(4.6e9)]))
        assert abs(logl[0]) < 0.05 and abs(teff[0] - 5772) < 100


def test_completeness():
    """Single-visit completeness of an Earth-size planet (hzbudget.hwo)."""
    from hzbudget import hwo as HW
    c = HW.Completeness(n=200000)
    assert abs(float(c(0.0, 0.0)) - 1) < 1e-3          # no inner working angle, no contrast floor: always seen
    assert float(c(1.0, 0.5)) == 0 and float(c(0.5, 1.0)) == 0
    # completeness falls with a larger working angle and a brighter contrast floor
    assert c(0.2, 0.1) > c(0.5, 0.1) > c(0.8, 0.1) and c(0.3, 0.1) > c(0.3, 0.5)
    # Earth around the Sun at 10 pc, 40 mas and 1e-10: about half the orbit is seen
    assert 0.45 < float(c.of_orbit(1.0, 10.0, 40.0, 1e-10)) < 0.55
