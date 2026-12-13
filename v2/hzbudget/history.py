"""Two orbit- and time-resolved checks on the budget.

pms_runaway_time: how long a planet now in the HZ of an M dwarf spent past each
  inner edge while its star was on the pre-main sequence (as in Luger & Barnes
  2015, AsBio 15, 119), from the BHAC15 tracks (Baraffe et al. 2015, A&A 577,
  A42). The orbit is held fixed and the planet's insolation follows L(t); the
  inner edge follows the track Teff(t).

time_in_hz: the fraction of an eccentric orbit spent between the outer edge and
  each inner edge, from the instantaneous insolation, as against the
  orbit-averaged insolation that the budget uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import boundaries as B

T_START_YR = 1.0e7      # count from 10 Myr: after disc dispersal (assumption)


def load_bhac15(path):
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 13 or line.lstrip().startswith("!"):
                continue
            try:
                rows.append([float(x) for x in p[:6]])
            except ValueError:
                continue
    return pd.DataFrame(rows, columns=["mass", "logt", "teff", "logl", "logg", "rad"])


class Tracks:
    def __init__(self, path):
        self.df = load_bhac15(path)
        self.masses = np.array(sorted(self.df["mass"].unique()))

    def at(self, mass, logt):
        """log L and Teff along log t (array) for a star of the given mass,
        linear in mass between the two bracketing tracks."""
        m = float(np.clip(mass, self.masses[0], self.masses[-1]))
        j = int(np.clip(np.searchsorted(self.masses, m) - 1, 0, len(self.masses) - 2))
        m0, m1 = self.masses[j], self.masses[j + 1]
        f = (m - m0) / (m1 - m0)
        out = []
        for mm in (m0, m1):
            t = self.df[self.df["mass"] == mm]
            out.append((np.interp(logt, t["logt"], t["logl"], right=np.nan),
                        np.interp(logt, t["logt"], t["teff"], right=np.nan)))
        return (1 - f) * out[0][0] + f * out[1][0], (1 - f) * out[0][1] + f * out[1][1]


def pms_runaway_time(tracks, mass, age_gyr, s_now, edges, planet_mass=1.0, n=600):
    """Time (yr) between 10 Myr and the present age that the planet spends with
    insolation above each inner edge (keys of `edges`, functions of Teff and
    planet mass). Insolation S(t) = s_now L(t) / L(age); Teff from the track."""
    logt = np.linspace(np.log10(T_START_YR), np.log10(age_gyr * 1e9), n)
    logl, teff = tracks.at(mass, logt)
    ok = np.isfinite(logl) & np.isfinite(teff)
    if ok.sum() < 10:
        return {k: np.nan for k in edges}
    logt, logl, teff = logt[ok], logl[ok], teff[ok]
    s = s_now * 10 ** (logl - logl[-1])
    # each sample stands for the interval between the midpoints (in log t) to its neighbours,
    # so the intervals add up to the time from 10 Myr to the present age exactly
    mid = 10 ** np.concatenate([[logt[0]], 0.5 * (logt[1:] + logt[:-1]), [logt[-1]]])
    dt = np.diff(mid)
    te = np.clip(teff, 2600.0, 7200.0)
    return {k: float(np.sum(dt * (s > f(te, planet_mass)))) for k, f in edges.items()}


def time_in_hz(s_avg, ecc, s_in, s_out, n=4000):
    """Fraction of the orbit (in time) with instantaneous insolation between
    s_out and s_in. s_avg is the orbit-averaged insolation S_circ/sqrt(1-e^2)."""
    s_circ = s_avg * np.sqrt(1 - ecc ** 2)          # insolation at r = a
    mean_anom = np.linspace(0, 2 * np.pi, n, endpoint=False)
    E = mean_anom.copy()
    for _ in range(50):                              # Kepler's equation
        E = E - (E - ecc * np.sin(E) - mean_anom) / (1 - ecc * np.cos(E))
    r = 1 - ecc * np.cos(E)                          # in units of a
    s = s_circ / r ** 2
    return float(np.mean((s <= s_in) & (s >= s_out)))
