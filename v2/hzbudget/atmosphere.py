"""Background-atmosphere term of the budget, from our own ExoColumn runs.

ExoColumn (the HM26 model) was run over a factorial grid of N2 partial
pressure, CO2 mixing ratio and tropospheric relative humidity (server/
run_atmosphere_grid.sh). For each grid state and star we take the ratio of
its runaway (or moist-greenhouse) limit to the baseline state (1 bar N2,
CO2 3.3e-4, saturated troposphere) and apply that ratio to each published 1-D
edge: runaway ratios to K13-RG, K14-RG and HM26-RG, moist ratios to K13-MG and
HM26-MG. The ratios come straight from the grid nodes (linear in Teff between
the stars run, clipped at the ends); nothing assumes that the effects of N2,
CO2 and humidity add up.

A prior over atmosphere states gives each grid node a weight (trapezoid rule:
log-uniform in N2 and CO2, uniform in RH). For a planet and an edge m the
atmosphere states a then give P(HZ | m, a), and

  Var(I) = E_m E_a[P(1-P)]  +  E_m Var_a(P)  +  Var_m(E_a P)
           measurement         atmosphere       model / definition
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import boundaries as B

RATIO_KIND = {"K13-RG": "runaway", "K14-RG": "runaway", "HM26-RG": "runaway",
              "K13-MG": "moist", "HM26-MG": "moist"}
BASE_STATE = (1.0, 3.3e-4, 1.0)

# Priors over the grid: (range, spacing) per axis; a fixed value pins the axis.
PRIORS = {
    "composition": {"n2_bar": ((0.5, 5.0), "log"), "co2_vmr": ((3.3e-4, 5e-2), "log"), "rh": (1.0, None)},
    "composition_rh": {"n2_bar": ((0.5, 5.0), "log"), "co2_vmr": ((3.3e-4, 5e-2), "log"), "rh": ((0.5, 1.0), "lin")},
    "n2": {"n2_bar": ((0.5, 5.0), "log"), "co2_vmr": (3.3e-4, None), "rh": (1.0, None)},
    "co2": {"n2_bar": (1.0, None), "co2_vmr": ((3.3e-4, 5e-2), "log"), "rh": (1.0, None)},
    "rh": {"n2_bar": (1.0, None), "co2_vmr": (3.3e-4, None), "rh": ((0.5, 1.0), "lin")},
}


def _trapz_weights(nodes, rng, spacing):
    """Trapezoid weights of `nodes` over the interval `rng` (log or linear)."""
    x = np.log(nodes) if spacing == "log" else np.asarray(nodes, float)
    lo, hi = (np.log(rng[0]), np.log(rng[1])) if spacing == "log" else rng
    inside = (x >= lo - 1e-9) & (x <= hi + 1e-9)
    w = np.zeros(x.size)
    xi = x[inside]
    if xi.size == 1:
        w[inside] = 1.0
        return w
    wi = np.zeros(xi.size)
    d = np.diff(xi)
    wi[:-1] += d / 2
    wi[1:] += d / 2
    w[inside] = wi / wi.sum()
    return w


class AtmosphereGrid:
    def __init__(self, limits_csv, priors=None, transfer=None):
        # transfer: {edge: exponent}. The ExoColumn ratio is applied to that edge
        # as ratio**exponent (default 1), to test how the atmosphere term depends
        # on carrying ExoColumn's response over to the K13 and K14 models.
        self.transfer = dict(transfer or {})
        g = pd.read_csv(limits_csv)
        self.raw = g
        self.teff = np.array(sorted(g["teff"].unique()), float)
        states = g[["n2_bar", "co2_vmr", "rh"]].drop_duplicates().sort_values(["n2_bar", "co2_vmr", "rh"])
        self.states = [tuple(map(float, s)) for s in states.to_numpy()]
        base = self._limits(BASE_STATE)
        self.ratio = {}
        for st in self.states:
            lim = self._limits(st)
            self.ratio[st] = {"runaway": lim["runaway"] / base["runaway"], "moist": lim["moist"] / base["moist"]}
        self.priors = {}
        for name, spec in (priors or PRIORS).items():
            w = np.ones(len(self.states))
            for j, axis in enumerate(("n2_bar", "co2_vmr", "rh")):
                val, spacing = spec[axis]
                col = np.array([s[j] for s in self.states])
                if spacing is None:
                    w *= np.isclose(col, val, rtol=1e-6)
                else:
                    nodes = np.unique(col)
                    wn = _trapz_weights(nodes, val, spacing)
                    w *= np.array([wn[np.searchsorted(nodes, c)] for c in col])
            if w.sum() == 0:
                raise ValueError(f"prior {name}: no grid states")
            self.priors[name] = w / w.sum()

    def _limits(self, st):
        sub = self.raw[np.isclose(self.raw["n2_bar"], st[0]) & np.isclose(self.raw["co2_vmr"], st[1], rtol=1e-6)
                       & np.isclose(self.raw["rh"], st[2])].set_index("teff").reindex(self.teff)
        return {"runaway": sub["seff_runaway"].to_numpy(float), "moist": sub["seff_moist"].to_numpy(float)}

    def factor(self, state, kind, teff):
        """Ratio of the limit in `state` to the baseline limit, at Teff (array)."""
        r = self.ratio[state][kind]
        ok = np.isfinite(r)
        if ok.sum() < 2:
            return np.full(np.shape(teff), np.nan)
        return np.interp(np.clip(teff, self.teff[ok][0], self.teff[ok][-1]), self.teff[ok], r[ok])

    def planet_probabilities(self, teff, s, m, age, s_out):
        """For each 1-D edge and prior: E_a P, E_a[P(1-P)] and Var_a P."""
        out = {}
        for k, kind in RATIO_KIND.items():
            s_in0 = B.inner_edge(k, teff, m, age)
            p = np.full(len(self.states), np.nan)
            for j, st in enumerate(self.states):
                s_in = s_in0 * self.factor(st, kind, teff) ** self.transfer.get(k, 1.0)
                valid = np.isfinite(s_in)
                if valid.mean() >= 0.5:
                    p[j] = ((s <= s_in) & (s >= s_out) & valid)[valid].mean()
            for name, w in self.priors.items():
                ok = np.isfinite(p) & (w > 0)
                if not ok.any():
                    out[f"Pa_{name}_{k}"] = out[f"Ma_{name}_{k}"] = out[f"Va_{name}_{k}"] = np.nan
                    continue
                ww = w[ok] / w[ok].sum()
                pm = float(np.sum(ww * p[ok]))
                out[f"Pa_{name}_{k}"] = pm
                out[f"Ma_{name}_{k}"] = float(np.sum(ww * p[ok] * (1 - p[ok])))
                out[f"Va_{name}_{k}"] = float(np.sum(ww * (p[ok] - pm) ** 2))
        return out


def three_way_split(res, prior, keys=None, weights=None):
    """Measurement / atmosphere / model parts of Var(I) per planet, over the 1-D
    edges `keys` (default all five) with the atmosphere prior `prior`."""
    keys = keys or list(RATIO_KIND)
    w = np.ones(len(keys)) if weights is None else np.asarray(weights, float)
    P = res[[f"Pa_{prior}_{k}" for k in keys]].to_numpy(float)
    M = res[[f"Ma_{prior}_{k}" for k in keys]].to_numpy(float)
    A = res[[f"Va_{prior}_{k}" for k in keys]].to_numpy(float)
    rows = []
    for p, mm, a in zip(P, M, A):
        ok = np.isfinite(p)
        if not ok.any():
            rows.append((np.nan,) * 5)
            continue
        ww = w[ok] / w[ok].sum()
        pm = float(np.sum(ww * p[ok]))
        meas, atm = float(np.sum(ww * mm[ok])), float(np.sum(ww * a[ok]))
        model = float(np.sum(ww * (p[ok] - pm) ** 2))
        rows.append((pm, meas + atm + model, meas, atm, model))
    return pd.DataFrame(rows, columns=["Pmean", "Var", "Vmeas", "Vatm", "Vmodel"], index=res.index)
