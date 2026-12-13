"""Reproduce every table behind the paper.

    python v2/run_analysis.py [MAIN.csv [CROSS.csv [JULY.csv [OUTDIR]]]]

Defaults (paths relative to this file):
    MAIN   data/archive/PS_default_2026.12.12.csv[.gz]   (PS table, default parameter sets)
    CROSS  data/archive/PSCompPars_2026.12.12.csv[.gz]   (composite table, same date)
    JULY   ../PSCompPars_2026.07.11_02.37.36.csv     (snapshot behind the earlier manuscript)
    OUTDIR tables/

Writes CSV tables to OUTDIR. Uses a fixed seed per planet, so reruns give
identical numbers.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hzbudget import atmosphere as AT         # noqa: E402
from hzbudget import boundaries as B          # noqa: E402
from hzbudget import history as HI            # noqa: E402
from hzbudget import montecarlo as MC         # noqa: E402
from hzbudget import sample as SA             # noqa: E402

N_DRAWS = 20000
FALLBACK_SCALES = (0.5, 2.0)      # sensitivity runs: default errors halved and doubled
SETS = {
    "runaway3": B.RUNAWAY_FAMILY,             # 1-D model family at fixed definition
    "oneD": B.ONE_D,                          # 1-D families and definitions
    "all": list(B.INNER),                     # adds 3-D and condensation limits
    "all_rot": B.ONE_D + ["3D-rot", "WCL"],   # one 3-D edge per planet, chosen by its rotation state
}
ATM_GRID = os.path.join(HERE, "data/exocolumn_grid/atmosphere_grid_limits.csv")
HPIC = os.path.join(HERE, "data/hpic/full_HPIC.txt.gz")
TSS25 = os.path.join(HERE, "data/tss25/TSS25_list.csv.gz")
BHAC15 = os.path.join(HERE, "data/tracks/BHAC15_tracks_structure.txt")
S_EEC = (1 / 0.95 ** 2, 1 / 1.67 ** 2)   # HWO exoEarth-candidate zone, 0.95-1.67 au for a solar twin, scaled by sqrt(L)
# Alternative weights on the boundaries (aligned with SETS[name]); equal weights are the default.
WEIGHTS = {
    "by_family": {"oneD": [1 / 6, 1 / 6, 1 / 3, 1 / 6, 1 / 6]},          # K13, K14, HM26 one third each
    "by_definition": {"oneD": [1 / 6, 1 / 4, 1 / 6, 1 / 6, 1 / 4],      # runaway and moist one half each
                      "all": [1 / 15, 1 / 10, 1 / 15, 1 / 15, 1 / 10, 1 / 5, 1 / 5, 1 / 5]},
    "1D_vs_beyond": {"all": [0.1] * 5 + [1 / 6] * 3},                     # 1-D and beyond-1-D one half each
}
S0 = 1361.0                       # W m^-2, present solar constant (IAU 2015 nominal)
TEQ0_SCALE = (S0 / (4 * 5.670374419e-8)) ** 0.25   # zero-albedo T_eq at S = 1, full redistribution (K)
SIGMA_LNS_BINS = [(2600, 3900, "M"), (3900, 5300, "K"), (5300, 7200, "F-G")]
OLD_K13_TYPO = (1.038, 1.2456e-4, 1.4612e-8, -7.6345e-12, -1.1511e-15)   # tier1_model/validate_model.py


def archive_path(name):
    """An archive table in data/archive/, gzipped (as in the public repository) or not."""
    p = os.path.join(HERE, "data", "archive", name)
    return p + ".gz" if os.path.exists(p + ".gz") else p


def boundary_table(path):
    T = np.array([2600, 3000, 3300, 3700, 4000, 4500, 5000, 5780, 6500, 7200.])
    rows = []
    for k, (f, defin, fam, rng) in B.INNER.items():
        rows.append({"boundary": k, "definition": defin, "source": fam,
                     **{f"{int(t)}K": v for t, v in zip(T, B.inner_edge(k, T, 1.0, 4.5))}})
    for k, f in [("K14-maxGH", B.k14_max_greenhouse), ("HM26-maxGH", B.hm26_max_greenhouse)]:
        rows.append({"boundary": k, "definition": "maximum greenhouse", "source": k.split("-")[0],
                     **{f"{int(t)}K": v for t, v in zip(T, f(T))}})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.4f")


def contested_width(path):
    """Fraction of each star's HZ width (in ln S, outer edge K14 max greenhouse)
    that depends on the choice of inner edge, for a 1 M_E planet."""
    T = np.arange(2600, 7201, 50.0)
    lnout = np.log(B.k14_max_greenhouse(T))
    out = {"teff": T}
    for name, keys in [("runaway3", B.RUNAWAY_FAMILY), ("oneD", B.ONE_D),
                       ("oneD_mass", None), ("all_fast", B.ONE_D + ["3D-fast", "WCL"])]:
        if keys is None:   # 1-D set with the runaway fits spanning 0.1-5 M_E
            e = np.vstack([B.k13_runaway(T), B.k13_moist(T), B.hm26_moist(T),
                           B.k14_runaway(T, 0.1), B.k14_runaway(T, 5.0),
                           B.hm26_runaway(T, 0.1), B.hm26_runaway(T, 5.0)])
        else:
            e = np.vstack([B.inner_edge(k, T, 1.0, 4.5) for k in keys])
        lne = np.log(e)
        lo, hi = np.nanmin(lne, 0), np.nanmax(lne, 0)
        out[f"lnS_in_min_{name}"], out[f"lnS_in_max_{name}"] = lo, hi
        out[f"contested_frac_{name}"] = (hi - lo) / (hi - lnout)
    pd.DataFrame(out).to_csv(path, index=False, float_format="%.5f")


def physical_factors(path):
    """Size of each physical factor that moves the inner edge, as |Delta ln S_eff|
    at each Teff, for a 1 M_E planet and a 4.5 Gyr system unless the factor is
    planet mass. Also gives the 1-D runaway reference edge, so the shifts can be
    turned into equilibrium temperature or orbital distance."""
    T = np.arange(2600, 7201, 50.0)
    ln = np.log
    run1 = np.vstack([B.k13_runaway(T), B.k14_runaway(T, 1.0), B.hm26_runaway(T, 1.0)])
    ref = np.exp(ln(run1).mean(0))                # geometric mean of the three 1-D runaway edges
    out = pd.DataFrame({
        "teff": T, "S_ref": ref,
        # criterion, same model and atmosphere
        "definition_K13": ln(B.k13_runaway(T) / B.k13_moist(T)),
        "definition_HM26": ln(B.hm26_runaway(T, 1.0) / B.hm26_moist(T)),
        # 1-D radiative transfer and numerics, same criterion and nominal atmosphere
        "rt_runaway_K13_HM26": ln(B.hm26_runaway(T, 1.0) / B.k13_runaway(T)),
        "rt_runaway_family_span": ln(run1).max(0) - ln(run1).min(0),
        "rt_moist_K13_HM26": ln(B.hm26_moist(T) / B.k13_moist(T)),
        # surface gravity and background pressure (planet mass 0.1 -> 5 M_E)
        "mass_K14": ln(B.k14_runaway(T, 5.0) / B.k14_runaway(T, 0.1)),
        "mass_HM26": ln(B.hm26_runaway(T, 5.0) / B.hm26_runaway(T, 0.1)),
        # 3-D clouds and circulation, relative to the 1-D runaway reference
        "clouds_3D_fast": ln(B.l13_3d_fast(T) / ref),
        "clouds_3D_sync": ln(B.k17_3d_sync(T) / ref),
        # a steam-atmosphere start: the condensation-limit edge used here (the lower of the
        # T23 limit and the 3-D fast-rotator edge), relative to the same reference
        "steam_start_WCL": ln(B.wcl_inner(T, 4.5) / ref),
    })
    out.to_csv(path, index=False, float_format="%.5f")
    return out


def gravity_response(path):
    """Response of the runaway limit to surface gravity in the two model families
    that publish a mass dependence (both use g ~ M^0.375 and p_N2 ~ M^0.75), and
    the saturated water-vapour column at Ts = 325 K that sets it."""
    rows = []
    lng = 0.375 * np.log(5.0 / 0.1)
    for t in B.HM26_GRID_TEFF[(B.HM26_GRID_TEFF >= 2600)]:
        rows.append({"teff": t,
                     "eps_HM26": np.log(B.HM26_GRID_RUNAWAY[5.0][B.HM26_GRID_TEFF == t][0]
                                        / B.HM26_GRID_RUNAWAY[0.1][B.HM26_GRID_TEFF == t][0]) / lng,
                     "eps_K14": float(np.log(B.k14_runaway(t, 5.0) / B.k14_runaway(t, 0.1)) / lng)})
    df = pd.DataFrame(rows)
    # Saturated vapour column at Ts = 325 K (Wagner & Pruss 2002 saturation pressure)
    tc, pc = 647.096, 22.064e6
    tau = 1 - 325.0 / tc
    a = [-7.85951783, 1.84408259, -11.7866497, 22.6807411, -15.9618719, 1.80122502]
    esat = pc * np.exp(tc / 325.0 * (a[0] * tau + a[1] * tau ** 1.5 + a[2] * tau ** 3 + a[3] * tau ** 3.5
                                     + a[4] * tau ** 4 + a[5] * tau ** 7.5))
    g0, rho_w = 9.80616, 1000.0
    for m in (0.1, 1.0, 5.0):
        df[f"water_column_m_{m:g}ME"] = esat / (g0 * m ** 0.375 * rho_w)
    df["esat_325K_Pa"] = esat
    df.to_csv(path, index=False, float_format="%.5f")
    return df


def flux_check(d, path):
    """Archive insolation against L/a^2 for the rocky planets that have both, and
    how the insolation of each rocky planet is obtained."""
    rkw = d[d["rocky_wide"]]
    both = rkw["log_lum"].notna() & rkw["pl_insol"].notna() & rkw["pl_orbsmax"].notna()
    ratio = (10 ** rkw.loc[both, "log_lum"] / rkw.loc[both, "pl_orbsmax"] ** 2) / rkw.loc[both, "pl_insol"]
    route = rkw.apply(lambda r: "/".join(str(x) for x in MC.flux_route(r, "archive")), axis=1)
    pd.Series({"n": int(both.sum()), "median_ratio": float(ratio.median()),
               "frac_outside_10pct": float((np.abs(np.log(ratio)) > np.log(1.1)).mean()),
               **{f"route {k}": int(v) for k, v in route.value_counts().items()}}).to_csv(path)


def relevant(res):
    """Planets with P > 0.05 under at least one inner edge."""
    return res[(res[[f"P_{k}" for k in B.INNER]] > 0.05).any(axis=1)]


def budget_summary(res, suffix=""):
    """Headline numbers of the per-planet budget for one run (or one weighting)."""
    rel = relevant(res)
    row = {"n_planets": len(res), "n_relevant": len(rel)}
    for k in B.INNER:
        row[f"sumP_{k}"] = float(res[f"P_{k}"].sum(skipna=True))
    for name in SETS:
        tag = f"{name}{suffix}"
        if f"Vmodel_{tag}" not in rel:
            continue
        row[f"model_share_{name}"] = float(rel[f"Vmodel_{tag}"].sum() / rel[f"Var_{tag}"].sum())
        for c in ("settled", "measurement-limited", "model-limited"):
            row[f"n_{c}_{name}"] = int((rel[f"class_{tag}"] == c).sum())
        row[f"model_limited_{name}"] = "; ".join(sorted(rel.loc[rel[f"class_{tag}"] == "model-limited", "pl_name"]))
    return row


def run_sample(rk, pref="archive", fscale=1.0, outer="K14", seed0=1000, atm=None):
    rows = []
    for i, r in rk.iterrows():
        res = MC.run_planet(r, n=N_DRAWS, seed=seed0 + i, flux_pref=pref, fallback_scale=fscale, outer=outer,
                            atmosphere=atm)
        route, l_src, a_src = MC.flux_route(r, pref)
        src = "archive pl_insol" if route == "archive" else f"L ({l_src}) / a^2 ({a_src})"
        res.update(pl_name=r["pl_name"], hostname=r["hostname"], st_teff=r["st_teff"],
                   pl_rade=r["pl_rade"], pl_bmasse=r["pl_bmasse"], mass_is_min=bool(r["mass_is_min"]),
                   pl_orbeccen=r["pl_orbeccen"], flux_source=src,
                   pl_insol_archive=r["pl_insol"], insol_err_given=bool(np.isfinite(r["pl_insolerr1"])),
                   rocky_main=bool(r["rocky_main"]), giant=bool(r["giant"]), sy_dist=r["sy_dist"],
                   disc_method=r["discoverymethod"], st_age=r["st_age"],
                   pl_bmassprov=r["pl_bmassprov"], pl_refname=r.get("pl_refname", ""),
                   teff_from_composite=bool(r.get("teff_from_composite", False)),
                   st_mass=r["st_mass"], pl_orbsmax=r["pl_orbsmax"], pl_orbper=r["pl_orbper"],
                   cmd_excess=r.get("cmd_excess", np.nan), cmd_flag=bool(r.get("cmd_flag", False)),
                   mass_upper_limit=bool(np.isfinite(r["pl_bmasselim"]) and r["pl_bmasselim"] != 0),
                   fallbacks=" ".join(MC.fallbacks_used(r, pref)))
        # spread of the five 1-D inner edges at this planet's Teff and mass (ln S)
        lnin = np.log([res[f"Sin_{k}"] for k in B.ONE_D])
        res["oneD_edge_spread_lnS"] = float(np.nanmax(lnin) - np.nanmin(lnin))
        rows.append(res)
    return MC.summarize(pd.DataFrame(rows), SETS)


def counts_table(res, path):
    counts = []
    for samp, m in [("wide", np.ones(len(res), bool)), ("main", res["rocky_main"].to_numpy())]:
        sub = res[m]
        for k in B.INNER:
            p = sub[f"P_{k}"]
            counts.append({"sample": samp, "boundary": k, "n_planets": int(p.notna().sum()),
                           "expected_N_in_HZ": float(p.sum(skipna=True)),
                           "N_P_gt_0.5": int((p > 0.5).sum())})
    pd.DataFrame(counts).to_csv(path, index=False, float_format="%.2f")


def weights_sensitivity(res, path):
    rows = [{"scheme": "equal", **budget_summary(res)}]
    for scheme, w in WEIGHTS.items():
        sets = {k: SETS[k] for k in w}
        r2 = MC.summarize(res, sets, weights=w, suffix=f"_{scheme}")
        rows.append({"scheme": scheme, **budget_summary(r2, suffix=f"_{scheme}")})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.4f")


def baseline_recount(july, path):
    """The earlier manuscript's catalog comparison (all planets with st_teff and
    pl_insol, 2500 <= Teff <= 7200 K, archive pl_insol between the inner edge and
    the K14 maximum greenhouse limit), repeated with correct coefficients."""
    d = july.dropna(subset=["st_teff", "pl_insol"])
    d = d[(d.st_teff >= 2500) & (d.st_teff <= 7200)].copy()
    t, s = d.st_teff.to_numpy(), d.pl_insol.to_numpy()
    out = B.k14_max_greenhouse(t)
    no_r = d.pl_rade.isna()
    rocky = ((d.pl_rade <= 2.0) | (no_r & (d.pl_bmasse <= 5.0))).to_numpy()
    giant = ((d.pl_rade > 6.0) | (no_r & (d.pl_bmasse > 50.0)) | (d.pl_bmasse > 50.0)).to_numpy()
    evolved = (d.st_logg < 4.0).to_numpy()
    edges = [("Earlier manuscript (K13 runaway with coefficient typo)", B.poly(t, OLD_K13_TYPO)),
             ("K13 runaway (erratum)", B.k13_runaway(t)), ("K13 moist (erratum)", B.k13_moist(t)),
             ("K14 runaway, 1 ME", B.k14_runaway(t, 1.0)), ("HM26 runaway, 1 ME", B.hm26_runaway(t, 1.0)),
             ("HM26 moist", B.hm26_moist(t))]
    rows = []
    for name, sin in edges:
        inside = (s <= sin) & (s >= out)
        rows.append({"inner_edge": name, "N_in_HZ": int(inside.sum()), "N_rocky": int((inside & rocky).sum()),
                     "N_R_gt_6_or_M_gt_50": int((inside & giant).sum()), "N_host_logg_lt_4": int((inside & evolved).sum())})
    pd.DataFrame(rows).to_csv(path, index=False)


def gaia_screen(res, coef, scatter, path):
    """R2.5a: the Gaia G vs G-Ks colour-magnitude check of the hosts. The budget
    is recomputed without the planets whose host lies more than
    SA.CMD_EXCESS_MAX mag above the main-sequence locus (evolved hosts or
    unresolved multiples); the main sample itself is not changed."""
    rel = relevant(res)
    keep = ~res["cmd_flag"].astype(bool)
    rows = [{"sample": "all planets", **budget_summary(res)},
            {"sample": f"without hosts > {SA.CMD_EXCESS_MAX:g} mag above the Gaia locus", **budget_summary(res[keep])}]
    t = pd.DataFrame(rows)
    t["n_flagged_wide"] = int(res["cmd_flag"].sum())
    t["n_flagged_main"] = int((res["cmd_flag"] & res["rocky_main"]).sum())
    t["n_not_screenable_wide"] = int(res["cmd_excess"].isna().sum())
    t["flagged_relevant"] = "; ".join(sorted(rel.loc[rel["cmd_flag"].astype(bool), "pl_name"]))
    t["not_screenable_relevant"] = "; ".join(sorted(rel.loc[rel["cmd_excess"].isna(), "pl_name"]))
    t["locus_scatter_mag"] = scatter
    t.to_csv(path, index=False, float_format="%.4f")
    np.savetxt(path.replace(".csv", "_coefficients.txt"), coef)


def rotation_table(res, path):
    """Rotation-aware 3-D edge: locked fraction and P under it for the relevant planets."""
    rel = relevant(res)
    cols = ["pl_name", "teff_med", "S_med", "st_age", "P_locked", "t_lock_median_yr",
            "P_3D-fast", "P_3D-sync", "P_3D-rot", "Pmean_oneD", "Pmean_all", "Pmean_all_rot",
            "class_all", "class_all_rot", "fmodel_all", "fmodel_all_rot"]
    rel[cols].sort_values("teff_med").to_csv(path, index=False, float_format="%.4g")


def atmosphere_budget(res, grid, path_summary, path_planets, path_factors):
    """Three-way split (measurement / background atmosphere / model) over the five
    1-D edges, for each atmosphere prior; and the ExoColumn factors themselves."""
    rel = relevant(res)
    rows, per = [], [rel[["pl_name", "teff_med", "S_med", "sigma_lnS"]].copy()]
    for prior in grid.priors:
        for setname, keys in [("oneD", B.ONE_D), ("runaway3", B.RUNAWAY_FAMILY)]:
            sp = AT.three_way_split(rel, prior, keys)
            tot = sp["Var"].sum()
            shares = {f"share_{c}": float(sp[f"V{c}"].sum() / tot) for c in ("meas", "atm", "model")}
            parts = sp[["Vmeas", "Vatm", "Vmodel"]].to_numpy()
            lead = np.array(["measurement", "atmosphere", "model"])[np.argmax(parts, 1)]
            with np.errstate(invalid="ignore", divide="ignore"):
                frac_lead = parts.max(1) / sp["Var"].to_numpy()
            cls = np.where(sp["Var"] < 0.01, "settled", np.where(frac_lead > 0.5, lead + "-limited", "mixed"))
            row = {"prior": prior, "set": setname, "n_relevant": len(rel), "n_states": int((grid.priors[prior] > 0).sum()),
                   "sumP": float(sp["Pmean"].sum()), **shares}
            for c in ("settled", "measurement-limited", "atmosphere-limited", "model-limited", "mixed"):
                row[f"n_{c}"] = int((cls == c).sum())
            row["atmosphere_limited"] = "; ".join(sorted(rel.loc[cls == "atmosphere-limited", "pl_name"]))
            rows.append(row)
            if setname == "oneD":
                per.append(sp.add_prefix(f"{prior}_").assign(**{f"{prior}_class": cls}))
    pd.DataFrame(rows).to_csv(path_summary, index=False, float_format="%.4f")
    pd.concat(per, axis=1).sort_values("teff_med").to_csv(path_planets, index=False, float_format="%.4g")
    fac = []
    for st in grid.states:
        for kind in ("runaway", "moist"):
            r = grid.ratio[st][kind]
            fac.append({"n2_bar": st[0], "co2_vmr": st[1], "rh": st[2], "limit": kind,
                        **{f"{int(t)}K": v for t, v in zip(grid.teff, np.log(r))}})
    pd.DataFrame(fac).to_csv(path_factors, index=False, float_format="%.5f")


SYSTEMATIC_FLOORS = (0.024, 0.04)   # Tayar et al. 2022: ~2.4% in Teff; ~2% in L and ~5% in M* give ~4% in S


def budget_robustness(rk, res, path):
    """Robustness of the budget for the relevant planets: (1) the share in
    subsets of hosts and precision; (2) planet mass held at its median, so
    that the mass-radius relation and mass errors leave the measurement term;
    (3) systematic floors on Teff and S added in quadrature."""
    rel = relevant(res)
    rows = []

    def summary(r, label, subset):
        row = {"test": label, "subset": subset, "n": len(r)}
        for name in ("oneD", "all"):
            row[f"share_model_{name}"] = float(r[f"Vmodel_{name}"].sum() / r[f"Var_{name}"].sum()) if len(r) else np.nan
            for c in ("settled", "measurement-limited", "model-limited"):
                row[f"n_{c}_{name}"] = int((r[f"class_{name}"] == c).sum())
            row[f"model_limited_{name}"] = "; ".join(sorted(r.loc[r[f"class_{name}"] == "model-limited", "pl_name"]))
        return row

    t = rel["teff_med"]
    for subset, m in [("all relevant", np.ones(len(rel), bool)), ("M dwarfs", t < 3900),
                      ("K dwarfs", (t >= 3900) & (t < 5300)), ("F-G stars", t >= 5300),
                      ("sigma_lnS < 0.1", rel["sigma_lnS"] < 0.1), ("sigma_lnS >= 0.1", rel["sigma_lnS"] >= 0.1),
                      ("measured or minimum mass", (rel["pl_bmasse"] > 0) & ~rel["mass_upper_limit"].astype(bool)),
                      ("mass from radius", ~((rel["pl_bmasse"] > 0) & ~rel["mass_upper_limit"].astype(bool)))]:
        rows.append(summary(rel[np.asarray(m)], "main run", subset))
    for label, kw in [("mass fixed at median", {"fix_mass": True}),
                      ("systematic floors", {"floors": SYSTEMATIC_FLOORS})]:
        out = []
        for i in rel.index:
            o = MC.run_planet(rk.loc[i], n=N_DRAWS, seed=1000 + i, **kw)
            o["pl_name"] = rk.loc[i, "pl_name"]
            out.append(o)
        r = MC.summarize(pd.DataFrame(out, index=rel.index), SETS)
        rows.append(summary(r, label, "all relevant"))
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.4f")


PRECISION_SCALES = (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1)


def precision_forecast(rk, res, path_summary, path_planets):
    """How the budget changes as measurements improve. Every relevant planet's
    scatter in Teff, ln S and ln M is shrunk about its median by a factor f
    (same random draws), and the split is recomputed. The per-planet table
    gives, for f = 1 and 0.5, the variance each planet would lose if its
    errors were halved (the value of better stellar and orbital data)."""
    rel = relevant(res)
    rows, per = [], {}
    # the last scenario improves every planet to the systematic floor of Tayar et al. (2022),
    # sigma_lnS = 0.04, and leaves planets already better than that as they are
    floor_scale = (SYSTEMATIC_FLOORS[1] / rel["sigma_lnS"]).clip(upper=1.0)
    for f in PRECISION_SCALES + ("floor",):
        out = []
        for i in rel.index:
            fi = float(floor_scale[i]) if f == "floor" else f
            o = MC.run_planet(rk.loc[i], n=N_DRAWS, seed=1000 + i, precision_scale=fi)
            o["pl_name"] = rk.loc[i, "pl_name"]
            out.append(o)
        r = MC.summarize(pd.DataFrame(out, index=rel.index), SETS)
        per[f] = r
        row = {"scale": f, "median_sigma_lnS": float(r["sigma_lnS"].median()), "n": len(r)}
        for name in ("oneD", "all", "all_rot"):
            row[f"share_model_{name}"] = float(r[f"Vmodel_{name}"].sum() / r[f"Var_{name}"].sum())
            row[f"total_var_{name}"] = float(r[f"Var_{name}"].sum())
            for c in ("settled", "measurement-limited", "model-limited"):
                row[f"n_{c}_{name}"] = int((r[f"class_{name}"] == c).sum())
        rows.append(row)
    # which measurement matters: halve the scatter of one quantity at a time
    for lab, fs in (("Teff_half", (0.5, 1.0, 1.0)), ("S_half", (1.0, 0.5, 1.0)), ("M_half", (1.0, 1.0, 0.5))):
        out = []
        for i in rel.index:
            o = MC.run_planet(rk.loc[i], n=N_DRAWS, seed=1000 + i, precision_scale=fs)
            o["pl_name"] = rk.loc[i, "pl_name"]
            out.append(o)
        r = MC.summarize(pd.DataFrame(out, index=rel.index), SETS)
        per[lab] = r
        row = {"scale": lab, "median_sigma_lnS": float(r["sigma_lnS"].median()), "n": len(r)}
        for name in ("oneD", "all", "all_rot"):
            row[f"share_model_{name}"] = float(r[f"Vmodel_{name}"].sum() / r[f"Var_{name}"].sum())
            row[f"total_var_{name}"] = float(r[f"Var_{name}"].sum())
            for c in ("settled", "measurement-limited", "model-limited"):
                row[f"n_{c}_{name}"] = int((r[f"class_{name}"] == c).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(path_summary, index=False, float_format="%.4f")
    a, b = per[1.0], per[0.5]
    t = pd.DataFrame({"pl_name": a["pl_name"], "teff_med": a["teff_med"], "S_med": a["S_med"],
                      "sigma_lnS": a["sigma_lnS"], "sigma_lnS_half": b["sigma_lnS"]})
    for name in ("oneD", "all"):
        t[f"Var_{name}"] = a[f"Var_{name}"]
        t[f"Var_{name}_half"] = b[f"Var_{name}"]
        t[f"gain_{name}"] = a[f"Var_{name}"] - b[f"Var_{name}"]
        t[f"class_{name}"] = a[f"class_{name}"]
        t[f"class_{name}_half"] = b[f"class_{name}"]
        t[f"class_{name}_floor"] = per["floor"][f"class_{name}"]
        t[f"fmodel_{name}_floor"] = per["floor"][f"fmodel_{name}"]
    t.sort_values("gain_oneD", ascending=False).to_csv(path_planets, index=False, float_format="%.5g")


def edge_sensitivity(rk, res, path):
    """Why the insolation, and not Teff or planet mass, limits the verdicts: how
    far each 1-D edge moves (in ln S) for a 100 K change in host Teff and per
    unit ln M, at each relevant planet's median Teff and mass, and the shift
    implied by that planet's own 1-sigma scatter (from the main-run draws)."""
    rel = relevant(res)
    half = lambda x: 0.5 * (np.percentile(x, 84) - np.percentile(x, 16))
    pl = []
    for i in rel.index:
        teff, s, m, _ = MC.planet_draws(rk.loc[i], N_DRAWS, np.random.default_rng(1000 + i))
        pl.append({"teff": np.median(teff), "M": np.median(m), "sT": half(teff), "slnM": half(np.log(m)),
                   "slnS": half(np.log(s))})
    pl = pd.DataFrame(pl)
    T, M = pl.teff.to_numpy(), pl.M.to_numpy()
    rows = []
    for k in B.ONE_D:
        ln = lambda t, mm: np.log(B.inner_edge(k, t, mm, 4.5))
        dT = np.abs(ln(T + 50, M) - ln(T - 50, M))                     # per 100 K
        dM = np.abs(ln(T, M * 1.1) - ln(T, M / 1.1)) / (2 * np.log(1.1))
        rows.append({"edge": k, "dlnS_per_100K": float(np.nanmedian(dT)), "dlnS_dlnM": float(np.nanmedian(dM)),
                     "shift_from_sigma_Teff": float(np.nanmedian(dT * pl.sT / 100)),
                     "shift_from_sigma_lnM": float(np.nanmedian(dM * pl.slnM)),
                     "median_sigma_Teff_K": float(pl.sT.median()), "median_sigma_lnM": float(pl.slnM.median()),
                     "median_sigma_lnS": float(pl.slnS.median())})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5f")


RELEVANCE_THRESHOLDS = (0.01, 0.05, 0.10)


def budget_definitions(res, path):
    """How the headline numbers depend on two definitions: the probability
    above which a planet counts as relevant, and the variance split itself.
    For the second, a planet's verdict flips when its HZ probability is above
    0.5 under at least one edge of a set and below it under another."""
    rows = []
    for thr in RELEVANCE_THRESHOLDS:
        rel = res[(res[[f"P_{k}" for k in B.INNER]] > thr).any(axis=1)]
        row = {"threshold": thr, "n_relevant": len(rel)}
        for name, keys in SETS.items():
            P = rel[[f"P_{k}" for k in keys]]
            row[f"share_model_{name}"] = float(rel[f"Vmodel_{name}"].sum() / rel[f"Var_{name}"].sum())
            row[f"n_model_limited_{name}"] = int((rel[f"class_{name}"] == "model-limited").sum())
            row[f"n_flip_{name}"] = int(((P > 0.5).any(axis=1) & (P < 0.5).any(axis=1)).sum())
            row[f"flip_planets_{name}"] = "; ".join(rel.loc[(P > 0.5).any(axis=1) & (P < 0.5).any(axis=1), "pl_name"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.4f")


TRANSFER_EXPONENTS = (0.5, 2.0, 3.0)   # spans the 1.4-2.8x difference in gravity response between K14 and ExoColumn


def atmosphere_transfer_test(rk, res, path):
    """How the atmosphere term depends on carrying the ExoColumn ratios over to
    the K13 and K14 edges. The ratio, in ln S, is scaled by each exponent for
    those four edges (HM26 keeps its own ratios), and the relevant planets are
    rerun with the same seeds as the main run."""
    rel = relevant(res)
    rows = []
    for ex in (1.0,) + TRANSFER_EXPONENTS:
        grid = AT.AtmosphereGrid(ATM_GRID, transfer={k: ex for k in AT.RATIO_KIND if not k.startswith("HM26")})
        sub = []
        for i in rel.index:
            r = rk.loc[i]
            out = MC.run_planet(r, n=N_DRAWS, seed=1000 + i, rotation=False, atmosphere=grid)
            sub.append(out)
        sub = pd.DataFrame(sub, index=rel.index)
        for prior in ("composition", "composition_rh"):
            sp = AT.three_way_split(sub, prior, B.ONE_D)
            tot = sp["Var"].sum()
            parts = sp[["Vmeas", "Vatm", "Vmodel"]].to_numpy()
            lead = np.array(["measurement", "atmosphere", "model"])[np.argmax(parts, 1)]
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = parts.max(1) / sp["Var"].to_numpy()
            cls = np.where(sp["Var"] < 0.01, "settled", np.where(frac > 0.5, lead + "-limited", "mixed"))
            rows.append({"exponent_K13_K14": ex, "prior": prior, "sumP": float(sp["Pmean"].sum()),
                         **{f"share_{c}": float(sp[f"V{c}"].sum() / tot) for c in ("meas", "atm", "model")},
                         **{f"n_{c}": int((cls == c).sum()) for c in
                            ("settled", "measurement-limited", "atmosphere-limited", "model-limited", "mixed")},
                         "atmosphere_limited": "; ".join(sorted(rel.loc[cls == "atmosphere-limited", "pl_name"]))})
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.4f")


def hwo_targets(path_stars, path_summary):
    """Contribution 5: for every dwarf in the HWO Preliminary Input Catalog
    (Tuchow et al. 2024), how much of the HZ width depends on the inner edge
    (1 M_E planet, outer edge K14), and how the exoEarth-candidate zone used in
    HWO yield studies (0.95-1.67 au for a solar twin, scaled by sqrt(L)) sits
    against the published edges."""
    hp = pd.read_csv(HPIC, sep="|", na_values=["null"], low_memory=False)
    h = hp[(hp["dwarf_fl"] == 1) & hp["st_teff"].between(2600, 7200) & hp["st_lum"].notna()
           & hp["sy_dist"].notna()].copy()
    t = h["st_teff"].to_numpy()
    age = h["st_age"].fillna(4.5).to_numpy()
    ln1 = np.log(np.vstack([B.inner_edge(k, t, 1.0, age) for k in B.ONE_D]))
    lnall = np.vstack([ln1, np.log(np.vstack([B.l13_3d_fast(t), B.wcl_inner(t, age)]))])
    lnout = np.log(B.k14_max_greenhouse(t))
    ref = np.log(np.vstack([B.k13_runaway(t), B.k14_runaway(t, 1.0), B.hm26_runaway(t, 1.0)])).mean(0)
    lo_all, hi_all = np.nanmin(lnall, 0), np.nanmax(lnall, 0)
    e_in, e_out = np.log(S_EEC[0]), np.log(S_EEC[1])
    L = 10 ** h["st_lum"].to_numpy()
    theta = lambda lns: 1000 * np.sqrt(L / np.exp(lns)) / h["sy_dist"].to_numpy()   # mas
    out = pd.DataFrame({
        "star_name": h["star_name"], "hostname": h["hostname"], "st_teff": t, "st_lum": h["st_lum"],
        "sy_dist": h["sy_dist"], "st_age_used": age,
        "contested_frac_oneD": (ln1.max(0) - ln1.min(0)) / (ln1.max(0) - lnout),
        "contested_frac_all_fast": (hi_all - lo_all) / (hi_all - lnout),
        # spread of the HZ width in ln a, relative to the reference width: the spread of the
        # expected number of HZ planets for planets spread evenly in ln a
        "width_spread_oneD": (ln1.max(0) - ln1.min(0)) / (ref - lnout),
        "eec_inner_minus_ref_lnS": e_in - ref,
        "eec_frac_past_all_oneD": np.clip(e_in - ln1.max(0), 0, None) / (e_in - e_out),
        "eec_frac_past_3Dfast": np.clip(e_in - np.log(B.l13_3d_fast(t)), 0, None) / (e_in - e_out),
        "eec_width_over_ref": (e_in - e_out) / (ref - lnout),
        "theta_inner_ref_mas": theta(ref),
        "theta_contested_oneD_mas": theta(ln1.min(0)) - theta(ln1.max(0)),
    })
    out["sptype"] = pd.cut(out["st_teff"], [2600, 3900, 5300, 6000, 7200.01], labels=["M", "K", "G", "F"], right=False)
    out.to_csv(path_stars, index=False, float_format="%.5g")
    cols = ["contested_frac_oneD", "contested_frac_all_fast", "width_spread_oneD", "eec_inner_minus_ref_lnS",
            "eec_frac_past_all_oneD", "eec_frac_past_3Dfast", "eec_width_over_ref",
            "theta_inner_ref_mas", "theta_contested_oneD_mas"]
    rows = []
    for subset, m in [("all HPIC dwarfs", np.ones(len(out), bool)), ("within 20 pc", (out["sy_dist"] <= 20).to_numpy())]:
        for sp in ["all", "F", "G", "K", "M"]:
            g = out[m] if sp == "all" else out[m & (out["sptype"] == sp).to_numpy()]
            rows.append({"subset": subset, "sptype": sp, "n": len(g), **{f"{c}_median": float(g[c].median()) for c in cols}})
    pd.DataFrame(rows).to_csv(path_summary, index=False, float_format="%.4f")


HWO_SETTINGS = {"optimistic": (20.0, 1e-11), "baseline": (40.0, 1e-10), "pessimistic": (70.0, 1e-10)}  # IWA (mas), contrast floor


def hwo_detectability(path_summary, path_stars):
    """The HWO comparison on the stars HWO is expected to survey (TSS25 Tiers 1
    and 2, Tuchow et al. 2025), weighting each part of each star's HZ by the
    single-visit completeness of an Earth-size planet there (hzbudget.hwo) for
    three telescope settings spanning the EXOSIMS ranges that TSS25 used
    (inner working angle 20-70 mas, contrast floor 1e-11 to 1e-10). Planets
    are spread evenly in ln a. For each set of stars: the share of the
    detectable EEC zone that lies above every 1-D inner edge, the spread of
    the detectable HZ (inner edge to the K14 outer edge) over the five 1-D
    edges relative to the reference edge, and the detectable EEC zone relative
    to the reference HZ."""
    from hzbudget import hwo as HW
    comp = HW.Completeness()
    hp = pd.read_csv(HPIC, sep="|", na_values=["null"], low_memory=False)
    ts = pd.read_csv(TSS25, na_values=["null"])
    m = ts.merge(hp[["star_name", "st_teff", "st_age"]], on="star_name", how="left")
    m = m[(m["TSS_tier"] <= 2) & m["st_teff"].between(2600, 7200) & m["st_lum"].notna() & m["sy_dist"].notna()].copy()
    m["sptype"] = pd.cut(m["st_teff"], [2600, 3900, 5300, 6000, 7200.01], labels=["M", "K", "G", "F"], right=False)
    e_in, e_out = S_EEC

    def weights(r, iwa, cmin, n=600):
        t, age = r.st_teff, (r.st_age if np.isfinite(r.st_age) else 4.5)
        e1 = np.array([float(B.inner_edge(k, t, 1.0, age)) for k in B.ONE_D])
        ref = float(np.exp(np.mean(np.log([B.k13_runaway(t), B.k14_runaway(t, 1.0), B.hm26_runaway(t, 1.0)]))))
        s_out = float(B.k14_max_greenhouse(t))
        lnS = np.linspace(np.log(min(s_out, e_out) * 0.99), np.log(max(e1.max(), e_in, ref) * 1.01), n)
        dl = lnS[1] - lnS[0]
        a = np.sqrt(10 ** r.st_lum / np.exp(lnS))
        c = comp.of_orbit(a, r.sy_dist, iwa, cmin) if iwa is not None else np.ones(n)
        eec = (lnS <= np.log(e_in)) & (lnS >= np.log(e_out))
        w = {"EEC": float((c * eec).sum() * dl), "EEC_past": float((c * (eec & (lnS > np.log(e1.max())))).sum() * dl),
             "ref": float((c * ((lnS <= np.log(ref)) & (lnS >= np.log(s_out)))).sum() * dl)}
        for k, e in zip(B.ONE_D, e1):
            w[k] = float((c * ((lnS <= np.log(e)) & (lnS >= np.log(s_out)))).sum() * dl)
        return w

    rows, per = [], []
    for setting, (iwa, cmin) in [("unweighted", (None, None))] + list(HWO_SETTINGS.items()):
        W = pd.DataFrame([weights(r, iwa, cmin) for r in m.itertuples()], index=m.index)
        per.append(W.add_prefix(f"{setting}_"))
        for stars, msk in [("Tier 1", m["TSS_tier"] == 1), ("Tiers 1-2", m["TSS_tier"] <= 2)]:
            for sp in ["all", "F", "G", "K", "M"]:
                sel = msk if sp == "all" else msk & (m["sptype"] == sp)
                s = W[sel].sum()
                one = s[B.ONE_D]
                rows.append({"stars": stars, "weighting": setting, "sptype": sp, "n": int(sel.sum()),
                             "n_detectable": int((W.loc[sel, "EEC"] > 0).sum()),
                             "frac_EEC_past_all_oneD": float(s["EEC_past"] / s["EEC"]) if s["EEC"] > 0 else np.nan,
                             "oneD_spread_over_ref": float((one.max() - one.min()) / s["ref"]) if s["ref"] > 0 else np.nan,
                             "EEC_over_ref": float(s["EEC"] / s["ref"]) if s["ref"] > 0 else np.nan})
    pd.DataFrame(rows).to_csv(path_summary, index=False, float_format="%.4f")
    pd.concat([m[["star_name", "TSS_tier", "st_teff", "st_lum", "sy_dist", "sptype"]]] + per, axis=1).to_csv(
        path_stars, index=False, float_format="%.5g")


def pms_history(res, path):
    """Pre-main-sequence time past each 1-D inner edge for the relevant planets
    of M dwarfs (Teff < 4000 K) with a stellar mass, from BHAC15 tracks. Present
    age from the archive, else 5 Gyr. Measurement range: the same with the
    insolation moved by -/+ 1 sigma, against the reference (geometric mean of
    the three 1-D runaway edges)."""
    tr = HI.Tracks(BHAC15)
    edges = {k: (lambda te, mp, k=k: B.inner_edge(k, te, mp, 4.5)) for k in B.ONE_D}
    ref = {"ref": lambda te, mp: np.exp(np.log(np.vstack([B.k13_runaway(te), B.k14_runaway(te, mp),
                                                          B.hm26_runaway(te, mp)])).mean(0))}
    rel = relevant(res)
    rows = []
    for _, r in rel[(rel["teff_med"] < 4000) & rel["st_mass"].notna()].iterrows():
        age = r["st_age"] if np.isfinite(r["st_age"]) and r["st_age"] > 0 else 5.0
        tt = HI.pms_runaway_time(tr, r["st_mass"], age, r["S_med"], edges, r["mass_med"])
        t0 = HI.pms_runaway_time(tr, r["st_mass"], age, r["S_med"], ref, r["mass_med"])["ref"]
        lo = HI.pms_runaway_time(tr, r["st_mass"], age, r["S_med"] * np.exp(-r["sigma_lnS"]), ref, r["mass_med"])["ref"]
        hi = HI.pms_runaway_time(tr, r["st_mass"], age, r["S_med"] * np.exp(r["sigma_lnS"]), ref, r["mass_med"])["ref"]
        inside_now = all(r["S_med"] < r[f"Sin_{k}"] for k in B.ONE_D)
        v = np.array([tt[k] for k in B.ONE_D]) / 1e6
        rows.append({"pl_name": r["pl_name"], "teff_med": r["teff_med"], "st_mass": r["st_mass"], "age_gyr": age,
                     "S_med": r["S_med"], "inside_all_oneD_now": inside_now,
                     **{f"tau_{k}_Myr": tt[k] / 1e6 for k in B.ONE_D},
                     "tau_oneD_min_Myr": v.min(), "tau_oneD_max_Myr": v.max(),
                     "tau_ref_Myr": t0 / 1e6, "tau_ref_meas_lo_Myr": lo / 1e6, "tau_ref_meas_hi_Myr": hi / 1e6})
    pd.DataFrame(rows).sort_values("teff_med").to_csv(path, index=False, float_format="%.4g")


def eccentric_time_in_hz(res, path, e_min=0.1):
    """Relevant planets with e > e_min: the fraction of each orbit spent in the HZ
    (instantaneous insolation) for each inner edge, next to P from the
    orbit-averaged insolation."""
    rel = relevant(res)
    rows = []
    for _, r in rel[rel["pl_orbeccen"] > e_min].iterrows():
        row = {"pl_name": r["pl_name"], "e": r["pl_orbeccen"], "teff_med": r["teff_med"], "S_med": r["S_med"]}
        for k in B.INNER:
            if np.isfinite(r[f"Sin_{k}"]):
                row[f"tfrac_{k}"] = HI.time_in_hz(r["S_med"], r["pl_orbeccen"], r[f"Sin_{k}"], r["S_out"])
            row[f"P_{k}"] = r[f"P_{k}"]
        tf = np.array([row.get(f"tfrac_{k}", np.nan) for k in B.ONE_D])
        row["tfrac_oneD_min"], row["tfrac_oneD_max"] = np.nanmin(tf), np.nanmax(tf)
        rows.append(row)
    pd.DataFrame(rows).sort_values("e", ascending=False).to_csv(path, index=False, float_format="%.4g")


def radius_inflation_test(res, path_planets, path_summary, p_sep=0.84):
    """Could radii tell the runaway edges apart? Steam atmospheres inflate planets
    past the runaway limit (Turbet et al. 2019, 2020), and a population test of
    that discontinuity is planned (Schlecker et al. 2024). For each pair of the
    three 1-D runaway edges, count the transiting planets (measured radius)
    that lie past one and inside the other, each at probability >= p_sep; and
    the planets whose median insolation falls between the lowest and highest
    runaway edge (the band in which the models disagree)."""
    tr = res[res["pl_rade"].notna()].copy()
    pairs = [("K13-RG", "K14-RG"), ("K13-RG", "HM26-RG"), ("HM26-RG", "K14-RG")]
    lin = np.log(tr[[f"Sin_{k}" for k in B.RUNAWAY_FAMILY]].to_numpy(float))
    tr["band_lo"], tr["band_hi"] = np.exp(lin.min(1)), np.exp(lin.max(1))
    tr["in_band"] = (tr["S_med"] > tr["band_lo"]) & (tr["S_med"] < tr["band_hi"])
    tr["band_width_lnS"] = lin.max(1) - lin.min(1)
    tr["resolves_band"] = tr["sigma_lnS"] < tr["band_width_lnS"] / 2
    rows = []
    for a, b in pairs:
        sep = ((tr[f"Pbeyond_{a}"] >= p_sep) & (tr[f"Pbeyond_{b}"] <= 1 - p_sep)) | \
              ((tr[f"Pbeyond_{b}"] >= p_sep) & (tr[f"Pbeyond_{a}"] <= 1 - p_sep))
        tr[f"separates_{a}_{b}"] = sep
        rows.append({"pair": f"{a} vs {b}", "n_transiting": len(tr), "n_separating": int(sep.sum()),
                     "separating": "; ".join(sorted(tr.loc[sep, "pl_name"]))})
    summ = pd.DataFrame(rows)
    # planets near the runaway edges: median ln S within 0.25 of the band's centre
    tr["near"] = np.abs(np.log(tr["S_med"]) - 0.5 * (lin.min(1) + lin.max(1))) < 0.25
    summ["n_near"] = int(tr["near"].sum())
    summ["n_near_resolving"] = int((tr["near"] & tr["resolves_band"]).sum())
    summ["sigma_lnS_median_near"] = float(tr.loc[tr["near"], "sigma_lnS"].median())
    summ["n_in_band"] = int(tr["in_band"].sum())
    summ["n_in_band_resolving"] = int((tr["in_band"] & tr["resolves_band"]).sum())
    summ["band_width_lnS_median_in_band"] = float(tr.loc[tr["in_band"], "band_width_lnS"].median())
    summ["sigma_lnS_median_in_band"] = float(tr.loc[tr["in_band"], "sigma_lnS"].median())
    summ.to_csv(path_summary, index=False, float_format="%.4f")
    keep = tr["in_band"] | tr[[f"separates_{a}_{b}" for a, b in pairs]].any(axis=1)
    tr.loc[keep, ["pl_name", "teff_med", "S_med", "sigma_lnS", "pl_rade", "band_lo", "band_hi", "band_width_lnS",
                  "resolves_band"] + [f"Pbeyond_{k}" for k in B.RUNAWAY_FAMILY]
           + [f"separates_{a}_{b}" for a, b in pairs]].sort_values("teff_med").to_csv(
        path_planets, index=False, float_format="%.4g")


def main(main_csv, cross_csv, july_csv, outdir):
    os.makedirs(outdir, exist_ok=True)
    cats = {"": SA.load_catalog(main_csv), "_PSCompPars_Dec": SA.load_catalog(cross_csv),
            "_PSCompPars_Jul": SA.load_catalog(july_csv)}
    # host Teff is needed by every boundary; where the default solution gives none, take it from the composite table
    cats[""] = SA.fill_host_teff(cats[""], cats["_PSCompPars_Dec"])
    sel = {}
    for tag, cat in cats.items():
        d, tab, coef = SA.select(cat)
        sel[tag] = d
        tab.to_csv(f"{outdir}/sample_selection{tag}.csv", index=False)
        if tag == "":
            np.savetxt(f"{outdir}/ms_locus_coefficients.txt", coef)
    d = sel[""]
    cmd, cmd_coef, cmd_scatter = SA.cmd_screen(d, cats["_PSCompPars_Dec"])
    d[list(cmd.columns)] = cmd
    atm = AT.AtmosphereGrid(ATM_GRID) if os.path.isfile(ATM_GRID) else None

    # recomputed vs archive insolation, for rocky planets with both, in each catalog
    for tag in cats:
        flux_check(sel[tag], f"{outdir}/flux_recompute_check{tag}.csv")

    pd.Series({"n_teff_filled_all": int(d["teff_from_composite"].sum()),
               "n_teff_filled_rocky_wide": int((d["teff_from_composite"] & d["rocky_wide"]).sum())}
              ).to_csv(f"{outdir}/teff_filled_from_composite.csv")

    rk = d[d["rocky_wide"]].reset_index(drop=True)
    runs = {"": ("archive", 1.0, "K14"), "_recomputed_flux": ("recompute", 1.0, "K14"),
            "_outerHM26": ("archive", 1.0, "HM26")}
    runs.update({f"_fallback{k:g}x": ("archive", k, "K14") for k in FALLBACK_SCALES})
    out = {}
    for suffix, (pref, fscale, outer) in runs.items():
        res = run_sample(rk, pref, fscale, outer, atm=atm if suffix == "" else None)
        res.to_csv(f"{outdir}/planet_probabilities{suffix}.csv", index=False, float_format="%.5g")
        counts_table(res, f"{outdir}/counts_by_boundary{suffix}.csv")
        out[suffix] = res
    for tag in ("_PSCompPars_Dec", "_PSCompPars_Jul"):
        rkc = sel[tag][sel[tag]["rocky_wide"]].reset_index(drop=True)
        res = run_sample(rkc)
        res.to_csv(f"{outdir}/planet_probabilities{tag}.csv", index=False, float_format="%.5g")
        counts_table(res, f"{outdir}/counts_by_boundary{tag}.csv")
        out[tag] = res

    # non-rocky planets of the main sample (appendix)
    nr = d[d["non_rocky"]].reset_index(drop=True)
    resn = run_sample(nr, seed0=500000)
    resn.to_csv(f"{outdir}/planet_probabilities_nonrocky.csv", index=False, float_format="%.5g")
    rows = []
    for grp, m in [("all non-rocky", np.ones(len(resn), bool)), ("2-6 RE or 5-50 ME", ~resn.giant.to_numpy()),
                   ("giant (>6 RE or >50 ME)", resn.giant.to_numpy())]:
        sub = resn[m]
        rows.append({"group": grp, "n_planets": len(sub),
                     **{f"sumP_{k}": float(sub[f"P_{k}"].sum(skipna=True)) for k in B.INNER},
                     **{f"N_P_gt_0.5_{k}": int((sub[f"P_{k}"] > 0.5).sum()) for k in B.INNER}})
    pd.DataFrame(rows).to_csv(f"{outdir}/counts_nonrocky.csv", index=False, float_format="%.2f")

    # summaries
    pd.DataFrame([{"fallback_scale": 1.0, **budget_summary(out[""])}] +
                 [{"fallback_scale": k, **budget_summary(out[f"_fallback{k:g}x"])} for k in FALLBACK_SCALES]
                 ).to_csv(f"{outdir}/fallback_sensitivity.csv", index=False, float_format="%.4f")
    pd.DataFrame([{"catalog": name, "n_snapshot": len(cats[tag]), "n_rocky_wide": int(sel[tag].rocky_wide.sum()),
                   "n_rocky_main": int(sel[tag].rocky_main.sum()), **budget_summary(out[tag])}
                  for name, tag in [("PS default, 2026-12-12", ""), ("PSCompPars, 2026-12-12", "_PSCompPars_Dec"),
                                    ("PSCompPars, 2026-07-11", "_PSCompPars_Jul")]]
                 ).to_csv(f"{outdir}/catalog_crosscheck.csv", index=False, float_format="%.4f")
    pd.DataFrame([{"outer_edge": "K14 maximum greenhouse", **budget_summary(out[""])},
                  {"outer_edge": "HM26 maximum greenhouse", **budget_summary(out["_outerHM26"])}]
                 ).to_csv(f"{outdir}/outer_edge_sensitivity.csv", index=False, float_format="%.4f")
    weights_sensitivity(out[""], f"{outdir}/weights_sensitivity.csv")

    # measurement precision by host type, for the physical-factor comparison
    rel = relevant(out[""])
    pd.DataFrame([{"bin": lab, "teff_lo": lo, "teff_hi": hi, "n": int(((rel.teff_med >= lo) & (rel.teff_med < hi)).sum()),
                   "sigma_lnS_median": float(rel.loc[(rel.teff_med >= lo) & (rel.teff_med < hi), "sigma_lnS"].median()),
                   "sigma_lnS_q25": float(rel.loc[(rel.teff_med >= lo) & (rel.teff_med < hi), "sigma_lnS"].quantile(0.25)),
                   "sigma_lnS_q75": float(rel.loc[(rel.teff_med >= lo) & (rel.teff_med < hi), "sigma_lnS"].quantile(0.75))}
                  for lo, hi, lab in SIGMA_LNS_BINS]).to_csv(f"{outdir}/measurement_precision_by_host.csv",
                                                              index=False, float_format="%.4f")

    # revision additions: host check, rotation, atmosphere, HWO stars, histories, radius test
    gaia_screen(out[""], cmd_coef, cmd_scatter, f"{outdir}/gaia_cmd_screen.csv")
    rotation_table(out[""], f"{outdir}/rotation_aware_3d.csv")
    if atm is not None:
        atmosphere_budget(out[""], atm, f"{outdir}/atmosphere_budget.csv", f"{outdir}/atmosphere_planets.csv",
                          f"{outdir}/atmosphere_factors.csv")
        atmosphere_transfer_test(rk, out[""], f"{outdir}/atmosphere_transfer_test.csv")
    budget_robustness(rk, out[""], f"{outdir}/budget_robustness.csv")
    precision_forecast(rk, out[""], f"{outdir}/precision_forecast.csv", f"{outdir}/precision_forecast_planets.csv")
    budget_definitions(out[""], f"{outdir}/budget_definitions.csv")
    edge_sensitivity(rk, out[""], f"{outdir}/edge_sensitivity.csv")
    hwo_targets(f"{outdir}/hwo_hpic_stars.csv", f"{outdir}/hwo_summary.csv")
    hwo_detectability(f"{outdir}/hwo_detectability.csv", f"{outdir}/hwo_detectability_stars.csv")
    pms_history(out[""], f"{outdir}/pms_runaway_time.csv")
    eccentric_time_in_hz(out[""], f"{outdir}/eccentric_time_in_hz.csv")
    radius_inflation_test(out[""], f"{outdir}/radius_inflation_planets.csv", f"{outdir}/radius_inflation_summary.csv")

    boundary_table(f"{outdir}/boundary_values.csv")
    contested_width(f"{outdir}/contested_width_vs_teff.csv")
    physical_factors(f"{outdir}/physical_factors_vs_teff.csv")
    gravity_response(f"{outdir}/gravity_response.csv")
    baseline_recount(cats["_PSCompPars_Jul"], f"{outdir}/baseline_recount_earlier_manuscript.csv")
    return d, out


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else archive_path("PS_default_2026.12.12.csv"),
         a[1] if len(a) > 1 else archive_path("PSCompPars_2026.12.12.csv"),
         a[2] if len(a) > 2 else os.path.join(HERE, "..", "PSCompPars_2026.07.11_02.37.36.csv"),
         a[3] if len(a) > 3 else os.path.join(HERE, "tables"))
