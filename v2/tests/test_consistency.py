"""Check that the tables, the figure inputs and the numbers quoted in the paper
agree with the per-planet Monte Carlo results.

Run after run_analysis.py and make_paper_inputs.py:  python -m pytest -q tests
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hzbudget import boundaries as B  # noqa: E402

T = os.path.join(HERE, "tables")
P = os.path.join(HERE, "paper")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(T, "numbers_for_text.json")),
                                reason="run run_analysis.py and make_paper_inputs.py first")


def load(name):
    return pd.read_csv(os.path.join(T, name))


def relevant(res):
    return res[(res[[f"P_{k}" for k in B.INNER]] > 0.05).any(axis=1)]


@pytest.fixture(scope="module")
def J():
    with open(os.path.join(T, "numbers_for_text.json")) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def tex():
    path = os.path.join(P, "main.tex")
    if not os.path.exists(path):          # the public repository holds no manuscript until acceptance
        pytest.skip("paper/main.tex not present")
    with open(path) as f:
        return f.read()


@pytest.mark.parametrize("suffix", ["", "_recomputed_flux", "_fallback0.5x", "_fallback2x", "_outerHM26",
                                    "_PSCompPars_Dec", "_PSCompPars_Jul"])
def test_counts_equal_planet_sums(suffix):
    res = load(f"planet_probabilities{suffix}.csv")
    c = load(f"counts_by_boundary{suffix}.csv")
    for _, row in c.iterrows():
        sub = res if row["sample"] == "wide" else res[res.rocky_main]
        p = sub[f"P_{row.boundary}"]
        assert abs(p.sum(skipna=True) - row.expected_N_in_HZ) < 0.006
        assert int((p > 0.5).sum()) == row["N_P_gt_0.5"]
        assert int(p.notna().sum()) == row.n_planets


def test_variance_split_adds_up():
    res = load("planet_probabilities.csv")
    for s in ("runaway3", "oneD", "all"):
        v = res[[f"Var_{s}", f"Vmeas_{s}", f"Vmodel_{s}"]].dropna()
        assert np.allclose(v[f"Var_{s}"], v[f"Vmeas_{s}"] + v[f"Vmodel_{s}"], atol=2e-4)


def test_numbers_file_matches_planet_table(J):
    res = load("planet_probabilities.csv")
    rel = relevant(res)
    assert J["n_rel"] == len(rel)
    assert J["n_rel_main"] == int(rel.rocky_main.sum())
    for s in ("runaway3", "oneD", "all"):
        assert J["classes"][s] == rel[f"class_{s}"].value_counts().to_dict()
        share = rel[f"Vmodel_{s}"].sum() / rel[f"Var_{s}"].sum()
        assert abs(J["share"][s] - share) < 6e-4
    assert J["n_unsettled_all"] == int((rel.class_all != "settled").sum())
    uns = rel[rel.class_oneD != "settled"]
    assert J["unsettled_oneD"] == len(uns)
    assert J["below_line"] == int((uns.sigma_lnS > uns.sigma_lnS_needed_oneD).sum())


def test_figure_inputs(J):
    """Figure 2 shows the planets not settled under all eight edges, Figure 4
    those not settled under the 1-D set, Figure 1 all relevant planets."""
    res = load("planet_probabilities.csv")
    rel = res[res[[f"P_{k}" for k in B.INNER]].max(axis=1) > 0.05]   # selection used in make_figures.py
    assert len(rel) == J["n_rel"]
    assert int((rel.class_all != "settled").sum()) == J["n_unsettled_all"]
    assert int((rel.class_oneD != "settled").sum()) == J["unsettled_oneD"]
    for f in ("fig1_boundaries", "fig2_probabilities", "fig3_contested_width", "fig4_precision", "fig5_physical_factors", "fig6_hwo"):
        fig = os.path.join(P, "figures", f + ".png")
        assert os.path.getmtime(fig) >= os.path.getmtime(os.path.join(T, "planet_probabilities.csv")), \
            f"{f}.png is older than the planet table: rerun make_figures.py"


def test_latex_tables(J):
    with open(os.path.join(P, "tab_planets.tex")) as f:
        rows = [ln for ln in f if ln.rstrip().endswith(r"\\") and "&" in ln and "colhead" not in ln]
    assert len(rows) == J["n_rel"]
    c = load("counts_by_boundary.csv")
    with open(os.path.join(P, "tab_counts.tex")) as f:
        body = f.read().split("startdata")[1].split("enddata")[0]
    for line, k in zip([ln for ln in body.splitlines() if "&" in ln], B.INNER):
        vals = [v.strip(" \\") for v in line.split("&")[1:]]
        wide = c[(c["sample"] == "wide") & (c.boundary == k)].iloc[0]
        # the CSV keeps two decimals, so allow for double rounding
        assert abs(float(vals[2]) - wide.expected_N_in_HZ) <= 0.051


def test_text_quotes_current_numbers(J, tex):
    one = J["oneD_range_wide"]
    must = [
        f"{one[0]:.1f} to {one[1]:.1f}",
        f"{J['sumP']['wide']['3D-sync']:.1f}",
        f"the {J['n_unsettled_all']} rocky planets not settled",
        f"{J['below_line']} of the {J['unsettled_oneD']}",
        f"{100 * J['share']['oneD']:.1f}\\%",
        f"{100 * J['share']['runaway3']:.1f}\\%",
        f"{100 * J['share']['all']:.1f}\\%",
        f"{J['median_improve']:.1f}",
        f"{J['sel']['Rocky, wide: R <= 2.0 RE (or M <= 5.0 ME if no radius)']} rocky planets",
    ]
    missing = [m for m in must if m not in tex]
    assert not missing, f"main.tex does not quote: {missing}"
    n_ml = len(J["model_limited_all"])
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    assert re.search(rf"\b{words[n_ml]} planets are model-limited", tex)


def test_weights_equal_row_matches_main(J):
    w = load("weights_sensitivity.csv").set_index("scheme")
    for s in ("runaway3", "oneD", "all"):
        assert abs(w.loc["equal", f"model_share_{s}"] - J["share"][s]) < 6e-4
    # the per-planet probabilities do not depend on the weights, so neither does the number of relevant planets
    assert w.n_relevant.nunique() == 1


def test_crosscheck_first_row_is_main(J):
    x = load("catalog_crosscheck.csv")
    assert x.iloc[0].catalog.startswith("PS default")
    assert int(x.iloc[0].n_rocky_wide) == J["sel"]["Rocky, wide: R <= 2.0 RE (or M <= 5.0 ME if no radius)"]
    assert abs(x.iloc[0].model_share_oneD - J["share"]["oneD"]) < 6e-4


def test_text_quotes_new_sections(J, tex):
    w = {r["scheme"]: r for r in J["weights"]}
    o = {r["outer_edge"]: r for r in J["outer_edge"]}
    x = J["crosscheck"]
    must = [
        f"{100 * w['by_family']['model_share_oneD']:.1f}",
        f"{100 * w['by_definition']['model_share_all']:.1f}",
        f"{100 * o['HM26 maximum greenhouse']['model_share_all']:.1f}",
        f"{100 * x[1]['model_share_oneD']:.1f}",
        f"{J['teq_per_lnS_K']:.0f}\\,K",
    ]
    missing = [m for m in must if m not in tex]
    assert not missing, f"main.tex does not quote: {missing}"


# ---- background-atmosphere runs of the ExoColumn model (Section "Background atmosphere")
GRID = os.path.join(HERE, "data", "exocolumn_grid", "atmosphere_grid_limits.csv")
OLD6 = os.path.join(HERE, "data", "exocolumn_grid", "exocolumn_grid_limits.csv")


@pytest.mark.skipif(not os.path.exists(GRID), reason="atmosphere grid not present")
def test_atmosphere_grid_baseline_and_table():
    g = pd.read_csv(GRID)
    st = g[["n2_bar", "co2_vmr", "rh"]].drop_duplicates()
    assert len(st) == 60 and g.groupby(["n2_bar", "co2_vmr", "rh"]).size().eq(7).all()
    key = lambda n2, co2, rh: np.isclose(g.n2_bar, n2) & np.isclose(g.co2_vmr, co2, rtol=1e-6) & np.isclose(g.rh, rh)
    b = g[key(1.0, 3.3e-4, 1.0)]
    # the baseline agrees with the published ExoColumn fits (0.4% is the fit accuracy)
    assert np.max(np.abs(b.seff_runaway.values / B.hm26_runaway(b.teff.values, 1.0) - 1)) < 0.005
    assert np.max(np.abs(b.seff_moist.values / B.hm26_moist(b.teff.values) - 1)) < 0.005
    # the earlier six-case runs are reproduced exactly by the grid (same build, same settings)
    if os.path.exists(OLD6):
        old = pd.read_csv(OLD6)
        cases = {"base": (1.0, 3.3e-4), "n2_0.5": (0.5, 3.3e-4), "n2_2": (2.0, 3.3e-4), "n2_5": (5.0, 3.3e-4),
                 "co2_1e-2": (1.0, 1e-2), "co2_5e-2": (1.0, 5e-2)}
        for c, (n2, co2) in cases.items():
            a = old[old.case == c].set_index("teff")[["seff_runaway", "seff_moist"]]
            n = g[key(n2, co2, 1.0)].set_index("teff")[["seff_runaway", "seff_moist"]].loc[a.index]
            assert np.allclose(a.values, n.values, rtol=1e-9), c
    # table cells equal the ratios in the grid
    t = open(os.path.join(P, "tab_exocolumn_axis.tex")).read()
    for st_ in [(0.5, 3.3e-4, 1.0), (5.0, 3.3e-4, 1.0), (1.0, 5e-2, 1.0), (1.0, 3.3e-4, 0.5)]:
        s_ = g[key(*st_)].set_index("teff")
        for col in ("seff_runaway", "seff_moist"):
            for r in (s_[col] / b.set_index("teff")[col]).values:
                assert f"{r:.3f}" in t


def test_three_way_split_adds_up():
    from hzbudget import atmosphere as AT
    res = load("planet_probabilities.csv")
    if "Pa_composition_K13-RG" not in res:
        pytest.skip("no atmosphere columns")
    rel = relevant(res)
    for prior in ("composition", "composition_rh", "n2", "co2", "rh"):
        sp = AT.three_way_split(rel, prior)
        ok = sp.Var.notna()
        assert np.allclose(sp.Var[ok], sp.Pmean[ok] * (1 - sp.Pmean[ok]), atol=2e-4)   # CSV keeps 5 significant figures
    # with the atmosphere pinned to the baseline the atmosphere term vanishes and P is the published-edge P
    a = load("atmosphere_budget.csv").set_index(["prior", "set"])
    for s_ in ("oneD", "runaway3"):
        r = a.loc[("composition", s_)]
        assert abs(r.share_meas + r.share_atm + r.share_model - 1) < 1e-3


def test_revision_tables(J):
    res = load("planet_probabilities.csv")
    rel = relevant(res)
    # rotation-aware set: 3-D rot equals the synchronous edge for fully locked draws and the fast edge for none
    full = rel[(rel.P_locked == 1.0) & rel["P_3D-sync"].notna()]
    assert np.allclose(full["P_3D-rot"], full["P_3D-sync"], atol=1e-9)
    none = rel[rel.P_locked == 0.0]
    assert np.allclose(none["P_3D-rot"], none["P_3D-fast"], atol=1e-9)
    assert abs(J["share"]["all_rot"] - rel.Vmodel_all_rot.sum() / rel.Var_all_rot.sum()) < 6e-4
    # Gaia screen: the first row is the main budget
    g = load("gaia_cmd_screen.csv")
    assert abs(g.iloc[0].model_share_oneD - J["share"]["oneD"]) < 6e-4
    assert int(g.iloc[0].n_flagged_wide) == int(res.cmd_flag.sum())
    # HWO summary rows match the per-star file
    hs, h = load("hwo_hpic_stars.csv"), load("hwo_summary.csv")
    r = h[(h.subset == "all HPIC dwarfs") & (h.sptype == "all")].iloc[0]
    assert int(r.n) == len(hs) and abs(r.contested_frac_oneD_median - hs.contested_frac_oneD.median()) < 1e-4
    # pre-main-sequence times are bounded by the age and ordered as the edges
    p = load("pms_runaway_time.csv")
    assert (p.tau_oneD_max_Myr <= p.age_gyr * 1e3 - 10 + 0.01).all() and (p.tau_oneD_min_Myr <= p.tau_ref_Myr + 1e-6).all()
    # eccentric planets: time fractions are fractions
    e = load("eccentric_time_in_hz.csv")
    assert ((e.tfrac_oneD_min >= 0) & (e.tfrac_oneD_max <= 1)).all() and len(e) == J["ecc_gt_0.1"]


def test_text_quotes_revision_numbers(J, tex):
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    a = {(r["prior"], r["set"]): r for r in J["atmosphere_budget"]}
    c, crh = a[("composition", "oneD")], a[("composition_rh", "oneD")]
    g = J["gaia"]
    pm = J["pms"]
    rt = J["radius_test"][0]
    hwo = {(r["subset"], r["sptype"]): r for r in J["hwo"]}
    hd = pd.DataFrame(J["hwo_detectability"])
    hdw = hd[hd.weighting != "unweighted"]
    tr = pd.DataFrame(J["atmosphere_transfer"])
    br = {(r["test"], r["subset"]): r for r in J["budget_robustness"]}
    w = J["atm_width_pct"]
    must = [
        # atmosphere term
        f"{100 * c['share_atm']:.1f}\\%", f"{100 * c['share_model']:.1f}\\%", f"{100 * c['share_meas']:.1f}\\%",
        f"{100 * crh['share_atm']:.1f}\\%", f"{100 * crh['share_model']:.1f}\\%", f"{100 * crh['share_meas']:.1f}\\%",
        f"{J['atm_grid_n_cases']} atmospheres", f"{len(J['atm_grid_edge_hits'])} of the 420",
        f"{w['n2'][0]:.1f}--{w['n2'][1]:.1f}\\%", f"{w['co2_1e-2'][0]:.1f}--{w['co2_1e-2'][1]:.1f}\\%",
        f"{w['co2_5e-2'][0]:.1f}--{w['co2_5e-2'][1]:.1f}\\%", f"{w['rh_0.5'][0]:.1f}--{w['rh_0.5'][1]:.1f}\\%",
        f"{J['atm_compare_width_pct']['family'][0]:.1f}--{J['atm_compare_width_pct']['family'][1]:.1f}\\%",
        f"{J['atm_compare_width_pct']['mass'][0]:.1f}--{J['atm_compare_width_pct']['mass'][1]:.1f}\\%",
        f"{J['l13_over_k13_pct']:.1f}\\%", f"relative humidity of about {float(np.median(list(J['rh_matching_L13'].values()))):.2f}",
        # Gaia check
        f"{int(g[0]['n_flagged_wide'])} planets of the wide sample ({int(g[0]['n_flagged_main'])} of the main",
        f"Another {int(g[0]['n_not_screenable_wide'])} planets", f"{100 * g[1]['model_share_oneD']:.1f}\\%",
        f"{100 * g[1]['model_share_all']:.1f}\\%",
        # rotation
        f"{100 * J['share']['all_rot']:.1f}\\%",
        # HWO
        f"{100 * hwo[('all HPIC dwarfs', 'K')]['eec_frac_past_all_oneD_median']:.1f}\\%",
        f"{int(hwo[('all HPIC dwarfs', 'all')]['n']):,}".replace(",", "{,}"),
        # HWO target list, weighted by detectability
        "{:.1f}--{:.1f}\\% of the detectable EEC zone".format(100 * hdw[hdw.sptype == "all"].frac_EEC_past_all_oneD.min(),
                                                           100 * hdw[hdw.sptype == "all"].frac_EEC_past_all_oneD.max()),
        "{:.1f}--{:.1f}\\% in the detectable HZ".format(100 * hdw[hdw.sptype == "all"].oneD_spread_over_ref.min(),
                                                     100 * hdw[hdw.sptype == "all"].oneD_spread_over_ref.max()),
        "share past every 1-D edge is {:.1f}--{:.1f}\\%".format(100 * hdw[hdw.sptype == "K"].frac_EEC_past_all_oneD.min(),
                                                             100 * hdw[hdw.sptype == "K"].frac_EEC_past_all_oneD.max()),
        "({:.1f}--{:.1f}\\%) in every setting".format(100 * hdw[hdw.sptype == "K"].oneD_spread_over_ref.min(),
                                                   100 * hdw[hdw.sptype == "K"].oneD_spread_over_ref.max()),
        "by {:.0f}--{:.0f}\\% (".format(100 * hdw[(hdw.sptype == "F") & (hdw.weighting != "optimistic")].oneD_spread_over_ref.min(),
                                     100 * hdw[(hdw.sptype == "F") & (hdw.weighting != "optimistic")].oneD_spread_over_ref.max()),
        # atmosphere transfer test
        "between {:.1f}\\% and {:.1f}\\%".format(100 * tr[tr.prior == "composition"].share_atm.min(),
                                                100 * tr[tr.prior == "composition"].share_atm.max()),
        "{:.1f}\\% at a factor of 0.5 to {:.1f}\\% at 2 and {:.1f}\\% at 3".format(
            *[100 * tr[(tr.prior == "composition_rh") & np.isclose(tr.exponent_K13_K14, e)].share_atm.iloc[0] for e in (0.5, 2, 3)]),
        "measurement still carries {:.0f}--{:.0f}\\%".format(100 * tr[tr.prior == "composition_rh"].share_meas.min(),
                                                          100 * tr[(tr.prior == "composition_rh") & (tr.exponent_K13_K14 != 1)].share_meas.max()),
        # robustness of the budget
        "for the 17 with $\\sigma_{{\\ln S}} < 0.1$ it is {:.1f}\\%, and {:.1f}\\% over all eight edges".format(
            100 * br[("main run", "sigma_lnS < 0.1")]["share_model_oneD"], 100 * br[("main run", "sigma_lnS < 0.1")]["share_model_all"]),
        "the 1-D model share is {:.1f}\\%, but".format(100 * br[("main run", "sigma_lnS >= 0.1")]["share_model_oneD"]),
        "changes the 1-D share only from 6.1\\% to {:.1f}\\%".format(100 * br[("mass fixed at median", "all relevant")]["share_model_oneD"]),
        "lower the 1-D model share from 6.1\\% to {:.1f}\\%".format(100 * br[("systematic floors", "all relevant")]["share_model_oneD"]),
        # pre-main sequence, radii
        f"For the {pm['n_inside_now']} relevant M-dwarf planets", f"median of {pm['tau_ref_median_Myr']}\\,Myr",
        f"{round(100 * pm['oneD_rel_spread_median'])}\\%", f"{round(100 * pm['meas_rel_spread_median'])}\\%",
        f"{pm['n_meas_gt_oneD']} of the {pm['n_inside_now']}",
        f"Of the {int(rt['n_transiting'])} transiting planets", f"{words[int(rt['n_near'])]} have a median insolation",
        f"{rt['sigma_lnS_median_near']:.2f}",
    ]
    missing = [m for m in must if m not in tex]
    assert not missing, f"main.tex does not quote: {missing}"


def test_precision_forecast(J, tex):
    """The forecast at f = 1 is the main run; the text quotes the forecast tables."""
    pf = load("precision_forecast.csv").set_index("scale")
    assert np.isclose(pf.loc["1.0", "share_model_oneD"], J["share"]["oneD"], atol=6e-4)
    assert np.isclose(pf.loc["1.0", "share_model_all"], J["share"]["all"], atol=6e-4)
    # more precise data never lower the model share
    num = pf.loc[[k for k in pf.index if k[0].isdigit()]]
    num = num.assign(f=num.index.astype(float)).sort_values("f", ascending=False)
    assert (np.diff(num.share_model_oneD) > 0).all() and (np.diff(num.share_model_all) > 0).all()
    pl = load("precision_forecast_planets.csv")
    bd = {r["threshold"]: r for r in J["budget_definitions"]}
    pr, cx, rm = J["priority"], J["forecast_crossing_sigma"], J["forecast_channels_removed_oneD"]
    fl = pf.loc["floor"]
    must = [
        f"known to about {100 * cx['all']:.1f}\\%", f"does so at about {100 * cx['oneD']:.1f}\\%",
        f"({pf.loc['0.1', 'total_var_oneD']:.2f} against {pf.loc['1.0', 'total_var_oneD']:.2f})",
        f"the 1-D model share is {100 * pf.loc['0.1', 'share_model_oneD']:.0f}\\%",
        f"{int(pf.loc['0.1', 'n_model-limited_oneD'])} planets are model-limited under the 1-D edges".replace("5 ", "five "),
        f"the 1-D model share is {100 * fl.share_model_oneD:.0f}\\% and the share over all eight edges {100 * fl.share_model_all:.0f}\\%",
        f"and {len(pr['floor_model_limited_all'])} under all eight",
        f"({rm['S_half']:.2f} of {pf.loc['1.0', 'total_var_oneD']:.2f} under the 1-D edges)",
        f"hold {100 * pr['top10_share']:.0f}\\% of the variance",
        f"as would {pr['n_settled_by_halving_oneD'] - len(pr['settled_by_halving_top10'])} other planets",
        f"$P > 0.01$ ({int(bd[0.01]['n_relevant'])} planets) or $P > 0.10$ ({int(bd[0.1]['n_relevant'])})",
        "{:.1f}\\% or {:.1f}\\% and the share over all eight edges {:.1f}\\% or {:.1f}\\%".format(
            100 * bd[0.01]["share_model_oneD"], 100 * bd[0.1]["share_model_oneD"],
            100 * bd[0.01]["share_model_all"], 100 * bd[0.1]["share_model_all"]),
        f"and {int(bd[0.05]['n_flip_all'])} do across all eight edges",
    ]
    now = set(pl.loc[pl.class_all == "model-limited", "pl_name"])
    assert now <= set(pr["floor_model_limited_all"])        # "the seven of today plus ..."
    must.append(f"the {len(now)} of today plus".replace("7 ", "seven "))
    new_at_floor = [n for n in pr["floor_model_limited_all"] if n not in now]
    for name in pr["floor_model_limited_oneD"] + new_at_floor + pr["settled_by_halving_top10"]:
        must.append(name.replace(" ", "~"))
    for name in bd[0.05]["flip_planets_oneD"].split("; "):
        must.append(name.replace(" ", "~"))
    # the channel result: S alone removes about what all three remove; Teff or mass alone almost nothing
    assert abs(rm["S_half"] - rm["0.5"]) < 0.02 * rm["0.5"]
    assert abs(rm["Teff_half"]) < 0.002 * pf.loc["1.0", "total_var_oneD"] and abs(rm["M_half"]) < 0.002 * pf.loc["1.0", "total_var_oneD"]
    # model-limited counts at the floor and the stated list sizes agree with the per-planet table
    assert len(pr["floor_model_limited_all"]) == int(fl["n_model-limited_all"]) == (pl.class_all_floor == "model-limited").sum()
    es = {r["edge"]: r for r in J["edge_sensitivity"]}
    dT = [r["dlnS_per_100K"] for r in es.values()]
    must += [f"0.002--0.004 in $\\ln S$" if (round(min(dT), 3), round(max(dT), 3)) == (0.002, 0.004) else "edge-per-100K mismatch",
             f"median $\\Teff$ error of {es['K13-RG']['median_sigma_Teff_K']:.0f}\\,K",
             f"less than {max(r['shift_from_sigma_Teff'] for r in es.values()) + 0.0005:.3f}",
             f"median scatter of {es['K13-RG']['median_sigma_lnM']:.2f} in $\\ln M$",
             f"by {es['HM26-RG']['shift_from_sigma_lnM']:.3f}--{es['K14-RG']['shift_from_sigma_lnM']:.3f}",
             f"median insolation uncertainty of {es['K13-RG']['median_sigma_lnS']:.2f}"]
    missing = [m for m in must if m not in tex]
    assert not missing, f"main.tex does not quote: {missing}"
