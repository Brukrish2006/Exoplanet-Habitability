"""Build the LaTeX tables and the numbers quoted in the text from tables/.

    python v2/make_paper_inputs.py

Run after run_analysis.py. Writes paper/tab_*.tex (all but tab_setup.tex,
which is written by hand) and tables/numbers_for_text.json. Every number in
main.tex should be traceable to one of these files; tests/test_consistency.py
checks the main ones.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hzbudget import boundaries as B   # noqa: E402

T = os.path.join(HERE, "tables")
PAPER = os.path.join(HERE, "paper")
SETS = ("runaway3", "oneD", "all", "all_rot")
NAMES = {"K13-RG": "K13 runaway", "K13-MG": "K13 moist", "K14-RG": "K14 runaway",
         "HM26-RG": "HM26 runaway", "HM26-MG": "HM26 moist", "3D-fast": "3-D fast rotator",
         "3D-sync": "3-D synchronous", "WCL": "Condensation limit"}
ABBR = {"settled": "S", "measurement-limited": "Me", "model-limited": "Mo"}


def relevant(res):
    return res[(res[[f"P_{k}" for k in B.INNER]] > 0.05).any(axis=1)].copy()


def write(name, text):
    with open(os.path.join(PAPER, name), "w") as f:
        f.write(text)


def latex_name(s):
    return s.replace("&", r"\&").replace("_", r"\_")


# ------------------------------------------------------------------ tables
def tab_boundaries():
    bv = pd.read_csv(f"{T}/boundary_values.csv").set_index("boundary")
    cols = ["3000K", "4000K", "5000K", "5780K", "7200K"]
    src = {"K13-RG": "K13 (erratum)", "K13-MG": "K13 (erratum)", "K14-RG": "K14", "HM26-RG": "HM26",
           "HM26-MG": "HM26", "3D-fast": "L13, K13 shape", "3D-sync": "K17", "WCL": "T23, L13",
           "K14-maxGH": "K14", "HM26-maxGH": "HM26"}
    names = dict(NAMES, **{"K14-maxGH": r"K14 max.\ greenhouse", "HM26-maxGH": r"HM26 max.\ greenhouse"})
    rows = []
    for k in src:
        vals = " & ".join(r"\nodata" if not np.isfinite(v) else f"{v:.3f}" for v in bv.loc[k, cols])
        rows.append(f"{names[k]} & {src[k]} & {vals} \\\\")
    write("tab_boundaries.tex", r"""\begin{deluxetable*}{llccccc}
\tablecaption{Habitable-zone boundaries used in this work, evaluated for a 1\,$M_\oplus$ planet and a 4.5\,Gyr system.\label{tab:boundaries}}
\tablehead{\colhead{Boundary} & \colhead{Source} & \multicolumn5c{$S_{\rm eff}$ at $T_{\rm eff}$ (K)} \\ \cline{3-7} \colhead{} & \colhead{} & \colhead{3000} & \colhead{4000} & \colhead{5000} & \colhead{5780} & \colhead{7200}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{K13: \citet{Kopparapu2013} with the coefficients of \citet{Kopparapu2013err}; K14: \citet{Kopparapu2014}; HM26: \citet{HaqqMisra2026}; L13: \citet{Leconte2013}; K17: \citet{Kopparapu2017}; T23: \citet{Turbet2023}. The 3-D synchronous limit is defined only for 2600--4500\,K. The condensation limit is the lower of the T23 water condensation limit (present-day flux, 4.5\,Gyr) and the 3-D fast-rotator limit. Table~\ref{tab:setup} summarizes the model set-ups and Appendix~\ref{app:coefficients} lists every coefficient.}
\end{deluxetable*}
""")


def tab_selection():
    s = pd.read_csv(f"{T}/sample_selection.csv")
    labels = ["All planets in the snapshot",
              r"Host $T_{\rm eff}$ 2600--7200\,K",
              r"Insolation available (archive value, or $L_\star$ and $a$ or $P$ and $M_\star$)",
              r"Host $\log g \ge 4.0$ (or not reported)",
              "Host within 0.4 dex of main-sequence locus",
              r"Rocky, wide: $R \le 2.0\,R_\oplus$ (or $M \le 5\,M_\oplus$ if no radius)",
              r"Rocky, main: $R \le 1.6\,R_\oplus$ (or $M \le 5\,M_\oplus$ if no radius)"]
    assert len(s) == len(labels)
    rows = [f"{lab} & {r.remaining} & {r.removed} \\\\" for lab, r in zip(labels, s.itertuples())]
    write("tab_selection.tex", r"""\begin{deluxetable}{lrr}
\tablecaption{Sample selection from the Planetary Systems table (default parameter set of each planet), 2026 December 12.\label{tab:selection}}
\tablehead{\colhead{Cut} & \colhead{Remaining} & \colhead{Removed}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Cuts are applied in order. $L_\star$ is the archive luminosity or, where none is given, $4\pi R_\star^2\sigma T_{\rm eff}^4$; $a$ is the archive semi-major axis or, where none is given, follows from the period $P$ and stellar mass $M_\star$ by Kepler's third law. The main-sequence locus is a cubic in $\log T_{\rm eff}$ fitted to hosts with $\log g \ge 4.3$.}
\end{deluxetable}
""")


def tab_counts():
    c = pd.read_csv(f"{T}/counts_by_boundary.csv")
    cr = pd.read_csv(f"{T}/counts_by_boundary_recomputed_flux.csv")
    co = pd.read_csv(f"{T}/counts_by_boundary_outerHM26.csv")
    rows = []
    for k in B.INNER:
        mn = c[(c["sample"] == "main") & (c.boundary == k)].iloc[0]
        wd = c[(c["sample"] == "wide") & (c.boundary == k)].iloc[0]
        wr = cr[(cr["sample"] == "wide") & (cr.boundary == k)].iloc[0]
        wo = co[(co["sample"] == "wide") & (co.boundary == k)].iloc[0]
        rows.append(f"{NAMES[k]} & {mn.expected_N_in_HZ:.1f} & {int(mn['N_P_gt_0.5'])} & "
                    f"{wd.expected_N_in_HZ:.1f} & {int(wd['N_P_gt_0.5'])} & {wr.expected_N_in_HZ:.1f} & "
                    f"{wo.expected_N_in_HZ:.1f} \\\\")
    write("tab_counts.tex", r"""\begin{deluxetable*}{lcccccc}
\tablecaption{Number of rocky planets in the HZ under each inner edge.\label{tab:counts}}
\tablehead{\colhead{Inner edge} & \multicolumn2c{Main sample ($R \le 1.6\,R_\oplus$)} & \multicolumn2c{Wide sample ($R \le 2.0\,R_\oplus$)} & \colhead{Wide, $L_\star/a^2$} & \colhead{Wide, HM26} \\ \colhead{} & \colhead{$\sum P$} & \colhead{$N(P>0.5)$} & \colhead{$\sum P$} & \colhead{$N(P>0.5)$} & \colhead{$\sum P$} & \colhead{outer, $\sum P$}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{$\sum P$ is the expected number of HZ planets, the sum of each planet's HZ probability. Unless stated, the outer edge is the K14 maximum greenhouse limit and the insolation is the archive value where one is given. ``Wide, $L_\star/a^2$'' recomputes every insolation from $L_\star/a^2$; ``Wide, HM26 outer'' replaces the outer edge with the HM26 maximum greenhouse limit. The 3-D synchronous edge is defined only for hosts of 2600--4500\,K, so its sums cover the """ + str(int(c[(c["sample"] == "wide") & (c.boundary == "3D-sync")].n_planets.iloc[0])) + r""" wide-sample planets (""" + str(int(c[(c["sample"] == "main") & (c.boundary == "3D-sync")].n_planets.iloc[0])) + r""" main) around such stars.}
\end{deluxetable*}
""")


def tab_crosscheck():
    x = pd.read_csv(f"{T}/catalog_crosscheck.csv")
    one = [f"sumP_{k}" for k in B.ONE_D]
    rows = []
    for _, r in x.iterrows():
        cls = lambda s: "/".join(str(int(r[f"n_{c}_{s}"])) for c in ("settled", "measurement-limited", "model-limited"))
        rows.append(f"{r.catalog} & {int(r.n_snapshot)} & {int(r.n_rocky_wide)} & {r[one].min():.1f}--{r[one].max():.1f} & "
                    f"{r['sumP_3D-sync']:.1f} & {r['sumP_WCL']:.1f} & {int(r.n_relevant)} & "
                    f"{100 * r.model_share_oneD:.1f} & {100 * r.model_share_all:.1f} & {cls('oneD')} & {cls('all')} \\\\")
    write("tab_crosscheck.tex", r"""\setlength{\tabcolsep}{3pt}
\begin{deluxetable*}{lcccccccccc}
\tabletypesize{\scriptsize}
\tablecaption{The budget from three archive tables.\label{tab:crosscheck}}
\tablehead{\colhead{Table and date} & \colhead{Planets} & \colhead{Rocky} & \colhead{$\sum P$, 1-D} & \colhead{$\sum P$,} & \colhead{$\sum P$,} & \colhead{$N(P>0.05)$} & \colhead{Model share,} & \colhead{Model share,} & \colhead{Classes, 1-D} & \colhead{Classes, all} \\ \colhead{} & \colhead{} & \colhead{(wide)} & \colhead{range} & \colhead{3-D sync.} & \colhead{cond.} & \colhead{} & \colhead{1-D (\%)} & \colhead{all (\%)} & \colhead{S/Me/Mo} & \colhead{S/Me/Mo}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{PS default: the Planetary Systems table restricted to each planet's default parameter set, our main sample. PSCompPars: the composite table, which fills each parameter from whichever reference provides it. The July snapshot is the one used by the earlier, superseded analysis. Wide rocky sample, archive insolation where given, K14 outer edge.}
\end{deluxetable*}
\setlength{\tabcolsep}{6pt}
""")


def tab_weights():
    w = pd.read_csv(f"{T}/weights_sensitivity.csv").set_index("scheme")
    label = {"equal": "Equal (default)", "by_family": "Equal per model family",
             "by_definition": "Equal per definition", "1D_vs_beyond": "1-D and beyond-1-D halves"}
    rows = []
    for sch in ["equal", "by_family", "by_definition", "1D_vs_beyond"]:
        r = w.loc[sch]
        def cell(s):
            if not np.isfinite(r.get(f"model_share_{s}", np.nan)):
                return r"\nodata & \nodata"
            cls = "/".join(str(int(r[f"n_{c}_{s}"])) for c in ("settled", "measurement-limited", "model-limited"))
            return f"{100 * r[f'model_share_{s}']:.1f} & {cls}"
        rows.append(f"{label[sch]} & {cell('oneD')} & {cell('all')} \\\\")
    write("tab_weights.tex", r"""\begin{deluxetable}{lcccc}
\tabletypesize{\footnotesize}
\tablecaption{Model share of the HZ-membership variance under different weights on the boundaries.\label{tab:weights}}
\tablehead{\colhead{Weights} & \multicolumn2c{Five 1-D edges} & \multicolumn2c{All eight edges} \\ \colhead{} & \colhead{Share (\%)} & \colhead{S/Me/Mo} & \colhead{Share (\%)} & \colhead{S/Me/Mo}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Per model family: K13, K14 and HM26 one third each, split equally between a family's edges. Per definition: runaway and moist one half each among the 1-D edges; among all eight, runaway, moist, 3-D fast rotator, 3-D synchronous and condensation one fifth each. 1-D and beyond-1-D halves: the five 1-D edges share one half and the three others the other half. Planets with $P>0.05$ under at least one edge.}
\end{deluxetable}
""")


def tab_nonrocky():
    x = pd.read_csv(f"{T}/counts_nonrocky.csv").set_index("group")
    order = ["2-6 RE or 5-50 ME", "giant (>6 RE or >50 ME)", "all non-rocky"]
    head = {"2-6 RE or 5-50 ME": r"$2$--$6\,R_\oplus$ (or $5$--$50\,M_\oplus$)",
            "giant (>6 RE or >50 ME)": r"$>6\,R_\oplus$ (or $>50\,M_\oplus$)", "all non-rocky": "All non-rocky"}
    rows = []
    for k in B.INNER:
        rows.append(f"{NAMES[k]} & " + " & ".join(f"{x.loc[g, f'sumP_{k}']:.1f}" for g in order) + r" \\")
    write("tab_nonrocky.tex", r"""\begin{deluxetable}{lccc}
\tabletypesize{\footnotesize}
\tablecaption{Expected number of non-rocky planets inside each inner edge and the K14 outer edge.\label{tab:nonrocky}}
\tablehead{\colhead{Inner edge} & """ + " & ".join(r"\colhead{" + head[g] + "}" for g in order) + r"""}
\startdata
Planets & """ + " & ".join(str(int(x.loc[g, "n_planets"])) for g in order) + r""" \\
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Planets of the main catalog whose hosts pass the cuts of Table~\ref{tab:selection} but that fail the rocky cut. The boundaries describe rocky planets with surface water, and their mass dependence is held at its $5\,M_\oplus$ value, so these numbers locate the planets (and any moons) relative to the boundaries and say nothing about their own habitability. The 3-D synchronous edge is defined only for hosts of 2600--4500\,K, which few giant planets orbit.}
\end{deluxetable}
""")


ATM_GRID = os.path.join(HERE, "data", "exocolumn_grid", "atmosphere_grid_limits.csv")
TS_MAX = 440.0     # upper end of the surface-temperature grid searched for the runaway maximum


def atm_grid():
    g = pd.read_csv(ATM_GRID)
    key = lambda n2, co2, rh: (np.isclose(g.n2_bar, n2) & np.isclose(g.co2_vmr, co2, rtol=1e-6) & np.isclose(g.rh, rh))
    base = g[key(1.0, 3.3e-4, 1.0)].set_index("teff")
    return g, key, base


def tab_physical():
    """Size of each physical factor at a cool and a Sun-like host, in ln S and in
    zero-albedo equilibrium temperature. Portrait: the physical change behind each
    factor is given in the table notes."""
    pf = pd.read_csv(f"{T}/physical_factors_vs_teff.csv").set_index("teff")
    mp = pd.read_csv(f"{T}/measurement_precision_by_host.csv").set_index("bin")
    k = (1361.0 / (4 * 5.670374419e-8)) ** 0.25 / 4
    def cell(cols, t):
        v = float(pf.loc[t, cols].abs().max())
        return r"\nodata & \nodata" if not np.isfinite(v) else f"{v:.3f} & {k * v:.0f}"
    rows_def = [
        (r"Criterion, moist vs runaway$^a$", "K13, HM26", ["definition_K13", "definition_HM26"]),
        (r"1-D radiative transfer$^b$", "K13, K14, HM26", ["rt_runaway_family_span"]),
        (r"Planet mass, 0.1--$5\,M_\oplus$$^c$", "HM26", ["mass_HM26"]),
        (r"Planet mass, 0.1--$5\,M_\oplus$$^c$", "K14", ["mass_K14"]),
    ]
    rows = [f"{a} & {b} & {cell(cols, 3000.0)} & {cell(cols, 5800.0)} \\\\" for a, b, cols in rows_def]
    if os.path.exists(ATM_GRID):
        g, key, base = atm_grid()
        def lnr(n2, co2, rh, t):
            s = g[key(n2, co2, rh)].set_index("teff")
            return float(np.log(s.loc[t, "seff_runaway"] / base.loc[t, "seff_runaway"])), bool(s.loc[t, "ts_runaway"] >= TS_MAX)
        def gcell(states, t):
            vals = [lnr(*st, t) for st in states]
            v = max(abs(x) for x, _ in vals) if len(states) == 1 else (max(x for x, _ in vals + [(0.0, False)]) - min(x for x, _ in vals + [(0.0, False)]))
            flag = "$^g$" if any(f for _, f in vals) else ""
            return f"{v:.3f}{flag} & {k * v:.0f}"
        for lab, states in [(r"Background N$_2$, 0.5--5\,bar$^d$", [(0.5, 3.3e-4, 1.0), (2.0, 3.3e-4, 1.0), (5.0, 3.3e-4, 1.0)]),
                            (r"CO$_2$, $3.3\times10^{-4}$ to 5\%$^d$", [(1.0, 5e-2, 1.0)]),
                            (r"Relative humidity, 1 to 0.5$^d$", [(1.0, 3.3e-4, 0.5)])]:
            rows.append(f"{lab} & HM26 code, our runs & {gcell(states, 3000.0)} & {gcell(states, 5780.0)} \\\\")
    rows += [f"{a} & {b} & {cell(cols, 3000.0)} & {cell(cols, 5800.0)} \\\\" for a, b, cols in [
        (r"3-D, fast rotator$^e$", "L13 vs 1-D", ["clouds_3D_fast"]),
        (r"3-D, synchronous rotator$^e$", "K17 vs 1-D", ["clouds_3D_sync"]),
        (r"Steam-atmosphere start$^f$", "T23 vs 1-D", ["steam_start_WCL"])]]
    meas = lambda b: f"{2 * mp.loc[b, 'sigma_lnS_median']:.2f} & {k * 2 * mp.loc[b, 'sigma_lnS_median']:.0f}"
    rows.append(r"Measurement, 68\% width of $\ln S$ & Median planet & " + meas("M") + " & " + meas("F-G") + r" \\")
    write("tab_physical.tex", r"""\begin{deluxetable*}{llcccc}
\tabletypesize{\footnotesize}
\tablecaption{What moves the inner edge, and by how much.\label{tab:physical}}
\tablehead{\colhead{Factor} & \colhead{Edges or model} & \multicolumn2c{$T_{\rm eff} = 3000$\,K} & \multicolumn2c{$T_{\rm eff} = 5800$\,K} \\ \colhead{} & \colhead{} & \colhead{$|\Delta\ln S|$} & \colhead{$\Delta T_{\rm eq}$ (K)} & \colhead{$|\Delta\ln S|$} & \colhead{$\Delta T_{\rm eq}$ (K)}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{$|\Delta\ln S|$ is the shift of the inner edge in the logarithm of insolation; it equals twice the fractional shift in orbital distance. $\Delta T_{\rm eq} = """ + f"{k:.1f}" + r"""\,{\rm K}\times|\Delta\ln S|$ is the matching change in zero-albedo equilibrium temperature for a planet near $S = 1$. Physical change behind each row: $^a$stratospheric H$_2$O reaching $3\times10^{-3}$ against the thermal-emission limit; $^b$H$_2$O line data, continuum and radiative-transfer scheme; $^c$surface gravity sets the saturated H$_2$O column ($\propto e_{\rm sat}/g$); $^d$our ExoColumn runaway limits at Earth gravity (Section~\ref{sec:atmosphere}), 5780\,K standing in for 5800\,K: span over 0.5, 1, 2 and 5\,bar of N$_2$; 5\% CO$_2$ against the baseline; a troposphere at 50\% relative humidity against a saturated one; $^e$clouds and circulation, measured from the geometric mean of the three 1-D runaway edges for $1\,M_\oplus$, the synchronous edge defined only below 4500\,K; $^f$an ocean must first condense, measured from the same mean; $^g$a lower bound, because the runaway maximum lies at the upper end of the surface-temperature grid. The measurement row gives the median 68\% width of $\ln S$ for the planets with $P>0.05$ under at least one edge around M dwarfs (3000\,K column) and F--G stars (5800\,K column); Figure~\ref{fig:physical} shows all three host classes.}
\end{deluxetable*}
""")


def tab_atmosphere():
    """ExoColumn inner edges for other atmospheres, as ratios to the baseline
    (replaces the earlier six-case table; same label)."""
    g, key, base = atm_grid()
    cols = [("N$_2$", "0.5\\,bar", (0.5, 3.3e-4, 1.0)), ("N$_2$", "2\\,bar", (2.0, 3.3e-4, 1.0)),
            ("N$_2$", "5\\,bar", (5.0, 3.3e-4, 1.0)), ("CO$_2$", "0.1\\%", (1.0, 1e-3, 1.0)),
            ("CO$_2$", "1\\%", (1.0, 1e-2, 1.0)), ("CO$_2$", "5\\%", (1.0, 5e-2, 1.0)),
            ("RH", "0.75", (1.0, 3.3e-4, 0.75)), ("RH", "0.5", (1.0, 3.3e-4, 0.5))]
    lines = []
    for kind, col, ts in (("Runaway", "seff_runaway", "ts_runaway"), ("Moist greenhouse", "seff_moist", None)):
        lines.append(r"\multicolumn{9}{l}{\textit{" + kind + r" limit}} \\")
        for t in sorted(base.index):
            cells = []
            for _, _, st in cols:
                srow = g[key(*st)].set_index("teff").loc[t]
                v = srow[col] / base.loc[t, col]
                flag = r"$^\dagger$" if ts and srow[ts] >= TS_MAX else ""
                cells.append(f"{v:.3f}{flag}")
            lines.append(f"{int(t)} & " + " & ".join(cells) + r" \\")
    write("tab_exocolumn_axis.tex", r"""\begin{deluxetable*}{rcccccccc}
\tabletypesize{\footnotesize}
\tablecaption{Inner edge of ExoColumn for other atmospheres, as a ratio to the baseline (1\,bar N$_2$, CO$_2$ $3.3\times10^{-4}$, saturated troposphere).\label{tab:exocolumn_axis}}
\tablehead{\colhead{$T_{\rm eff}$} & \multicolumn3c{N$_2$ pressure} & \multicolumn3c{CO$_2$ mixing ratio} & \multicolumn2c{Relative humidity} \\ \colhead{(K)} & """
          + " & ".join(r"\colhead{" + c[1] + "}" for c in cols) + r"""}
\startdata
""" + "\n".join(lines) + r"""
\enddata
\tablecomments{ExoColumn runs at Earth gravity, changing one quantity from the baseline at a time; the full grid crosses all four N$_2$ pressures, five CO$_2$ mixing ratios ($3.3\times10^{-4}$, $10^{-3}$, $3\times10^{-3}$, $10^{-2}$, $5\times10^{-2}$) and three humidities and is in the data release. The baseline reproduces the published limits to better than 0.005\%. A dagger marks a runaway maximum found at the upper end (440\,K) of the searched surface-temperature grid, so the limit is a lower bound.}
\end{deluxetable*}
""")


def tab_atmbudget():
    a = pd.read_csv(f"{T}/atmosphere_budget.csv")
    a = a[a["set"] == "oneD"].set_index("prior")
    lab = {"composition": r"N$_2$ and CO$_2$", "n2": r"N$_2$ only", "co2": r"CO$_2$ only",
           "rh": "Humidity only", "composition_rh": r"N$_2$, CO$_2$ and humidity"}
    rng = {"composition": r"0.5--5\,bar; $3.3\times10^{-4}$--5\%; RH 1", "n2": r"0.5--5\,bar", "co2": r"$3.3\times10^{-4}$--5\%",
           "rh": r"RH 0.5--1", "composition_rh": r"as above; RH 0.5--1"}
    rows = []
    for p in ("n2", "co2", "composition", "rh", "composition_rh"):
        r = a.loc[p]
        rows.append(f"{lab[p]} & {rng[p]} & {int(r.n_states)} & {100 * r.share_meas:.1f} & {100 * r.share_atm:.1f} & "
                    f"{100 * r.share_model:.1f} & {int(r.n_settled)} & {int(r['n_measurement-limited'])} & "
                    f"{int(r['n_atmosphere-limited'])} & {int(r['n_model-limited'])} & {int(r.n_mixed)} \\\\")
    write("tab_atmbudget.tex", r"""\begin{deluxetable*}{llccccccccc}
\tabletypesize{\footnotesize}
\tablecaption{Three-way split of the HZ-membership variance over the five 1-D edges, with the background atmosphere varied in ExoColumn.\label{tab:atmbudget}}
\tablehead{\colhead{Atmosphere varied} & \colhead{Range (log-uniform; RH uniform)} & \colhead{States} & \multicolumn3c{Share of variance (\%)} & \multicolumn5c{Planets} \\ \colhead{} & \colhead{} & \colhead{} & \colhead{Meas.} & \colhead{Atm.} & \colhead{Model} & \colhead{S} & \colhead{Me} & \colhead{A} & \colhead{Mo} & \colhead{Mix}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Shares are summed over the """ + str(int(a.iloc[0].n_relevant)) + r""" planets with $P > 0.05$ under at least one edge (Equation~\ref{eq:split3}). Each 1-D edge is multiplied by the ExoColumn ratio of the atmosphere state to the baseline (runaway ratios for runaway edges, moist ratios for moist edges). Classes: S settled (total variance $<0.01$), Me measurement-, A atmosphere- and Mo model-limited (that part $>50\%$ of the planet's variance), Mix none above 50\%.}
\end{deluxetable*}
""")


def tab_hwo():
    h = pd.read_csv(f"{T}/hwo_summary.csv")
    rows = []
    for subset, lab in [("all HPIC dwarfs", "All"), ("within 20 pc", r"$\le 20$\,pc")]:
        for sp in ("F", "G", "K", "M"):
            r = h[(h.subset == subset) & (h.sptype == sp)].iloc[0]
            rows.append(f"{lab} & {sp} & {int(r.n)} & {100 * r.width_spread_oneD_median:.1f} & "
                        f"{100 * r.contested_frac_all_fast_median:.1f} & {r.eec_inner_minus_ref_lnS_median:+.3f} & "
                        f"{100 * r.eec_frac_past_all_oneD_median:.1f} & {r.theta_inner_ref_mas_median:.0f} & "
                        f"{r.theta_contested_oneD_mas_median:.1f} \\\\")
    write("tab_hwo.tex", r"""\begin{deluxetable*}{llrcccccc}
\tabletypesize{\footnotesize}
\tablecaption{The inner edge around the stars of the HWO Preliminary Input Catalog (medians per spectral class).\label{tab:hwo}}
\tablehead{\colhead{Stars} & \colhead{Class} & \colhead{$N$} & \colhead{1-D width spread} & \colhead{Contested, 1-D+3-D+WCL} & \colhead{$\ln S_{\rm EEC} - \ln S_{\rm ref}$} & \colhead{EEC past all 1-D} & \colhead{$\theta_{\rm in}$} & \colhead{$\Delta\theta_{\rm in}$, 1-D} \\ \colhead{} & \colhead{} & \colhead{} & \colhead{(\%)} & \colhead{(\%)} & \colhead{} & \colhead{(\%)} & \colhead{(mas)} & \colhead{(mas)}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Dwarfs of the HPIC \citep{Tuchow2024} with $2600 \le T_{\rm eff} \le 7200$\,K, a luminosity and a distance; classes F ($\ge 6000$\,K), G (5300--6000\,K), K (3900--5300\,K), M ($<3900$\,K). For a $1\,M_\oplus$ planet with the K14 outer edge. 1-D width spread: range of the HZ width in $\ln a$ over the five 1-D edges, relative to the width with the reference edge (geometric mean of the three 1-D runaway edges), which is the spread in the expected number of HZ planets for planets spread evenly in $\ln a$. Contested: share of the HZ width over the five 1-D edges, the 3-D fast-rotator edge and the condensation limit. EEC: the exoEarth-candidate zone of HWO yield studies, 0.95--1.67\,au for a solar twin scaled by $\sqrt{L}$ \citep{Stark2024}; ``past all 1-D'' is the share of its width (in $\ln a$) at insolations above every 1-D inner edge. $\theta_{\rm in}$: angular separation of the reference inner edge; $\Delta\theta_{\rm in}$: angular width of the band between the 1-D inner edges.}
\end{deluxetable*}
""")


def tab_hwo_tss():
    h = pd.read_csv(f"{T}/hwo_detectability.csv")
    lab = {"unweighted": "none", "optimistic": "20\\,mas, $10^{-11}$", "baseline": "40\\,mas, $10^{-10}$",
           "pessimistic": "70\\,mas, $10^{-10}$"}
    rows = []
    for stars in ("Tier 1", "Tiers 1-2"):
        for wt in ("unweighted", "optimistic", "baseline", "pessimistic"):
            g = h[(h.stars == stars) & (h.weighting == wt)].set_index("sptype")
            past = " & ".join(f"{100 * g.loc[sp, 'frac_EEC_past_all_oneD']:.1f}" for sp in ("all", "G", "K", "M"))
            spread = " & ".join(f"{100 * g.loc[sp, 'oneD_spread_over_ref']:.1f}" for sp in ("all", "F", "G", "K"))
            rows.append(f"{stars.replace('-', '--')} & {lab[wt]} & {int(g.loc['all', 'n_detectable'])} & {past} & {spread} \\\\")
    n = h[(h.weighting == "unweighted")].set_index(["stars", "sptype"])["n"]
    counts = ", ".join(f"{int(n[('Tiers 1-2', sp)])} {sp}" for sp in ("F", "G", "K", "M"))
    counts1 = ", ".join(f"{int(n[('Tier 1', sp)])} {sp}" for sp in ("F", "G", "K", "M"))
    write("tab_hwo_tss.tex", r"""\begin{deluxetable*}{llrcccccccc}
\tabletypesize{\footnotesize}
\tablecaption{The exoEarth-candidate zone and the 1-D inner edges on the HWO target list, weighted by the chance of detecting an Earth-size planet.\label{tab:hwotss}}
\tablehead{\colhead{Stars} & \colhead{IWA, contrast} & \colhead{$N_{\rm det}$} & \multicolumn{4}{c}{EEC past all 1-D (\%)} & \multicolumn{4}{c}{1-D spread (\%)} \\ \cline{4-7} \cline{8-11} \colhead{} & \colhead{} & \colhead{} & \colhead{All} & \colhead{G} & \colhead{K} & \colhead{M} & \colhead{All} & \colhead{F} & \colhead{G} & \colhead{K}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Stars of the HWO target star list \citep{Tuchow2025}: Tier 1 (""" + counts1 + r""") and Tiers 1--2 together (""" + counts + r"""), the stars with $2600 \le T_{\rm eff} \le 7200$\,K; classes as in Table~\ref{tab:hwo}. Each part of a star's HZ is weighted by the single-visit completeness of an Earth-size planet there (isotropic orbit orientation, uniform phase, Lambert phase function, geometric albedo 0.2) for the given inner working angle and contrast floor, with planets spread evenly in $\ln a$, and sums run over the stars of each set; ``none'' gives every part equal weight. $N_{\rm det}$: stars with a detectable part of the EEC zone. EEC past all 1-D: detectable width of the EEC zone at insolations above every 1-D inner edge, as a share of its whole detectable width. 1-D spread: range, over the five 1-D edges, of the detectable width of the HZ (inner edge to the K14 outer edge), relative to that with the reference edge.}
\end{deluxetable*}
""")


def tab_robustness():
    b = pd.read_csv(f"{T}/budget_robustness.csv")
    lab = {("main run", "all relevant"): "All relevant planets",
           ("main run", "M dwarfs"): r"Hosts $< 3900$\,K", ("main run", "K dwarfs"): r"Hosts 3900--5300\,K",
           ("main run", "F-G stars"): r"Hosts $\ge 5300$\,K",
           ("main run", "sigma_lnS < 0.1"): r"$\sigma_{\ln S} < 0.1$", ("main run", "sigma_lnS >= 0.1"): r"$\sigma_{\ln S} \ge 0.1$",
           ("main run", "measured or minimum mass"): "Measured or minimum mass", ("main run", "mass from radius"): "Mass from radius",
           ("mass fixed at median", "all relevant"): "Planet mass fixed at its median",
           ("systematic floors", "all relevant"): "Systematic floors on $T_{\rm eff}$ and $S$"}
    rows = []
    for _, r in b.iterrows():
        rows.append(f"{lab[(r.test, r.subset)]} & {int(r.n)} & {100 * r.share_model_oneD:.1f} & "
                    f"{int(r['n_model-limited_oneD'])} & {100 * r.share_model_all:.1f} & {int(r['n_model-limited_all'])} \\\\")
    write("tab_robustness.tex", r"""\begin{deluxetable}{lccccc}
\tabletypesize{\scriptsize}
\tablecaption{Model share of the HZ-membership variance in subsets of the 51 relevant planets and in two further sensitivity runs.\label{tab:robustness}}
\tablehead{\colhead{Planets or run} & \colhead{$N$} & \multicolumn{2}{c}{1-D edges} & \multicolumn{2}{c}{All eight} \\ \colhead{} & \colhead{} & \colhead{Share (\%)} & \colhead{$N_{\rm Mo}$} & \colhead{Share (\%)} & \colhead{$N_{\rm Mo}$}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Share: model term of Equation~(\ref{eq:split}) summed over the planets, as a share of their total variance. $N_{\rm Mo}$: model-limited planets. The last two rows rerun all 51 planets with the same random draws, once with each planet's mass held at the median of its draws, and once with lognormal scatter of 2.4\% in $T_{\rm eff}$ and 4\% in $S$ added in quadrature, the systematic floors that \citet{Tayar2022} find for the temperature, luminosity and mass of solar-type hosts.}
\end{deluxetable}
""")


def tab_priority():
    t = pd.read_csv(f"{T}/precision_forecast_planets.csv").head(10)
    ab = {"settled": "S", "measurement-limited": "Me", "model-limited": "Mo"}
    rows = []
    for _, r in t.iterrows():
        rows.append(f"{latex_name(r.pl_name)} & {r.teff_med:.0f} & {r.S_med:.2f} & {r.sigma_lnS:.2f} & "
                    f"{r.Var_oneD:.3f} & {r.gain_oneD:.3f} & {ab[r.class_oneD]}$\\to${ab[r.class_oneD_half]} \\\\")
    allp = pd.read_csv(f"{T}/precision_forecast_planets.csv")
    share = t.gain_oneD.sum() / allp.gain_oneD.sum()
    write("tab_priority.tex", r"""\begin{deluxetable}{lcccccc}
\tabletypesize{\scriptsize}
\tablecaption{The ten planets whose HZ status would gain most from halving their measurement errors.\label{tab:priority}}
\tablehead{\colhead{Planet} & \colhead{$T_{\rm eff}$ (K)} & \colhead{$S$} & \colhead{$\sigma_{\ln S}$} & \colhead{Var} & \colhead{Removed} & \colhead{Class}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Var: HZ-membership variance under the five 1-D edges (Equation~\ref{eq:split}). Removed: the part of it that disappears when the planet's scatter in $T_{\rm eff}$, $\ln S$ and $\ln M$ is halved (same random draws). Together these ten planets hold """ + f"{100 * share:.0f}" + r"""\% of the variance that halving every relevant planet's errors would remove. Class: 1-D class now and with halved errors (S settled, Me measurement-limited, Mo model-limited).}
\end{deluxetable}
""")


def tab_eccentric():
    e = pd.read_csv(f"{T}/eccentric_time_in_hz.csv")
    one = [f"P_{k}" for k in B.ONE_D]
    f2 = lambda v: r"\nodata" if not np.isfinite(v) else f"{v:.2f}"
    rows = []
    for _, r in e.iterrows():
        rows.append(f"{latex_name(r.pl_name)} & {r.e:.2f} & {r.S_med:.2f} & {r[one].min():.2f}--{r[one].max():.2f} & "
                    f"{r.tfrac_oneD_min:.2f}--{r.tfrac_oneD_max:.2f} & {f2(r['P_3D-fast'])} & {f2(r['tfrac_3D-fast'])} \\\\")
    write("tab_eccentric.tex", r"""\begin{deluxetable}{lcccccc}
\tabletypesize{\scriptsize}
\tablecaption{Eccentric planets: HZ probability from the orbit-averaged insolation against the fraction of the orbit spent in the HZ.\label{tab:eccentric}}
\tablehead{\colhead{Planet} & \colhead{$e$} & \colhead{$S$} & \colhead{$P$, 1-D} & \colhead{Time in HZ, 1-D} & \colhead{$P$, 3-D f.} & \colhead{Time, 3-D f.}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Planets with $e > 0.1$ and $P > 0.05$ under at least one edge. $S$ is the median orbit-averaged insolation. Time in HZ: fraction of the orbit (at the median $S$ and archive $e$) during which the instantaneous insolation lies between the K14 outer edge and the inner edge; ranges span the five 1-D edges.}
\end{deluxetable}
""")


def tab_pms():
    p = pd.read_csv(f"{T}/pms_runaway_time.csv")
    p = p[p.inside_all_oneD_now]
    rows = [f"{latex_name(r.pl_name)} & {r.teff_med:.0f} & {r.st_mass:.2f} & {r.age_gyr:.1f} & {r.tau_ref_Myr:.0f} & "
            f"{r.tau_oneD_min_Myr:.0f}--{r.tau_oneD_max_Myr:.0f} & {r.tau_ref_meas_lo_Myr:.0f}--{r.tau_ref_meas_hi_Myr:.0f} \\\\"
            for _, r in p.iterrows()]
    write("tab_pms.tex", r"""\begin{deluxetable}{lcccccc}
\tabletypesize{\scriptsize}
\tablecaption{Time spent past the inner edge on the pre-main sequence, for M-dwarf planets now inside every 1-D edge.\label{tab:pms}}
\tablehead{\colhead{Planet} & \colhead{$T_{\rm eff}$} & \colhead{$M_\star$} & \colhead{Age} & \colhead{$\tau_{\rm ref}$} & \colhead{$\tau$, 1-D} & \colhead{$\tau_{\rm ref}$, $\pm1\sigma$} \\ \colhead{} & \colhead{(K)} & \colhead{($M_\odot$)} & \colhead{(Gyr)} & \colhead{(Myr)} & \colhead{(Myr)} & \colhead{(Myr)}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Time after 10\,Myr during which the planet's insolation, scaled with the BHAC15 luminosity of its host \citep{Baraffe2015}, exceeded the inner edge at the track's $T_{\rm eff}$. $\tau_{\rm ref}$: for the geometric mean of the three 1-D runaway edges; $\tau$, 1-D: range over the five 1-D edges; last column: $\tau_{\rm ref}$ with the present insolation moved by $\mp1\sigma$. Age 5\,Gyr where the archive gives none.}
\end{deluxetable}
""")


def tab_planets(rel):
    f2 = lambda v: r"\nodata" if not np.isfinite(v) else f"{v:.2f}"
    one = [f"P_{k}" for k in B.ONE_D]
    rows = []
    for _, r in rel.sort_values("teff_med").iterrows():
        name = latex_name(r.pl_name) + ("" if r.rocky_main else "$^a$")
        rows.append(" & ".join([
            name, f"{r.teff_med:.0f}", f"{r.S_med:.2f}", f"{r.sigma_lnS:.2f}", f"{r.mass_med:.1f}",
            f"{r[one].min():.2f}--{r[one].max():.2f}", f2(r["P_3D-fast"]), f2(r["P_3D-sync"]), f2(r["P_locked"]),
            f2(r["P_WCL"]), f2(r.fmodel_oneD), f2(r.fmodel_all),
            f"{ABBR[r.class_oneD]}/{ABBR[r.class_all]}"]) + r" \\")
    write("tab_planets.tex", r"""\setlength{\tabcolsep}{3pt}
\begin{deluxetable*}{lcccccccccccc}
\tabletypesize{\scriptsize}
\tablecaption{HZ probabilities for the """ + str(len(rel)) + r""" rocky planets with $P > 0.05$ under at least one inner edge.\label{tab:planets}}
\tablehead{\colhead{Planet} & \colhead{$T_{\rm eff}$} & \colhead{$S$} & \colhead{$\sigma_{\ln S}$} & \colhead{$M_p$} & \colhead{$P$, 1-D} & \colhead{$P$, 3-D fast} & \colhead{$P$, 3-D sync.} & \colhead{$P_{\rm lock}$} & \colhead{$P$, cond.} & \colhead{$f_{\rm model}$, 1-D} & \colhead{$f_{\rm model}$, all} & \colhead{Class} \\ \colhead{} & \colhead{(K)} & \colhead{($S_\oplus$)} & \colhead{} & \colhead{($M_\oplus$)} & \colhead{range} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{$T_{\rm eff}$, $S$ and $M_p$ are medians of the Monte Carlo draws; $M_p$ is forecast from radius where no measured mass is given. ``$P$, 1-D range'' spans the five 1-D inner edges. $P_{\rm lock}$ is the fraction of draws in which the planet is tidally locked by the system age (Section~\ref{sec:boundaries}). $f_{\rm model}$ is the model share of the HZ-indicator variance. Class: S settled, Me measurement-limited, Mo model-limited, for the 1-D set and for all eight edges. $^a$Not in the main ($R \le 1.6\,R_\oplus$) sample.}
\end{deluxetable*}
\setlength{\tabcolsep}{6pt}
""")


def sci(v):
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    if e == 0:
        return f"${v:.4f}$"
    return rf"${v / 10 ** e:.4f}\times10^{{{e}}}$"


def tab_coefficients():
    polys = [("K13 runaway", "K13 erratum", B.K13["runaway"]),
             ("K13 moist", "K13 erratum", B.K13["moist"]),
             (r"K14 runaway, $0.1\,M_\oplus$", "K14", B.K14["runaway_0.1"]),
             (r"K14 runaway, $1\,M_\oplus$", "K14", B.K14["runaway_1"]),
             (r"K14 runaway, $5\,M_\oplus$", "K14", B.K14["runaway_5"]),
             (r"K14 max.\ greenhouse (outer edge)", "K14", B.K14["max_gh"]),
             (r"HM26 runaway, $1\,M_\oplus$", "HM26", B.HM26["runaway"]),
             ("HM26 moist", "HM26", B.HM26["moist"]),
             (r"HM26 max.\ greenhouse", "HM26", B.HM26["max_gh"])]
    rows = [f"{n} & {s} & " + " & ".join(sci(v) for v in c) + r" \\" for n, s, c in polys]
    write("tab_coefficients.tex", r"""\begin{deluxetable*}{llccccc}
\tablecaption{Coefficients of Equation~(\ref{eq:poly}) for every polynomial boundary used.\label{tab:coefficients}}
\tablehead{\colhead{Boundary} & \colhead{Source} & \colhead{$S_{{\rm eff},\odot}$} & \colhead{$a$} & \colhead{$b$} & \colhead{$c$} & \colhead{$d$}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{$T_\star = T_{\rm eff} - 5780$\,K. K13 values are those of the erratum \citep{Kopparapu2013err}, which replace the coefficients printed in \citet{Kopparapu2013}. The 3-D fast-rotator edge is the K13 runaway polynomial multiplied by $1.0997/1.0385$.}
\end{deluxetable*}
""")
    # per-mass ExoColumn grid and the K17 synchronous edge
    g = B.HM26_GRID_RUNAWAY
    rows = []
    for i, t in enumerate(B.HM26_GRID_TEFF):
        k17 = ""
        j = np.where(B.K17_TEFF == t)[0]
        k17 = f"{B.K17_LAST_STABLE[j[0]]:.3f}" if j.size else r"\nodata"
        rows.append(f"{t:.0f} & {g[0.1][i]:.4f} & {g[1.0][i]:.4f} & {g[5.0][i]:.4f} & "
                    f"{g[0.1][i] / g[1.0][i]:.4f} & {g[5.0][i] / g[1.0][i]:.4f} & {k17} \\\\")
    write("tab_hm26grid.tex", r"""\begin{deluxetable}{lcccccc}
\tabletypesize{\footnotesize}
\tablecaption{ExoColumn runaway limits by planet mass, and the 3-D synchronous edge.\label{tab:hm26grid}}
\tablehead{\colhead{$T_{\rm eff}$} & \multicolumn3c{HM26 runaway $S_{\rm eff}$} & \multicolumn2c{Ratio to $1\,M_\oplus$} & \colhead{K17} \\ \colhead{(K)} & \colhead{$0.1\,M_\oplus$} & \colhead{$1\,M_\oplus$} & \colhead{$5\,M_\oplus$} & \colhead{$0.1\,M_\oplus$} & \colhead{$5\,M_\oplus$} & \colhead{}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{HM26 columns: ExoColumn runs released with \citet{HaqqMisra2026} (files \texttt{reference/planet\_mass/hz\_mass\_m*.npz} of the public code, copied into our data release). K17: $S_{\rm eff}$ of the last converged 3-D simulation for each star in Table~1 of \citet{Kopparapu2017}; we interpolate linearly between them. Turbet et al.'s condensation limits are their Table~2 \citep{Turbet2023}, reproduced in our boundary library.}
\end{deluxetable}
""")


def tab_fallback(fs):
    one = [f"sumP_{k}" for k in B.ONE_D]
    rows = []
    for _, r in fs.sort_values("fallback_scale").iterrows():
        cls = lambda s: "/".join(str(int(r[f"n_{c}_{s}"])) for c in ("settled", "measurement-limited", "model-limited"))
        rows.append(f"{r.fallback_scale:g} & {int(r.n_relevant)} & {r[one].min():.1f}--{r[one].max():.1f} & "
                    f"{r['sumP_3D-sync']:.1f} & {100 * r.model_share_oneD:.1f} & {100 * r.model_share_all:.1f} & "
                    f"{cls('oneD')} & {cls('all')} \\\\")
    write("tab_fallback.tex", r"""\begin{deluxetable*}{cccccccc}
\tablecaption{Sensitivity to the default errors used where the archive gives none.\label{tab:fallback}}
\tablehead{\colhead{Scale} & \colhead{$N(P>0.05)$} & \colhead{$\sum P$, 1-D} & \colhead{$\sum P$, 3-D sync.} & \colhead{Model share, 1-D} & \colhead{Model share, all} & \colhead{Classes, 1-D} & \colhead{Classes, all} \\ \colhead{} & \colhead{} & \colhead{range} & \colhead{} & \colhead{(\%)} & \colhead{(\%)} & \colhead{S/Me/Mo} & \colhead{S/Me/Mo}}
\startdata
""" + "\n".join(rows) + r"""
\enddata
\tablecomments{Scale multiplies every default error (100\,K in $T_{\rm eff}$, 10\% in insolation and semi-major axis, 0.04\,dex in luminosity, 5\% in stellar radius, 10\% in stellar mass, 0.05 in $e$, 30\% in planet mass, 5\% in planet radius). Wide sample, archive insolation where given. Classes are counted among the planets with $P > 0.05$ under at least one edge in that run.}
\end{deluxetable*}
""")


# ------------------------------------------------------------------ numbers
def numbers(res, rel, fs):
    J = {}
    sel = pd.read_csv(f"{T}/sample_selection.csv")
    J["sel"] = dict(zip(sel.step, sel.remaining.astype(int)))
    J["flux_check"] = pd.read_csv(f"{T}/flux_recompute_check.csv", index_col=0).iloc[:, 0].to_dict()
    for tag in ("_PSCompPars_Dec", "_PSCompPars_Jul"):
        J[f"flux_check{tag}"] = pd.read_csv(f"{T}/flux_recompute_check{tag}.csv", index_col=0).iloc[:, 0].to_dict()
    J["teff_filled"] = pd.read_csv(f"{T}/teff_filled_from_composite.csv", index_col=0).iloc[:, 0].to_dict()
    c = pd.read_csv(f"{T}/counts_by_boundary.csv")
    cr = pd.read_csv(f"{T}/counts_by_boundary_recomputed_flux.csv")
    J["sumP"] = {s: dict(zip(c[c["sample"] == s].boundary, c[c["sample"] == s].expected_N_in_HZ.round(2)))
                 for s in ("wide", "main")}
    w, wr = c[c["sample"] == "wide"].set_index("boundary"), cr[cr["sample"] == "wide"].set_index("boundary")
    J["max_abs_change_recomputed_wide"] = round(float((w.expected_N_in_HZ - wr.expected_N_in_HZ).abs().max()), 2)
    oneD_wide = [J["sumP"]["wide"][k] for k in B.ONE_D]
    J["oneD_range_wide"] = [min(oneD_wide), max(oneD_wide)]
    J["oneD_spread_pct"] = round(100 * (max(oneD_wide) / min(oneD_wide) - 1), 1)
    oneD_main = [J["sumP"]["main"][k] for k in B.ONE_D]
    J["oneD_range_main"] = [min(oneD_main), max(oneD_main)]

    J["n_rel"] = len(rel)
    J["n_rel_main"] = int(rel.rocky_main.sum())
    J["n_M"] = int((rel.st_teff < 3900).sum())
    J["n_K"] = int(((rel.st_teff >= 3900) & (rel.st_teff < 5300)).sum())
    J["n_G"] = int((rel.st_teff >= 5300).sum())
    J["classes"] = {s: rel[f"class_{s}"].value_counts().to_dict() for s in SETS}
    J["share"] = {s: round(float(rel[f"Vmodel_{s}"].sum() / rel[f"Var_{s}"].sum()), 3) for s in SETS}
    J["n_unsettled_all"] = int((rel.class_all != "settled").sum())
    J["model_limited_all"] = sorted(rel.loc[rel.class_all == "model-limited", "pl_name"])
    J["model_limited_oneD"] = sorted(rel.loc[rel.class_oneD == "model-limited", "pl_name"])
    J["model_limited_runaway3"] = sorted(rel.loc[rel.class_runaway3 == "model-limited", "pl_name"])

    # mass sources among the relevant planets
    prov = rel.pl_bmassprov.fillna("none")
    J["mass_src"] = prov.value_counts().to_dict()
    J["mass_measured"] = int(((prov == "Mass") & ~rel.mass_upper_limit).sum())
    J["mass_upper_limit"] = int(rel.mass_upper_limit.sum())
    J["mass_min"] = int(rel.mass_is_min.sum())
    J["mass_MR"] = int((prov == "M-R relationship").sum())
    J["ecc_gt_0.1"] = int((rel.pl_orbeccen > 0.1).sum())
    J["median_sigma"] = round(float(rel.sigma_lnS.median()), 3)
    fb = rel.fallbacks.fillna("")
    J["n_rel_any_fallback"] = int((fb != "").sum())
    J["n_rel_fallback_S"] = int(fb.str.contains(r"\bS\b").sum())

    uns = rel[rel.class_oneD != "settled"]
    J["unsettled_oneD"] = len(uns)
    J["below_line"] = int((uns.sigma_lnS > uns.sigma_lnS_needed_oneD).sum())
    J["median_improve"] = round(float((uns.sigma_lnS / uns.sigma_lnS_needed_oneD).median()), 2)

    others = [f"P_{k}" for k in B.INNER if k != "3D-sync"]
    J["sync_only"] = sorted(rel.loc[(rel[others].fillna(0) < 0.05).all(axis=1), "pl_name"])
    one = rel[[f"P_{k}" for k in B.ONE_D]]
    J["outer_edge_limited"] = sorted(rel.loc[(one.max(axis=1) - one.min(axis=1) < 0.005)
                                             & rel["P_K13-RG"].between(0.05, 0.95), "pl_name"])
    named = ["LP 890-9 c", "Kepler-452 b", "TOI-700 d", "GJ 667 C c", "Kepler-283 c", "Teegarden's Star b",
             "Proxima Cen b", "Kepler-186 f", "GJ 273 b", "L 98-59 f", "TOI-700 e", "TRAPPIST-1 e", "K2-18 b"]
    named += J["model_limited_all"] + J["model_limited_oneD"] + J["model_limited_runaway3"]
    for name in dict.fromkeys(named):
        if name not in set(res.pl_name):
            continue
        r = res[res.pl_name == name].iloc[0]
        J[name] = {k: (None if not np.isfinite(r[f"P_{k}"]) else round(float(r[f"P_{k}"]), 2)) for k in B.INNER}
        J[name].update(S=round(float(r.S_med), 3), sig=round(float(r.sigma_lnS), 3), M=round(float(r.mass_med), 2),
                       Teff=round(float(r.teff_med)), fmodel_oneD=round(float(r.fmodel_oneD), 2),
                       fmodel_all=round(float(r.fmodel_all), 2), class_oneD=r.class_oneD, class_all=r.class_all)

    cw = pd.read_csv(f"{T}/contested_width_vs_teff.csv")
    keep = cw[cw.teff.isin([3000, 4000, 5000, 5800, 7200])]
    J["contested"] = keep[["teff"] + [c for c in cw.columns if c.startswith("contested_frac")]].round(3).to_dict("records")
    rng = cw[(cw.teff >= 3000) & (cw.teff <= 7200)]
    J["contested_range_3000_7200"] = {c.replace("contested_frac_", ""): [round(float(rng[c].min()), 3), round(float(rng[c].max()), 3)]
                                      for c in cw.columns if c.startswith("contested_frac")}

    # how the per-mass ExoColumn grid differs from scaling by the solar values
    sol = B.HM26_MASS_SOLAR
    J["hm26_mass_ratio"] = {f"{t}K": {"0.1": round(float(B.hm26_mass_ratio(t, 0.1)), 4),
                                      "5": round(float(B.hm26_mass_ratio(t, 5.0)), 4)}
                            for t in (2600, 3000, 4000, 5780, 7200)}
    J["hm26_solar_ratio"] = {"0.1": round(sol[0.1] / sol[1.0], 4), "5": round(sol[5.0] / sol[1.0], 4)}

    J["fallback"] = fs.round(4).to_dict("records")

    # flux routes in the main rocky sample
    J["flux_routes"] = res.flux_source.value_counts().to_dict()
    J["flux_routes_rel"] = rel.flux_source.value_counts().to_dict()
    # catalogs, outer edge, weights, non-rocky
    J["crosscheck"] = pd.read_csv(f"{T}/catalog_crosscheck.csv").round(4).to_dict("records")
    J["outer_edge"] = pd.read_csv(f"{T}/outer_edge_sensitivity.csv").round(4).to_dict("records")
    co = pd.read_csv(f"{T}/counts_by_boundary_outerHM26.csv")
    J["sumP_outerHM26_wide"] = dict(zip(co[co["sample"] == "wide"].boundary, co[co["sample"] == "wide"].expected_N_in_HZ.round(2)))
    ro = pd.read_csv(f"{T}/planet_probabilities_outerHM26.csv").set_index("pl_name")
    J["outer_edge_planets"] = {n: {"K14": {k: round(float(res.set_index("pl_name").loc[n, f"P_{k}"]), 2) for k in ("K13-RG", "HM26-RG")},
                                   "HM26": {k: round(float(ro.loc[n, f"P_{k}"]), 2) for k in ("K13-RG", "HM26-RG")}}
                               for n in J["outer_edge_limited"]}
    J["weights"] = pd.read_csv(f"{T}/weights_sensitivity.csv").round(4).to_dict("records")
    J["nonrocky"] = pd.read_csv(f"{T}/counts_nonrocky.csv").round(2).to_dict("records")
    J["baseline"] = pd.read_csv(f"{T}/baseline_recount_earlier_manuscript.csv").to_dict("records")

    # physical size of each factor, at representative stellar temperatures
    pf = pd.read_csv(f"{T}/physical_factors_vs_teff.csv")
    keep = pf[pf.teff.isin([2600, 3000, 3500, 4000, 5000, 5800, 7200])].copy()
    J["physical_factors"] = keep.round(4).to_dict("records")
    num = pf.drop(columns=["teff", "S_ref"]).abs()
    J["physical_factor_range_3000_7200"] = {c: [round(float(num.loc[(pf.teff >= 3000) & (pf.teff <= 7200), c].min()), 4),
                                                round(float(num.loc[(pf.teff >= 3000) & (pf.teff <= 7200), c].max()), 4)]
                                            for c in num.columns}
    J["teq_per_lnS_K"] = round(float((1361.0 / (4 * 5.670374419e-8)) ** 0.25 / 4), 2)
    mp = pd.read_csv(f"{T}/measurement_precision_by_host.csv")
    J["measurement_by_host"] = mp.round(4).to_dict("records")
    gr = pd.read_csv(f"{T}/gravity_response.csv")
    J["gravity"] = gr.round(4).to_dict("records")
    # per-planet physical margins for the planets named in the text
    J["oneD_edge_spread_rel_median"] = round(float(rel.oneD_edge_spread_lnS.median()), 4)
    J["n_rel_spread_lt_sigma"] = int((rel.oneD_edge_spread_lnS < 2 * rel.sigma_lnS).sum())
    for name in J["model_limited_all"] + J["model_limited_oneD"]:
        r = res[res.pl_name == name].iloc[0]
        J.setdefault("margins", {})[name] = {"sigma_lnS": round(float(r.sigma_lnS), 4),
                                             "oneD_edge_spread_lnS": round(float(r.oneD_edge_spread_lnS), 4)}
    revision_numbers(J, res, rel)
    return J


def revision_numbers(J, res, rel):
    """Numbers for the sections added in the revision."""
    g = pd.read_csv(f"{T}/gaia_cmd_screen.csv")
    J["gaia"] = g.round(4).to_dict("records")
    # rotation-aware 3-D edge
    J["share"]["all_rot"] = round(float(rel["Vmodel_all_rot"].sum() / rel["Var_all_rot"].sum()), 3)
    J["classes"]["all_rot"] = rel["class_all_rot"].value_counts().to_dict()
    J["model_limited_all_rot"] = sorted(rel.loc[rel.class_all_rot == "model-limited", "pl_name"])
    J["sumP_3D_rot_wide"] = round(float(res["P_3D-rot"].sum(skipna=True)), 2)
    J["n_3D_rot_defined_wide"] = int(res["P_3D-rot"].notna().sum())
    m = rel.teff_med < 4500
    J["rot_locked_lt4500"] = {"n": int(m.sum()), "n_locked_gt_0.95": int((rel.loc[m, "P_locked"] > 0.95).sum()),
                              "partly_locked": {n: round(float(v), 2) for n, v in
                                                rel.loc[m & (rel.P_locked <= 0.95), ["pl_name", "P_locked"]].to_numpy()}}
    J["rot_locked_ge4500"] = {n: round(float(v), 2) for n, v in rel.loc[~m, ["pl_name", "P_locked"]].to_numpy()}
    # atmosphere term
    a = pd.read_csv(f"{T}/atmosphere_budget.csv")
    J["atmosphere_budget"] = a.round(4).to_dict("records")
    g2 = pd.read_csv(os.path.join(HERE, "data", "exocolumn_grid", "atmosphere_grid_limits.csv"))
    J["atm_grid_n_cases"] = int(g2[["n2_bar", "co2_vmr", "rh"]].drop_duplicates().shape[0])
    J["atm_grid_edge_hits"] = g2.loc[g2.ts_runaway >= 440.0, ["n2_bar", "co2_vmr", "rh", "teff"]].to_numpy().tolist()
    fac = pd.read_csv(f"{T}/atmosphere_factors.csv")
    tcols = [c for c in fac.columns if c.endswith("K")]
    def fr(n2, co2, rh, lim):
        r = fac[np.isclose(fac.n2_bar, n2) & np.isclose(fac.co2_vmr, co2, rtol=1e-6) & np.isclose(fac.rh, rh) & (fac.limit == lim)]
        return np.array(r[tcols].iloc[0], float)
    J["atm_factor_pct"] = {}
    for lab, st in [("n2_0.5", (0.5, 3.3e-4, 1.0)), ("n2_2", (2.0, 3.3e-4, 1.0)), ("n2_5", (5.0, 3.3e-4, 1.0)),
                    ("co2_1e-3", (1.0, 1e-3, 1.0)), ("co2_1e-2", (1.0, 1e-2, 1.0)), ("co2_5e-2", (1.0, 5e-2, 1.0)),
                    ("rh_0.75", (1.0, 3.3e-4, 0.75)), ("rh_0.5", (1.0, 3.3e-4, 0.5))]:
        for lim in ("runaway", "moist"):
            v = 100 * (np.exp(fr(*st, lim)) - 1)
            J["atm_factor_pct"][f"{lab}_{lim}"] = [round(float(v.min()), 1), round(float(v.max()), 1)]
    # shifts of the runaway limit as a share of the HZ width (outer edge K14), as in Figure 3
    g3, key3, base3 = atm_grid()
    tt = np.array(sorted(base3.index), float)
    width = np.log(base3.loc[tt, "seff_runaway"].to_numpy()) - np.log(B.k14_max_greenhouse(tt))
    def wpct(states):
        v = []
        for st in states:
            s_ = g3[key3(*st)].set_index("teff").loc[tt, "seff_runaway"].to_numpy()
            v += list(100 * np.abs(np.log(s_ / base3.loc[tt, "seff_runaway"].to_numpy())) / width)
        return [round(float(min(v)), 1), round(float(max(v)), 1)]
    J["atm_width_pct"] = {"n2": wpct([(0.5, 3.3e-4, 1.0), (2.0, 3.3e-4, 1.0), (5.0, 3.3e-4, 1.0)]),
                          "co2_1e-2": wpct([(1.0, 1e-2, 1.0)]), "co2_5e-2": wpct([(1.0, 5e-2, 1.0)]),
                          "rh_0.75": wpct([(1.0, 3.3e-4, 0.75)]), "rh_0.5": wpct([(1.0, 3.3e-4, 0.5)])}
    lnout = np.log(B.k14_max_greenhouse(tt))
    e3 = np.log(np.vstack([B.k13_runaway(tt), B.k14_runaway(tt), B.hm26_runaway(tt)]))
    em = np.log(np.vstack([B.k13_runaway(tt), B.k13_moist(tt), B.hm26_moist(tt), B.k14_runaway(tt, 0.1), B.k14_runaway(tt, 5.0),
                           B.hm26_runaway(tt, 0.1), B.hm26_runaway(tt, 5.0)]))
    f3 = 100 * (e3.max(0) - e3.min(0)) / (e3.max(0) - lnout)
    fm = 100 * (em.max(0) - em.min(0)) / (em.max(0) - lnout)
    J["atm_compare_width_pct"] = {"family": [round(float(f3.min()), 1), round(float(f3.max()), 1)],
                                  "mass": [round(float(fm.min()), 1), round(float(fm.max()), 1)]}
    # relative humidity at which ExoColumn's runaway limit rises by as much as the L13 3-D fast-rotator
    # edge lies above the 1-D runaway limit of its own family (K13): 375/341 / S_K13,sun = +5.9%
    teffs = np.array([float(c[:-1]) for c in tcols])
    need = B.l13_3d_fast(teffs) / B.k13_runaway(teffs)
    J["l13_over_k13_pct"] = round(float(100 * (need[0] - 1)), 1)
    rh_nodes = np.array([0.5, 0.75, 1.0])
    fr_rh = np.vstack([np.exp(fr(1.0, 3.3e-4, rh, "runaway")) for rh in rh_nodes])
    rh_match = [float(np.interp(need[j], fr_rh[::-1, j], rh_nodes[::-1])) for j in range(teffs.size)]
    J["rh_matching_L13"] = {f"{int(t)}K": round(r_, 3) for t, r_ in zip(teffs, rh_match)}
    J["rh_matching_L13_range"] = [round(min(rh_match), 2), round(max(rh_match), 2)]
    # HWO
    J["hwo"] = pd.read_csv(f"{T}/hwo_summary.csv").round(4).to_dict("records")
    J["hwo_detectability"] = pd.read_csv(f"{T}/hwo_detectability.csv").round(4).to_dict("records")
    J["atmosphere_transfer"] = pd.read_csv(f"{T}/atmosphere_transfer_test.csv").round(4).to_dict("records")
    J["budget_robustness"] = pd.read_csv(f"{T}/budget_robustness.csv").round(4).to_dict("records")
    pf = pd.read_csv(f"{T}/precision_forecast.csv")
    J["precision_forecast"] = pf.round(4).to_dict("records")
    num = pf[pd.to_numeric(pf.scale, errors="coerce").notna()].copy()
    num["scale"] = num.scale.astype(float)
    num = num.sort_values("median_sigma_lnS", ascending=False)

    def crossing(col, level=0.5):
        """median sigma_lnS at which the model share passes `level`, interpolated in ln sigma"""
        x, y = np.log(num.median_sigma_lnS.to_numpy()), num[col].to_numpy()
        k = int(np.argmax(y > level))
        return float(np.exp(x[k - 1] + (level - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1])))
    J["forecast_crossing_sigma"] = {n: round(crossing(f"share_model_{n}"), 4) for n in ("oneD", "all", "all_rot")}
    ch = pf.set_index("scale")
    J["forecast_channels_removed_oneD"] = {k: round(float(ch.loc["1.0", "total_var_oneD"] - ch.loc[k, "total_var_oneD"]), 4)
                                           for k in ("0.5", "Teff_half", "S_half", "M_half")}
    J["budget_definitions"] = pd.read_csv(f"{T}/budget_definitions.csv").round(4).to_dict("records")
    J["edge_sensitivity"] = pd.read_csv(f"{T}/edge_sensitivity.csv").round(5).to_dict("records")
    pp = pd.read_csv(f"{T}/precision_forecast_planets.csv")
    J["priority"] = {"top10": pp.pl_name.head(10).tolist(),
                     "top10_share": round(float(pp.gain_oneD.head(10).sum() / pp.gain_oneD.sum()), 4),
                     "settled_by_halving_top10": pp.head(10).query("class_oneD_half == 'settled' and class_all_half == 'settled'").pl_name.tolist(),
                     "n_settled_by_halving_oneD": int(((pp.class_oneD != "settled") & (pp.class_oneD_half == "settled")).sum()),
                     "floor_model_limited_oneD": pp.loc[pp.class_oneD_floor == "model-limited", "pl_name"].tolist(),
                     "floor_model_limited_all": pp.loc[pp.class_all_floor == "model-limited", "pl_name"].tolist()}
    # pre-main sequence
    pm = pd.read_csv(f"{T}/pms_runaway_time.csv")
    ins = pm[pm.inside_all_oneD_now]
    J["pms"] = {"n_M_with_mass": len(pm), "n_inside_now": len(ins),
                "tau_ref_range_Myr": [round(float(ins.tau_ref_Myr.min())), round(float(ins.tau_ref_Myr.max()))],
                "tau_ref_median_Myr": round(float(ins.tau_ref_Myr.median())),
                "oneD_rel_spread_median": round(float(((ins.tau_oneD_max_Myr - ins.tau_oneD_min_Myr) / ins.tau_ref_Myr).median()), 3),
                "meas_rel_spread_median": round(float(((ins.tau_ref_meas_hi_Myr - ins.tau_ref_meas_lo_Myr) / ins.tau_ref_Myr).median()), 3),
                "n_meas_gt_oneD": int(((ins.tau_ref_meas_hi_Myr - ins.tau_ref_meas_lo_Myr) > (ins.tau_oneD_max_Myr - ins.tau_oneD_min_Myr)).sum()),
                "rows": ins.round(1).to_dict("records")}
    # eccentric planets
    J["eccentric"] = pd.read_csv(f"{T}/eccentric_time_in_hz.csv").round(3).to_dict("records")
    # radius-inflation test
    J["radius_test"] = pd.read_csv(f"{T}/radius_inflation_summary.csv").round(4).to_dict("records")


def main():
    res = pd.read_csv(f"{T}/planet_probabilities.csv")
    rel = relevant(res)
    fs = pd.read_csv(f"{T}/fallback_sensitivity.csv")
    tab_boundaries(); tab_selection(); tab_counts(); tab_planets(rel)
    tab_coefficients(); tab_fallback(fs); tab_crosscheck(); tab_weights(); tab_nonrocky(); tab_physical()
    tab_atmosphere(); tab_atmbudget(); tab_hwo(); tab_hwo_tss(); tab_robustness(); tab_priority(); tab_eccentric(); tab_pms()
    J = numbers(res, rel, fs)
    with open(f"{T}/numbers_for_text.json", "w") as f:
        json.dump(J, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return J


if __name__ == "__main__":
    main()
