"""Draw the seven paper figures from the tables written by run_analysis.py.

    python v2/make_figures.py [CATALOG.csv]

Reads v2/tables/*.csv (next to this file) and writes v2/paper/figures/*.png.
The catalog (default: the main PS default-set snapshot) is needed only for the
Teff error bars in Figure 1.
"""
import os
import sys
from pathlib import Path

import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hzbudget import boundaries as B  # noqa: E402

TAB, FIG = HERE / "tables", HERE / "paper" / "figures"
STYLE = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
         "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out",
         "axes.titlelocation": "left", "pdf.fonttype": 42}
CLS = {"settled": ("#9a9a9a", "o", "Settled under all boundaries"),
       "measurement-limited": ("#0072b2", "s", "Measurement-limited"),
       "model-limited": ("#d55e00", "D", "Model-limited")}
TEQ_PER_LNS = (1361.0 / (4 * 5.670374419e-8)) ** 0.25 / 4   # K per unit ln S, zero albedo, S near 1


def load(catalog=None):
    plt.rcParams.update(STYLE)
    res = pd.read_csv(TAB / "planet_probabilities.csv")
    cols = [f"P_{k}" for k in B.INNER]
    rel = res[res[cols].max(axis=1) > 0.05].copy()
    if catalog is None:
        catalog = HERE / "data" / "archive" / "PS_default_2026.12.12.csv"
        if Path(str(catalog) + ".gz").exists():          # the public repository keeps the tables gzipped
            catalog = Path(str(catalog) + ".gz")
    cat = pd.read_csv(catalog, comment="#", low_memory=False).drop_duplicates("pl_name").set_index("pl_name")
    rel["teff_lo"] = cat.loc[rel.pl_name, "st_tefferr2"].abs().fillna(100).values
    rel["teff_hi"] = cat.loc[rel.pl_name, "st_tefferr1"].fillna(100).values
    return res, rel


# ---------------------------------------------------------------- Figure 1
def fig1(rel):
    T = np.linspace(2600, 7200, 300)
    lines = [("K13 runaway", B.k13_runaway(T), "#1d3557", "-", 1.4),
             ("K13 moist", B.k13_moist(T), "#1d3557", (0, (4, 2)), 1.2),
             ("K14 runaway, 1 M$_\\oplus$", B.k14_runaway(T, 1.0), "#2a9d8f", "-", 1.4),
             ("HM26 runaway, 1 M$_\\oplus$", B.hm26_runaway(T, 1.0), "#7b2cbf", "-", 1.4),
             ("HM26 moist", B.hm26_moist(T), "#7b2cbf", (0, (4, 2)), 1.2),
             ("3-D, fast rotator", B.l13_3d_fast(T), "#6b6b6b", (0, (6, 2, 1, 2)), 1.2),
             ("3-D, synchronous", B.k17_3d_sync(T), "#000000", (0, (1, 1.5)), 1.6),
             ("Condensation limit, 4.5 Gyr", B.wcl_inner(T, 4.5), "#b5651d", (0, (8, 3)), 1.3)]
    fig, ax = plt.subplots(figsize=(7.1, 5.0))
    fig.subplots_adjust(bottom=0.27)
    ax.fill_betweenx(T, B.k14_runaway(T, 0.1), B.k14_runaway(T, 5.0), color="#2a9d8f", alpha=0.15, lw=0, zorder=1)
    ax.fill_betweenx(T, 0.05, B.k14_max_greenhouse(T), color="#d9d9d9", alpha=0.5, lw=0, zorder=0)
    for lab, x, c, ls, lw in lines:
        ax.plot(x, T, color=c, ls=ls, lw=lw, zorder=3)
    for c, (col, mk, lab) in CLS.items():
        s = rel[rel.class_all == c]
        lo, hi = s.S_med * (1 - np.exp(-s.sigma_lnS)), s.S_med * (np.exp(s.sigma_lnS) - 1)
        ax.errorbar(s.S_med, s.teff_med, xerr=[lo, hi], yerr=[s.teff_lo, s.teff_hi], fmt=mk, ms=4.2, color=col,
                    mec="white", mew=0.5, ecolor=col, elinewidth=0.6, capsize=0, zorder=5)
    # name the planets that are model-limited under the 1-D edges
    ml = rel[rel.class_oneD == "model-limited"].sort_values("teff_med")
    for j, (_, r) in enumerate(ml.iterrows()):
        ax.annotate(r.pl_name, (r.S_med, r.teff_med), xytext=(1.9, 2750 + 420 * j), fontsize=8, ha="center",
                    color="#333333", arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555", shrinkA=1, shrinkB=3))
    ax.set_xscale("log"); ax.set_xlim(3.6, 0.105); ax.set_ylim(2550, 7250)
    ax.xaxis.set_major_locator(FixedLocator([3, 2, 1.5, 1, 0.7, 0.5, 0.3, 0.2])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax.set_xlabel("Orbit-averaged insolation, S (Earth = 1)"); ax.set_ylabel("Host effective temperature (K)")
    ax.set_title("Inner-edge choices spread most around M dwarfs, where most known rocky HZ planets sit")
    h1 = [Line2D([], [], color=c, ls=ls, lw=lw, label=lab) for lab, x, c, ls, lw in lines]
    h1 += [plt.Rectangle((0, 0), 1, 1, color="#2a9d8f", alpha=0.25, lw=0, label="K14 runaway, 0.1\u20135 M$_\\oplus$"),
           plt.Rectangle((0, 0), 1, 1, color="#d9d9d9", alpha=0.8, lw=0, label="Beyond K14 maximum greenhouse")]
    h2 = [Line2D([], [], color=c, marker=m, ls="", ms=4.5, mec="white", mew=0.5, label=l) for c, m, l in CLS.values()]
    ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.40, 0.995), title="Rocky planets with P(HZ) > 0.05",
              title_fontsize=8)
    fig.legend(handles=h1, loc="lower center", ncol=3, handlelength=3.0, columnspacing=1.2, bbox_to_anchor=(0.53, 0.0))
    return fig


# ---------------------------------------------------------------- Figure 2
def fig2(rel):
    keys = list(B.INNER)
    lab = {"K13-RG": "K13 runaway", "K13-MG": "K13 moist", "K14-RG": "K14 runaway", "HM26-RG": "HM26 runaway",
           "HM26-MG": "HM26 moist", "3D-fast": "3-D fast", "3D-sync": "3-D sync.", "WCL": "Condensation"}
    u = rel[rel.class_all != "settled"].sort_values("teff_med", ascending=False).reset_index(drop=True)
    M = u[[f"P_{k}" for k in keys]].to_numpy(float)
    H = 0.165 * len(u) + 2.1                        # inches: rows, plus room for labels, legend and colour bar
    fig = plt.figure(figsize=(7.1, H))
    bot, top = 1.2 / H, 1 - 0.62 / H
    gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 1.25], wspace=0.06, left=0.25, right=0.98, bottom=bot, top=top)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    pos = a1.get_position()
    ac = fig.add_axes([pos.x0, 0.24 / H, pos.width, 0.09 / H])
    im = a1.imshow(np.ma.masked_invalid(M), aspect="auto", cmap="cividis", vmin=0, vmax=1, interpolation="nearest")
    a1.set_xticks(range(len(keys))); a1.set_xticklabels([lab[k] for k in keys], rotation=40, ha="right")
    a1.set_yticks(range(len(u))); a1.set_yticklabels([f"{n}  ({t:.0f} K)" for n, t in zip(u.pl_name, u.teff_med)])
    a1.axvline(4.5, color="white", lw=2.5)
    a1.text(2.0, -0.9, "1-D models", ha="center", va="bottom", fontsize=8)
    a1.text(6.0, -0.9, "Beyond 1-D", ha="center", va="bottom", fontsize=8)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.tick_params(length=0)
    cb = fig.colorbar(im, cax=ac, orientation="horizontal"); cb.set_label("P(planet inside the HZ)")
    y = np.arange(len(u))
    a2.barh(y, u.fmodel_all.fillna(0), height=0.62, color="#d55e00", label="All 8 boundaries")
    a2.barh(y, u.fmodel_oneD.fillna(0), height=0.62, facecolor="none", edgecolor="#1d3557", lw=0.9,
            label="1-D boundaries only")
    a2.axvline(0.5, color="#6b6b6b", lw=0.8, ls=(0, (3, 2)))
    a2.set_ylim(a1.get_ylim()); a2.set_yticks(y); a2.tick_params(axis="y", labelleft=False, length=0)
    a2.set_xlim(0, 1); a2.set_xticks([0, 0.5, 1]); a2.set_xticklabels(["0", "0.5", "1"])
    a2.set_xlabel("Model share of variance")
    a2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
    fig.suptitle("Most unsettled planets are limited by measurement; model choice dominates for a few",
                 x=0.02, ha="left", y=1 - 0.08 / H, fontsize=9)
    return fig


# ---------------------------------------------------------------- Figure 3
def fig3():
    cw = pd.read_csv(TAB / "contested_width_vs_teff.csv")
    sets = [("runaway3", "1-D runaway fits", "#2a9d8f", (0, (6, 1.5, 1.5, 1.5))), ("oneD", "All 1-D fits", "#1d3557", "-"),
            ("oneD_mass", "1-D, 0.1\u20135 M$_\\oplus$", "#7b2cbf", (0, (4, 2))),
            ("all_fast", "+ 3-D fast, condensation", "#b5651d", (0, (8, 3)))]
    fig, ax = plt.subplots(figsize=(3.5, 2.75))
    for k, l, c, ls in sets:
        ax.plot(cw.teff, 100 * cw[f"contested_frac_{k}"], color=c, ls=ls, lw=1.4)
    ax.set_xlim(2600, 7200); ax.set_ylim(0, 29)
    ax.set_xlabel("Host effective temperature (K)"); ax.set_ylabel("Share of HZ width (%)")
    ax.set_title("Planet mass moves the inner edge more than\nthe choice of 1-D model")
    ax.legend([Line2D([], [], color=c, ls=ls, lw=1.4) for k, l, c, ls in sets], [l for k, l, c, ls in sets],
              loc="upper left", ncol=2, handlelength=2.2, columnspacing=0.8, fontsize=7)
    return fig


# ---------------------------------------------------------------- Figure 4
def fig4(rel):
    v = rel[rel.class_oneD != "settled"].copy()
    floor = 0.003
    yy = v.sigma_lnS_needed_oneD.clip(lower=floor)
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    for c in ["measurement-limited", "model-limited"]:
        col, mk, labc = CLS[c]
        s = v[v.class_oneD == c]; ys = yy[v.class_oneD == c]
        flo = s.sigma_lnS_needed_oneD < floor
        ax.scatter(s.sigma_lnS[~flo], ys[~flo], marker=mk, s=18, color=col, edgecolor="white", lw=0.4,
                   label=f"{labc} (1-D)", zorder=3)
        ax.scatter(s.sigma_lnS[flo], ys[flo], marker=mk, s=18, facecolor="none", edgecolor=col, lw=0.9, zorder=3)
    g = np.array([0.002, 2.0]); ax.plot(g, g, color="#6b6b6b", ls=(0, (3, 2)), lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(min(0.015, 0.8 * v.sigma_lnS.min()), max(0.8, 1.25 * v.sigma_lnS.max())); ax.set_ylim(0.0022, 0.6)
    ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1]))
    ax.yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3]))
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_formatter(FuncFormatter(lambda v_, p: f"{v_:g}")); a_.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Current uncertainty in ln S"); ax.set_ylabel("Needed uncertainty in ln S")
    for _, r in v[v.class_oneD == "model-limited"].iterrows():
        ax.annotate(r.pl_name, (r.sigma_lnS, max(r.sigma_lnS_needed_oneD, floor)), xytext=(8, 2), textcoords="offset points",
                    fontsize=7, color="#333333", va="center")
    below = int((v.sigma_lnS > v.sigma_lnS_needed_oneD).sum())
    ax.set_title(f"{below} of {len(v)} need better insolation")
    ax.text(0.97, 0.03, "below line: needs better data", fontsize=7, ha="right", color="#6b6b6b",
            transform=ax.transAxes)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7, columnspacing=1.0, handletextpad=0.3)
    return fig


# ---------------------------------------------------------------- Figure 5
def fig5():
    pf = pd.read_csv(TAB / "physical_factors_vs_teff.csv")
    mp = pd.read_csv(TAB / "measurement_precision_by_host.csv")
    series = [  # label, column(s), colour, dash
        ("Planet mass 0.1\u20135 M$_\\oplus$ (HM26)", ["mass_HM26"], "#7b2cbf", "-"),
        ("Planet mass 0.1\u20135 M$_\\oplus$ (K14)", ["mass_K14"], "#7b2cbf", (0, (4, 2))),
        ("3-D synchronous rotation", ["clouds_3D_sync"], "#000000", (0, (1, 1.5))),
        ("Steam-atmosphere start", ["steam_start_WCL"], "#b5651d", (0, (8, 3))),
        ("3-D fast rotation", ["clouds_3D_fast"], "#6b6b6b", (0, (6, 2, 1, 2))),
        ("1-D radiative transfer\n(K13, K14, HM26 runaway)", ["rt_runaway_family_span"], "#2a9d8f", (0, (2.5, 1))),
        ("Moist vs runaway criterion", ["definition_K13", "definition_HM26"], "#1d3557", (0, (5, 1.5, 1, 1.5, 1, 1.5))),
    ]
    fig, ax = plt.subplots(figsize=(7.1, 5.4))
    fig.subplots_adjust(bottom=0.335, right=0.9)
    floor = 0.002
    ends = []
    for lab, cols, c, ls in series:
        y = pf[cols].abs().max(axis=1).clip(lower=floor)
        ok = np.isfinite(y)
        ax.plot(pf.teff[ok], y[ok], color=c, ls=ls, lw=1.5, zorder=3)
        ends.append((pf.teff[ok].iloc[-1], y[ok].iloc[-1], lab, c))
    # background atmosphere: our ExoColumn runaway limits at the seven stars run (markers)
    atm = []
    fpath = TAB / "atmosphere_factors.csv"
    if fpath.exists():
        fac = pd.read_csv(fpath)
        tc = [c for c in fac.columns if c.endswith("K")]
        tt = np.array([float(c[:-1]) for c in tc])
        def fr(n2, co2, rh):
            r = fac[np.isclose(fac.n2_bar, n2) & np.isclose(fac.co2_vmr, co2, rtol=1e-6) & np.isclose(fac.rh, rh)
                    & (fac.limit == "runaway")]
            return np.array(r[tc].iloc[0], float)
        n2 = np.vstack([fr(x, 3.3e-4, 1.0) for x in (0.5, 1.0, 2.0, 5.0)])
        atm = [("Background N$_2$ 0.5\u20135 bar (ExoColumn)", n2.max(0) - n2.min(0), "#009e73", "^"),
               ("CO$_2$ up to 5% (ExoColumn)", np.abs(fr(1.0, 5e-2, 1.0)), "#cc79a7", "v"),
               ("Relative humidity 1 to 0.5 (ExoColumn)", np.abs(fr(1.0, 3.3e-4, 0.5)), "#56b4e9", "s")]
        for lab, y, c, mk in atm:
            ax.plot(tt, np.clip(y, floor, None), color=c, lw=1.0, marker=mk, ms=4, zorder=4)
    # measurement: full 68% width of ln S (2 sigma), median and quartiles over the planets in each host bin
    xm = 0.5 * (mp.teff_lo + mp.teff_hi)
    ax.errorbar(xm, 2 * mp.sigma_lnS_median, yerr=[2 * (mp.sigma_lnS_median - mp.sigma_lnS_q25),
                                                     2 * (mp.sigma_lnS_q75 - mp.sigma_lnS_median)],
                xerr=[xm - mp.teff_lo, mp.teff_hi - xm], fmt="o", ms=6, color="#d55e00", mec="white", mew=0.6,
                elinewidth=1.0, capsize=0, zorder=5, label="Measurement: 68% width of ln S\n(median and quartiles of planets)")
    ax.set_yscale("log"); ax.set_ylim(floor * 0.9, 1.6); ax.set_xlim(2600, 7200)
    ax.yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3, 1]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v_, p: f"{v_:g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Host effective temperature (K)")
    ax.set_ylabel("Shift of the inner edge, |$\\Delta$ ln S|")
    sec = ax.secondary_yaxis("right", functions=(lambda v_: v_ * TEQ_PER_LNS, lambda v_: v_ / TEQ_PER_LNS))
    sec.set_ylabel("Equivalent change in T$_{\\rm eq}$ (K)")
    sec.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    sec.yaxis.set_major_formatter(FuncFormatter(lambda v_, p: f"{v_:g}")); sec.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(FIG5_TITLE)
    handles = [Line2D([], [], color=c, ls=ls, lw=1.5) for lab, cols, c, ls in series]
    handles += [Line2D([], [], color=c, lw=1.0, marker=mk, ms=4) for lab, y, c, mk in atm]
    handles.append(Line2D([], [], color="#d55e00", marker="o", ls="", ms=6, mec="white"))
    nlab = ", ".join(f"{n_} {b_}" for n_, b_ in zip(mp.n, mp["bin"]))
    fig.legend(handles, [s[0].replace("\n", " ") for s in series] + [a[0] for a in atm] +
               [f"Measurement: 68% width of ln S ({nlab} planets)"],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=8, handlelength=2.6, columnspacing=1.5)
    return fig


FIG5_TITLE = "Measurement error exceeds every 1-D model difference; only 3-D synchronous rotation is larger"


# ---------------------------------------------------------------- Figure 6
def fig6():
    """HWO stars: how much of the HZ width depends on the inner edge, and how much
    of the exoEarth-candidate zone lies past every 1-D edge, for all HPIC dwarfs
    and, weighted by detectability, for the HWO target list."""
    hs = pd.read_csv(TAB / "hwo_hpic_stars.csv")
    ts = pd.read_csv(TAB / "hwo_detectability_stars.csv")
    td = pd.read_csv(TAB / "hwo_detectability.csv")
    T = np.linspace(2600, 7200, 400)
    ln1 = np.log(np.vstack([B.inner_edge(k, T, 1.0, 4.5) for k in B.ONE_D]))
    lnout = np.log(B.k14_max_greenhouse(T))
    ref = np.log(np.vstack([B.k13_runaway(T), B.k14_runaway(T, 1.0), B.hm26_runaway(T, 1.0)])).mean(0)
    e_in, e_out = np.log(1 / 0.95 ** 2), np.log(1 / 1.67 ** 2)
    spread = (ln1.max(0) - ln1.min(0)) / (ref - lnout)
    past = np.clip(e_in - ln1.max(0), 0, None) / (e_in - e_out)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08})
    ax.plot(T, 100 * spread, color="#0072b2", lw=1.6)
    ax.plot(T, 100 * past, color="#d55e00", lw=1.6, ls=(0, (5, 2)))
    ax.text(7150, 8.3, "1-D spread of\nHZ width", color="#0072b2", fontsize=7, ha="right", va="top")
    ax.text(2700, 100 * past[0] + 1.0, "EEC zone past every\n1-D inner edge", color="#a0430a", fontsize=7, ha="left", va="bottom")
    # HWO target list (Tiers 1-2), weighted by detectability: point at the baseline telescope,
    # bar over the three telescope settings, at each class's median Teff
    t12 = td[td.stars == "Tiers 1-2"]
    tsel = ts[ts.TSS_tier <= 2]
    sets = ["optimistic", "baseline", "pessimistic"]
    for col, color, dx, sps in [("oneD_spread_over_ref", "#0072b2", -45, ("F", "G", "K", "M")),
                                ("frac_EEC_past_all_oneD", "#d55e00", 45, ("G", "K", "M"))]:
        xs, ys, lo, hi = [], [], [], []
        for sp in sps:
            g = t12[t12.sptype == sp].set_index("weighting")[col]
            xs.append(float(tsel.loc[tsel.sptype == sp, "st_teff"].median()) + dx)
            ys.append(100 * g["baseline"]); lo.append(100 * g[sets].min()); hi.append(100 * g[sets].max())
        ys, lo, hi = np.array(ys), np.array(lo), np.array(hi)
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", ms=4.5, color=color, mec="white", mew=0.6,
                    elinewidth=1.0, capsize=0, zorder=4)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color="#0072b2", mec="white", ms=4.5,
                              label="Spread of HZ width"),
                       Line2D([], [], marker="o", ls="none", color="#d55e00", mec="white", ms=4.5,
                              label="EEC zone past every 1-D edge")],
              title="HWO target list, weighted by detectability", title_fontsize=7, fontsize=7,
              loc="upper left", alignment="left", handletextpad=0.3)
    ax.set_ylabel("Share of HZ width (%)")
    ax.set_ylim(0, 34); ax.set_xlim(2600, 7200)
    ax.yaxis.set_major_locator(FixedLocator([0, 10, 20, 30]))
    cross = T[np.argmax(past < spread)]
    ax.set_title(f"Below ~{100 * round(cross / 100):.0f} K the Sun-scaled EEC zone matters\nmore than the spread of 1-D models")
    bins = np.arange(2600, 7201, 200)
    axh.hist(hs.st_teff, bins=bins, color="#bdbdbd", label="all HPIC dwarfs")
    axh.hist(tsel.st_teff, bins=bins, color="#525252", label="HWO target list, Tiers 1\u20132")
    axh.set_ylabel("Stars")
    axh.set_yscale("log")
    axh.set_ylim(0.8, 4e4)
    axh.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    axh.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axh.yaxis.set_minor_formatter(NullFormatter())
    axh.set_xlabel("Host effective temperature (K)")
    axh.legend(loc="upper left", fontsize=7, ncol=2, columnspacing=1.0, handlelength=1.2, borderaxespad=0.1)
    return fig


def fig7():
    """How the model share of the HZ-membership variance grows as the insolation
    uncertainty of the relevant planets shrinks (tables/precision_forecast.csv)."""
    pf = pd.read_csv(TAB / "precision_forecast.csv")
    sc = pf[pd.to_numeric(pf.scale, errors="coerce").notna()].copy()   # uniform scalings only
    sc["scale"] = sc.scale.astype(float)
    fl = pf[pf.scale.astype(str) == "floor"].iloc[0]
    x = 100 * sc.median_sigma_lnS
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    sets = [("all", "All eight edges", "#d55e00", "-", "o"),
            ("oneD", "Five 1-D edges", "#0072b2", (0, (5, 2)), "s")]
    for k, lab, c, ls, mk in sets:
        ax.plot(x, 100 * sc[f"share_model_{k}"], color=c, ls=ls, marker=mk, ms=3.5, lw=1.4, label=lab)
        ax.plot(100 * fl.median_sigma_lnS, 100 * fl[f"share_model_{k}"], marker="*", ms=9, color=c, mec="white", mew=0.5,
                ls="none", zorder=5)
    ax.axhline(50, color="#6b6b6b", lw=0.8, ls=(0, (3, 2)))
    ax.axvline(4.0, color="#9a9a9a", lw=0.8)
    ax.text(4.25, 93, "systematic\nfloor", fontsize=7, color="#555555", ha="left", va="top")
    now = sc[sc.scale == 1.0].iloc[0]
    ax.annotate("archive\ntoday", (100 * now.median_sigma_lnS, 100 * now.share_model_oneD), xytext=(15.5, 30),
                fontsize=7, color="#333333", ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555", shrinkA=1, shrinkB=3))
    ax.set_xscale("log")
    ax.set_xlim(19, 1.3)
    ax.xaxis.set_major_locator(FixedLocator([16, 8, 4, 2]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Median insolation uncertainty (%)")
    ax.set_ylabel("Model share of the variance (%)")
    ax.set_title("Better insolations hand the verdict\nto the choice of inner edge")
    ax.legend(loc="upper left", fontsize=7, handlelength=2.4)
    return fig


def main(catalog=None):
    FIG.mkdir(parents=True, exist_ok=True)
    res, rel = load(catalog)
    figs = {"fig1_boundaries": fig1(rel), "fig2_probabilities": fig2(rel), "fig3_contested_width": fig3(),
            "fig4_precision": fig4(rel), "fig5_physical_factors": fig5(), "fig6_hwo": fig6(),
            "fig7_forecast": fig7()}
    for name, f in figs.items():
        f.savefig(FIG / f"{name}.png")
        f.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})   # vector copy for the journal; no date, so reruns are byte-identical
        plt.close(f)
    print("figures written to", FIG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
