"""Catalog loading and sample cuts for the rocky-planet HZ analysis.

Input: a NASA Exoplanet Archive table saved as CSV: the Planetary Systems
table restricted to each planet's default parameter set (the main sample),
or the Planetary Systems Composite Parameters table (cross-checks). Lines
starting with '#' are skipped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TEFF_SUN_IAU = 5772.0
TEFF_RANGE = (2600.0, 7200.0)     # common validity range of the K13/K14 fits
LOGG_MIN = 4.0
HR_EXCESS_MAX = 0.4               # dex above the main-sequence locus
R_MAIN, R_WIDE = 1.6, 2.0         # Earth radii
MSINI_MAX = 5.0                   # Earth masses, used only when no radius
R_GIANT, M_GIANT = 6.0, 50.0      # appendix split of the non-rocky planets


def load_catalog(path):
    return pd.read_csv(path, comment="#", low_memory=False)


def fill_host_teff(df, composite):
    """Where a planet's default parameter set gives no host Teff, take the
    host Teff and its errors from the composite table (same planet name).
    Every other quantity stays as the default solution gives it. Returns the
    filled table, with a boolean column teff_from_composite."""
    d = df.copy()
    c = composite.drop_duplicates("pl_name").set_index("pl_name")
    miss = d["st_teff"].isna() & d["pl_name"].isin(c.index)
    for col in ("st_teff", "st_tefferr1", "st_tefferr2"):
        d.loc[miss, col] = c.loc[d.loc[miss, "pl_name"], col].to_numpy()
    d["teff_from_composite"] = miss & d["st_teff"].notna()
    return d


def host_log_lum(df):
    """log10(L/Lsun): archive st_lum where given, else from st_rad and st_teff."""
    from_r = np.log10(df["st_rad"] ** 2 * (df["st_teff"] / TEFF_SUN_IAU) ** 4)
    return df["st_lum"].where(df["st_lum"].notna(), from_r)


def ms_locus(logteff, logl, logg, deg=3, nclip=5):
    """Main-sequence locus log L(log Teff) fitted to hosts with log g >= 4.3,
    with iterative 3-sigma clipping. Returns polynomial coefficients."""
    m = np.isfinite(logteff) & np.isfinite(logl) & (logg >= 4.3)
    x, y = logteff[m], logl[m]
    keep = np.ones(x.size, bool)
    for _ in range(nclip):
        c = np.polyfit(x[keep], y[keep], deg)
        r = y - np.polyval(c, x)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        keep = np.abs(r) < 3 * s
    return c


CMD_EXCESS_MAX = 1.0              # mag above the Gaia G vs G-Ks main-sequence locus
CMD_COLOUR_RANGE = (0.8, 5.5)     # G-Ks range of the locus fit


def cmd_screen(df, composite=None, deg=4, nclip=6):
    """Photometric check of the hosts, independent of the archive Teff and L:
    Gaia absolute G magnitude (G and parallax) against the G-Ks colour
    (2MASS Ks). A main-sequence locus M_G(G-Ks) is fitted to hosts with
    log g >= 4.3 (one row per host, iterative 3-sigma clipping); cmd_excess
    is how many magnitudes a host lies above (brighter than) it. Where the
    default parameter set lacks G, Ks or the parallax, they are taken from the
    composite table (same planet name). Returns (columns as a DataFrame aligned
    with df, polynomial coefficients, robust scatter in mag)."""
    out = df[["pl_name", "hostname", "st_logg", "sy_gaiamag", "sy_plx", "sy_kmag"]].copy()
    if composite is not None:
        c = composite.drop_duplicates("pl_name").set_index("pl_name")
        for col in ("sy_gaiamag", "sy_plx", "sy_kmag"):
            miss = out[col].isna() & out["pl_name"].isin(c.index)
            out.loc[miss, col] = c.loc[out.loc[miss, "pl_name"], col].to_numpy()
    good = (out["sy_plx"] > 0) & out["sy_gaiamag"].notna() & out["sy_kmag"].notna()
    out["M_G"] = np.where(good, out["sy_gaiamag"] + 5 * np.log10(out["sy_plx"].where(good)) - 10, np.nan)
    out["G_K"] = out["sy_gaiamag"] - out["sy_kmag"]
    h = out[good].drop_duplicates("hostname")
    x, y = h["G_K"].to_numpy(), h["M_G"].to_numpy()
    m = (h["st_logg"].to_numpy() >= 4.3) & (x > CMD_COLOUR_RANGE[0]) & (x < CMD_COLOUR_RANGE[1])
    x, y = x[m], y[m]
    keep = np.ones(x.size, bool)
    for _ in range(nclip):
        coef = np.polyfit(x[keep], y[keep], deg)
        r = y - np.polyval(coef, x)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        keep = np.abs(r) < 3 * s
    in_range = good & out["G_K"].between(*CMD_COLOUR_RANGE)
    out["cmd_excess"] = np.where(in_range, np.polyval(coef, out["G_K"]) - out["M_G"], np.nan)
    out["cmd_flag"] = out["cmd_excess"] > CMD_EXCESS_MAX
    return out[["M_G", "G_K", "cmd_excess", "cmd_flag"]], coef, float(s)


def select(df):
    """Apply the cuts in order. Returns (dataframe with flag columns,
    selection table as a DataFrame of step, remaining, removed, locus coefficients)."""
    d = df.copy()
    d["log_lum"] = host_log_lum(d)
    d["log_teff"] = np.log10(d["st_teff"])
    coef = ms_locus(d["log_teff"].values, d["log_lum"].values, d["st_logg"].values)
    d["hr_excess"] = d["log_lum"] - np.polyval(coef, d["log_teff"])
    a_ok = d["pl_orbsmax"].notna() | (d["pl_orbper"].notna() & d["st_mass"].notna())
    d["flux_from_la"] = d["log_lum"].notna() & a_ok

    steps = [("All planets in the snapshot", np.ones(len(d), bool))]
    m = d["st_teff"].between(*TEFF_RANGE)
    steps.append((f"Host Teff {TEFF_RANGE[0]:.0f}-{TEFF_RANGE[1]:.0f} K", m.values))
    m = m & (d["flux_from_la"] | d["pl_insol"].notna())
    steps.append(("Insolation computable (L and a, or archive pl_insol)", m.values))
    m = m & ~(d["st_logg"] < LOGG_MIN)
    steps.append((f"Host log g >= {LOGG_MIN} (or not reported)", m.values))
    m = m & ~(d["hr_excess"] > HR_EXCESS_MAX)
    steps.append((f"Host within {HR_EXCESS_MAX} dex of main-sequence locus", m.values))
    no_r = d["pl_rade"].isna()
    rocky_wide = (d["pl_rade"] <= R_WIDE) | (no_r & (d["pl_bmasse"] <= MSINI_MAX))
    rocky_main = (d["pl_rade"] <= R_MAIN) | (no_r & (d["pl_bmasse"] <= MSINI_MAX))
    steps.append((f"Rocky, wide: R <= {R_WIDE} RE (or M <= {MSINI_MAX} ME if no radius)",
                  (m & rocky_wide).values))
    steps.append((f"Rocky, main: R <= {R_MAIN} RE (or M <= {MSINI_MAX} ME if no radius)",
                  (m & rocky_main).values))

    rows, prev = [], len(d)
    for name, mask in steps:
        n = int(mask.sum())
        rows.append({"step": name, "remaining": n, "removed": prev - n})
        prev = n
    table = pd.DataFrame(rows)
    d["host_ok"] = steps[4][1]
    d["rocky_wide"] = (m & rocky_wide).values
    d["rocky_main"] = (m & rocky_main).values
    sized = d["pl_rade"].notna() | d["pl_bmasse"].notna()
    d["non_rocky"] = (m & ~rocky_wide & sized).values
    giant = (d["pl_rade"] > R_GIANT) | (no_r & (d["pl_bmasse"] > M_GIANT))
    d["giant"] = d["non_rocky"] & giant.values
    d["mass_is_min"] = d["pl_bmassprov"].astype(str).str.contains("sin", case=False)
    return d, table, coef
