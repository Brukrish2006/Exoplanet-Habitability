#!/usr/bin/env python3
"""Merge the per-case ExoColumn limits and check the baseline case against the
values published with ExoColumn.

    python3 collect_exocolumn.py OUTDIR

Writes OUTDIR/exocolumn_grid_limits.csv (all cases),
OUTDIR/exocolumn_grid_vs_base.csv (each case relative to the baseline) and
OUTDIR/exocolumn_runaway_decomposition.csv, and prints the baseline check.

In ExoColumn's inverse mode S_eff = OLR / ASR with the absorbed flux
ASR = S_in (1 - albedo) for a fixed S_in, so at the runaway point each case's
shift relative to the baseline splits exactly into a thermal part and a
reflection part:
    d ln S_eff = d ln OLR - d ln(1 - albedo). The published values are read from
../data/exocolumn_reference/ (copies of ExoColumn's reference files).
"""
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "data", "exocolumn_reference")


def read_limits(outdir):
    rows = []
    for f in sorted(glob.glob(os.path.join(outdir, "*_limits.csv"))):
        if os.path.basename(f).startswith("exocolumn_grid"):
            continue
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    for r in rows:
        r.setdefault("rh", "1.0")              # files from the first version have no rh column
        for k in ("n2_bar", "co2_vmr", "rh", "teff", "seff_runaway", "ts_runaway", "seff_moist", "ts_moist"):
            r[k] = float(r[k])
    return rows


def runaway_point_fluxes(outdir, case, teff, ts):
    """OLR and albedo of the run at the runaway point (case, Teff, Ts)."""
    f = os.path.join(outdir, f"{case}_rows.csv")
    if not os.path.exists(f) or not np.isfinite(ts):
        return np.nan, np.nan
    with open(f) as fh:
        for r in csv.DictReader(fh):
            if float(r["teff"]) == teff and abs(float(r["ts"]) - ts) < 1e-6:
                return float(r["olr"]), float(r["albedo"])
    return np.nan, np.nan


def main(outdir):
    rows = read_limits(outdir)
    if not rows:
        sys.exit(f"no *_limits.csv files in {outdir}")
    with open(os.path.join(outdir, "exocolumn_grid_limits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    base = {r["teff"]: r for r in rows if r["case"] == "base"}
    if not base:
        sys.exit("no 'base' case found; run it first")

    # baseline against the published ExoColumn runs. The runaway reference is
    # the Figure-7 sweep, made with the same driver (hz_inner.py) as these runs;
    # the planet-mass runs (hz_mass_m1) differ from it by up to 0.4% (Sun).
    pub = np.load(os.path.join(REF, "hz_mass_m1.npz"))
    pub_run = dict(zip(pub["teff"].astype(float), pub["seff_runaway"]))
    moist = {}
    f7 = os.path.join(REF, "hz_figure7.npz")
    if os.path.exists(f7):
        z = np.load(f7)
        if "teff" in z.files:
            if "seff_inner" in z.files:
                moist = dict(zip(z["teff"].astype(float), z["seff_inner"]))
            if "seff_runaway" in z.files:
                pub_run = dict(zip(z["teff"].astype(float), z["seff_runaway"]))
    print("Baseline (1 bar N2, CO2 3.3e-4) against the published ExoColumn values")
    print(" Teff   runaway  published   diff%    moist  published   diff%")
    worst = 0.0
    for te in sorted(base):
        r = base[te]
        pr, pm = pub_run.get(te, np.nan), moist.get(te, np.nan)
        dr = 100 * (r["seff_runaway"] / pr - 1) if np.isfinite(pr) else np.nan
        dm = 100 * (r["seff_moist"] / pm - 1) if np.isfinite(pm) else np.nan
        worst = np.nanmax([worst, abs(dr), abs(dm)])
        print(f" {te:5.0f}  {r['seff_runaway']:.4f}   {pr:.4f}   {dr:+6.2f}   {r['seff_moist']:.4f}   {pm:.4f}   {dm:+6.2f}")
    print(f"largest difference: {worst:.2f}%  ({'OK' if worst < 0.5 else 'CHECK THE BUILD: expected < 0.5%'})")

    out, dec = [], []
    for r in rows:
        b = base.get(r["teff"])
        if b is None:
            continue
        out.append({"case": r["case"], "n2_bar": r["n2_bar"], "co2_vmr": r["co2_vmr"], "rh": r["rh"], "teff": r["teff"],
                    "runaway_ratio_to_base": r["seff_runaway"] / b["seff_runaway"],
                    "moist_ratio_to_base": r["seff_moist"] / b["seff_moist"]})
        olr, alb = runaway_point_fluxes(outdir, r["case"], r["teff"], r["ts_runaway"])
        olr0, alb0 = runaway_point_fluxes(outdir, "base", r["teff"], b["ts_runaway"])
        dec.append({"case": r["case"], "teff": r["teff"], "seff_runaway": r["seff_runaway"], "ts_runaway": r["ts_runaway"],
                    "olr_runaway": olr, "albedo_runaway": alb,
                    "dln_seff": np.log(r["seff_runaway"] / b["seff_runaway"]),
                    "dln_olr": np.log(olr / olr0), "dln_inv_coalbedo": -np.log((1 - alb) / (1 - alb0))})
    with open(os.path.join(outdir, "exocolumn_runaway_decomposition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dec[0]))
        w.writeheader(); w.writerows(dec)
    with open(os.path.join(outdir, "exocolumn_grid_vs_base.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print("\nEach case relative to the baseline (runaway / moist):")
    for case in sorted({o["case"] for o in out}):
        sub = [o for o in out if o["case"] == case]
        rr = [o["runaway_ratio_to_base"] for o in sub]
        mm = [o["moist_ratio_to_base"] for o in sub]
        print(f"  {case:12s} runaway {min(rr):.4f}-{max(rr):.4f}   moist {np.nanmin(mm):.4f}-{np.nanmax(mm):.4f}")
    print("\nRunaway shift split into thermal (OLR) and reflection (albedo) parts, d ln S_eff = d ln OLR - d ln(1-A):")
    for d in dec:
        if d["case"] != "base":
            print(f"  {d['case']:12s} {d['teff']:5.0f} K  d ln S = {d['dln_seff']:+.4f} = {d['dln_olr']:+.4f} (OLR) "
                  f"{d['dln_inv_coalbedo']:+.4f} (albedo)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
