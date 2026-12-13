#!/usr/bin/env python3
"""Inner-edge sweeps with ExoColumn for one atmosphere case.

Uses ExoColumn's own driver (reference/moist_runaway/hz_inner.run_one), so the
column set-up is exactly that of Haqq-Misra, Wolf & Kopparapu (2026): saturated
pseudoadiabat, isothermal 200 K stratosphere, N2 background with CO2, surface
albedo 0.2736, MT_CKD continuum, flux-only (inverse) mode. Only the N2 partial
pressure, the CO2 mixing ratio and (optionally) the tropospheric relative
humidity are changed here.

Limits are extracted the same way as in the ExoColumn repository:
  runaway = maximum of S_eff(Ts) on the 280-440 K, 5 K grid (hz_mass.py)
  moist   = S_eff where the cold-trap H2O mixing ratio first reaches 3e-3,
            log-linear interpolation on the 300-420 K, 4 K grid (hz_figure7.py)

Usage (from anywhere; EXOCOLUMN is a built ExoColumn tree with run/exocol.exe):

  python3 exocolumn_grid.py --exocolumn EXOCOLUMN --smoke
  python3 exocolumn_grid.py --exocolumn EXOCOLUMN --case base --n2 1 --co2 3.3e-4 --out OUTDIR
  python3 exocolumn_grid.py --exocolumn EXOCOLUMN --case rh_0.5 --rh 0.5 --out OUTDIR

Each case writes OUTDIR/<case>_rows.csv (every run) and OUTDIR/<case>_limits.csv.
One ExoColumn tree runs one case at a time: the executable reads and writes
fixed files inside its tree. Use a separate copy of the tree per parallel job.
"""
import argparse
import csv
import importlib.util
import os
import re
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")   # hz_inner imports matplotlib
import numpy as np

# n68 BT-Settl spectra used by ExoColumn's planet-mass and Figure-6/7 sweeps
STARS = {
    2600: "bt-settl_2600_logg4.5_FeH0_n68.nc",
    3000: "bt-settl_3000_logg4.5_FeH0_n68.nc",
    3300: "bt-settl_3300_logg4.5_FeH0_n68.nc",
    3700: "bt-settl_3700_logg4.5_FeH0_n68.nc",
    4000: "bt-settl_4000_logg4.5_FeH0_n68.nc",
    4500: "bt-settl_4500_logg4.5_FeH0_n68.nc",
    4800: "bt-settl_4800_logg4.5_FeH0_n68.nc",
    5780: "",                                   # Sun: the compile-time default
}
TS_RUNAWAY = np.arange(280.0, 440.0 + 1e-6, 5.0)
TS_MOIST = np.arange(300.0, 420.0 + 1e-6, 4.0)
MOIST_GH_VMR = 3.0e-3
CO2_DEFAULT = 3.3e-4


def load_inner(root):
    path = os.path.join(root, "reference", "moist_runaway", "hz_inner.py")
    spec = importlib.util.spec_from_file_location("hz_inner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not os.path.isfile(mod.EXE):
        sys.exit(f"ExoColumn executable not found: {mod.EXE} (build it first)")
    return mod


def set_co2(inner, co2):
    """Change the CO2 volume mixing ratio in hz_inner's namelist template."""
    tmpl, n = re.subn(r"(\bco2_vmr\s*=\s*)3\.3e-4", rf"\g<1>{co2:.4e}", inner.NML_TEMPLATE)
    if n != 1:
        sys.exit("could not find 'co2_vmr = 3.3e-4' in hz_inner.NML_TEMPLATE; "
                 "check the ExoColumn version (expected commit 2a6b4f7)")
    inner.NML_TEMPLATE = tmpl


def set_rh(inner, rh):
    """Run with a sub-saturated troposphere: relative humidity rh (0 < rh <= 1)
    in ExoColumn's cold-start profile (rh_init), with variable_ps_rh so that the
    dry column mass stays at the N2 pressure (see src/exocol_config.F90)."""
    tmpl, n1 = re.subn(r"(\brh_init\s*=\s*)1\.0\b", rf"\g<1>{rh:.3f}", inner.NML_TEMPLATE)
    tmpl, n2 = re.subn(r"(\bvariable_ps\s*=\s*\.true\.)", r"\g<1>\n  variable_ps_rh = .true.", tmpl, count=1)
    if n1 != 1 or n2 != 1:
        sys.exit("could not set rh_init / variable_ps_rh in hz_inner.NML_TEMPLATE; "
                 "check the ExoColumn version (expected commit 2a6b4f7)")
    inner.NML_TEMPLATE = tmpl


def moist_crossing(ts, vmr, seff):
    ok = np.isfinite(vmr) & np.isfinite(seff) & (vmr > 0)
    ts, vmr, seff = ts[ok], vmr[ok], seff[ok]
    above = np.where(vmr >= MOIST_GH_VMR)[0]
    if above.size == 0 or above[0] == 0:
        return np.nan, np.nan
    lo, hi = above[0] - 1, above[0]
    f = (np.log(MOIST_GH_VMR) - np.log(vmr[lo])) / (np.log(vmr[hi]) - np.log(vmr[lo]))
    return ts[lo] + f * (ts[hi] - ts[lo]), seff[lo] + f * (seff[hi] - seff[lo])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exocolumn", required=True, help="built ExoColumn tree (holds run/exocol.exe)")
    ap.add_argument("--case", default="base")
    ap.add_argument("--n2", type=float, default=1.0, help="N2 partial pressure [bar]")
    ap.add_argument("--co2", type=float, default=CO2_DEFAULT, help="CO2 volume mixing ratio")
    ap.add_argument("--rh", type=float, default=1.0, help="tropospheric relative humidity (1 = saturated)")
    ap.add_argument("--stars", default=",".join(str(t) for t in STARS),
                    help="comma-separated Teff list from: " + ",".join(str(t) for t in STARS))
    ap.add_argument("--out", default=".")
    ap.add_argument("--smoke", action="store_true", help="one run (Sun, Ts = 300 K) and exit")
    a = ap.parse_args()

    root = os.path.abspath(a.exocolumn)
    inner = load_inner(root)
    if a.co2 != CO2_DEFAULT:
        set_co2(inner, a.co2)
    if a.rh != 1.0:
        set_rh(inner, a.rh)

    if a.smoke:
        t0 = time.time()
        r = inner.run_one(300.0, solar_file="", n2_bar=1.0)
        if r is None:
            sys.exit("smoke test FAILED: ExoColumn returned no result (see messages above)")
        print(f"smoke test OK: Sun, Ts=300 K: OLR={r['olr']:.2f} W/m2, ASR={r['asr']:.2f} W/m2, "
              f"S_eff={r['seff']:.4f}, strat H2O={r['strat_vmr']:.2e}  ({time.time() - t0:.1f} s per run)")
        return

    os.makedirs(a.out, exist_ok=True)
    teffs = [int(t) for t in a.stars.split(",")]
    ts_all = np.unique(np.concatenate([TS_RUNAWAY, TS_MOIST]))
    rows_path = os.path.join(a.out, f"{a.case}_rows.csv")
    lim_path = os.path.join(a.out, f"{a.case}_limits.csv")
    print(f"case {a.case}: p_N2 = {a.n2:g} bar, CO2 = {a.co2:.3g}, RH = {a.rh:g}, stars {teffs}, "
          f"{len(ts_all)} surface temperatures each", flush=True)
    limits = []
    with open(rows_path, "w", newline="") as fr:
        wr = csv.writer(fr)
        wr.writerow(["case", "n2_bar", "co2_vmr", "rh", "teff", "ts", "olr", "asr", "albedo", "seff", "strat_vmr"])
        for te in teffs:
            sf = STARS[te]
            seff = np.full(ts_all.size, np.nan)
            vmr = np.full(ts_all.size, np.nan)
            t0 = time.time()
            for j, ts in enumerate(ts_all):
                r = inner.run_one(float(ts), solar_file=sf, n2_bar=a.n2)
                if r is None:
                    continue
                seff[j], vmr[j] = r["seff"], r["strat_vmr"]
                wr.writerow([a.case, a.n2, a.co2, a.rh, te, ts, f"{r['olr']:.4f}", f"{r['asr']:.4f}",
                             f"{r['alpha']:.5f}", f"{r['seff']:.6f}", f"{r['strat_vmr']:.6e}"])
            fr.flush()
            in_run = np.isin(ts_all, TS_RUNAWAY) & np.isfinite(seff)
            if in_run.any():
                k = np.where(in_run)[0][np.nanargmax(seff[in_run])]
                s_run, t_run = float(seff[k]), float(ts_all[k])
            else:
                s_run = t_run = np.nan
            in_m = np.isin(ts_all, TS_MOIST)
            t_mg, s_mg = moist_crossing(ts_all[in_m], vmr[in_m], seff[in_m])
            limits.append([a.case, a.n2, a.co2, a.rh, te, s_run, t_run, s_mg, t_mg])
            print(f"  Teff {te:5d} K: runaway S_eff = {s_run:.4f} (Ts {t_run:.0f} K), "
                  f"moist S_eff = {s_mg:.4f} (Ts {t_mg:.1f} K)  [{time.time() - t0:.0f} s]", flush=True)
    with open(lim_path, "w", newline="") as fl:
        wl = csv.writer(fl)
        wl.writerow(["case", "n2_bar", "co2_vmr", "rh", "teff", "seff_runaway", "ts_runaway", "seff_moist", "ts_moist"])
        wl.writerows(limits)
    print(f"wrote {rows_path} and {lim_path}")


if __name__ == "__main__":
    main()
