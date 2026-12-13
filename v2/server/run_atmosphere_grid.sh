#!/usr/bin/env bash
# run_atmosphere_grid.sh: ExoColumn inner edges over a factorial grid of
# background atmospheres, for the atmosphere term of the uncertainty budget.
#
#   bash run_atmosphere_grid.sh [WORKDIR] [NJOBS]
#
# WORKDIR  holds a built ExoColumn tree (WORKDIR/ExoColumn/run/exocol.exe, as
#          left by run_exocolumn.sh); results go to WORKDIR/results_atm/
# NJOBS    cases run in parallel, each in its own copy of the built tree
#
# Grid: N2 partial pressure 0.5, 1, 2, 5 bar; CO2 volume mixing ratio
# 3.3e-4, 1e-3, 3e-3, 1e-2, 5e-2; tropospheric relative humidity 0.5, 0.75, 1.
# 60 cases, each over the stars in STARS and 57 surface temperatures.
# The script resumes: a case whose <case>_limits.csv exists is skipped.
set -euo pipefail

WORK="$(cd "${1:-$HOME/exocolumn_work}" && pwd)"
NJOBS="${2:-16}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARS="${STARS:-2600,3000,3300,3700,4000,4800,5780}"
OUT="$WORK/results_atm"
export MPLBACKEND=Agg
[ -x "$WORK/ExoColumn/run/exocol.exe" ] || { echo "no built ExoColumn in $WORK (run run_exocolumn.sh first)"; exit 1; }
mkdir -p "$OUT" "$WORK/logs_atm"

echo "== smoke test, RH 0.5"
python3 - "$HERE" "$WORK/ExoColumn" <<'EOF'
import sys, importlib.util
here, root = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("g", f"{here}/exocolumn_grid.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
inner = g.load_inner(root)
r1 = inner.run_one(320.0, solar_file="", n2_bar=1.0)
g.set_rh(inner, 0.5)
r5 = inner.run_one(320.0, solar_file="", n2_bar=1.0)
print(f"Sun, Ts=320 K: OLR RH=1 {r1['olr']:.2f}, RH=0.5 {r5['olr']:.2f} W/m2; "
      f"S_eff {r1['seff']:.4f} -> {r5['seff']:.4f}")
if not r5['olr'] > r1['olr']:
    sys.exit("RH=0.5 did not raise the OLR: the humidity setting is not taking effect")
EOF

CASES=()
for n2 in 0.5 1.0 2.0 5.0; do
  for co2 in 3.3e-4 1.0e-3 3.0e-3 1.0e-2 5.0e-2; do
    for rh in 1.0 0.75 0.5; do
      CASES+=("n2_${n2}_co2_${co2}_rh_${rh} $n2 $co2 $rh")
    done
  done
done

run_case() {
  local name="$1" n2="$2" co2="$3" rh="$4"
  if [ -s "$OUT/${name}_limits.csv" ]; then echo "  skip: $name"; return 0; fi
  local tree="$WORK/atmtree_$name"
  rm -rf "$tree"; mkdir -p "$tree"
  (cd "$WORK/ExoColumn" && tar --exclude=.git --exclude='*.pdf' --exclude='*.png' -cf - .) | (cd "$tree" && tar -xf -)
  if python3 "$HERE/exocolumn_grid.py" --exocolumn "$tree" --case "$name" --n2 "$n2" --co2 "$co2" --rh "$rh" \
          --stars "$STARS" --out "$OUT" > "$WORK/logs_atm/$name.log" 2>&1; then
    echo "  done: $name"; rm -rf "$tree"
  else
    echo "  FAILED: $name (see logs_atm/$name.log)"
  fi
}
export -f run_case
export WORK HERE STARS OUT
echo "== ${#CASES[@]} cases, $NJOBS at a time, stars $STARS"
printf '%s\n' "${CASES[@]}" | xargs -P "$NJOBS" -L 1 bash -c 'run_case $0 $1 $2 $3'
python3 - "$OUT" <<'EOF'
import sys, glob, csv
rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*_limits.csv")):
    if f.endswith("atmosphere_grid_limits.csv"):
        continue
    with open(f) as fh:
        rows += list(csv.DictReader(fh))
with open(f"{sys.argv[1]}/atmosphere_grid_limits.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> {sys.argv[1]}/atmosphere_grid_limits.csv")
EOF
echo "ALL DONE"
