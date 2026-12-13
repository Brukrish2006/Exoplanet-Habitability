#!/usr/bin/env bash
# run_exocolumn.sh: build ExoColumn and run the inner-edge cases for the paper.
#
#   bash run_exocolumn.sh [WORKDIR] [NJOBS]
#
# WORKDIR  where sources, builds and results go (default: $HOME/exocolumn_work)
# NJOBS    cases run in parallel, each in its own copy of the build (default 3;
#          use at most the number of CPU cores)
#
# Needs: git, make, gfortran, NetCDF-Fortran (nf-config on PATH), python3 with
# numpy, netCDF4 and matplotlib. On Ubuntu/Debian:
#   sudo apt install git make gfortran libnetcdff-dev netcdf-bin python3-numpy python3-netcdf4 python3-matplotlib
# or in a conda environment:
#   conda create -n exocol -c conda-forge gfortran netcdf-fortran netcdf4 numpy matplotlib-base make git
#
# Each case is one atmosphere: the ExoColumn baseline (1 bar N2, CO2 3.3e-4,
# saturated troposphere) and variations of the N2 background, of CO2 and of the
# tropospheric relative humidity. For each case and star the script runs 57
# surface temperatures. Results: WORKDIR/results/.
#
# The script resumes: a case whose WORKDIR/results/<case>_limits.csv already
# exists is skipped, and an existing build of the pinned commits is reused. To
# add the humidity cases after a first run, run the same command again.
set -euo pipefail

WORK="$(mkdir -p "${1:-$HOME/exocolumn_work}" && cd "${1:-$HOME/exocolumn_work}" && pwd)"
NJOBS="${2:-3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXOCOLUMN_COMMIT=2a6b4f7ae77a3a6c672f484a100ed6e206c8374e   # version behind the published HM26 runs
EXORT_COMMIT=4ba8e44                                         # ExoRT version used for those runs
STARS="${STARS:-2600,3000,3300,3700,4000,4800,5780}"
# case name, N2 partial pressure [bar], CO2 volume mixing ratio, tropospheric relative humidity
CASES=(
  "base   1.0 3.3e-4 1.0"
  "n2_0.5 0.5 3.3e-4 1.0"
  "n2_2   2.0 3.3e-4 1.0"
  "n2_5   5.0 3.3e-4 1.0"
  "co2_1e-2 1.0 1.0e-2 1.0"
  "co2_5e-2 1.0 5.0e-2 1.0"
  "rh_0.75 1.0 3.3e-4 0.75"
  "rh_0.5  1.0 3.3e-4 0.5"
)
export MPLBACKEND=Agg

echo "== 0. checking tools"
for t in git make gfortran nf-config python3; do
  command -v "$t" >/dev/null || { echo "missing: $t (see the header of this script)"; exit 1; }
done
python3 -c "import numpy, netCDF4, matplotlib" || { echo "python3 needs numpy, netCDF4 and matplotlib"; exit 1; }

cd "$WORK"
echo "== 1. sources"
[ -d ExoRT ] || git clone https://github.com/storyofthewolf/ExoRT.git
git -C ExoRT checkout -q "$EXORT_COMMIT"
[ -d ExoColumn ] || git clone https://github.com/BlueMarbleSpace/ExoColumn.git
git -C ExoColumn checkout -q "$EXOCOLUMN_COMMIT"

echo "== 2. build configuration and extra stellar spectra"
cat > ExoColumn/config.mk <<EOF
USER_FC = gfortran
EXORT_ROOT = $WORK/ExoRT
EOF
cp -n ExoColumn/data/exort_extra/*.nc ExoRT/data/solar/ || true
mkdir -p ExoColumn/iofiles   # the model writes exocol_out.nc here; not in the repo

echo "== 3. build (PVER=200, Earth gravity)"
STAMP="$EXOCOLUMN_COMMIT $EXORT_COMMIT PVER=200 EXO_G=9.80616"
if [ -x ExoColumn/run/exocol.exe ] && [ "$(cat build.stamp 2>/dev/null)" = "$STAMP" ]; then
  echo "  reusing the existing build"
else
  make -C ExoColumn/build clean >/dev/null
  make -C ExoColumn/build PVER=200 EXO_G=9.80616 > build.log 2>&1 || { echo "build failed: see $WORK/build.log"; tail -30 build.log; exit 1; }
  echo "$STAMP" > build.stamp
fi
ls -l ExoColumn/run/exocol.exe

echo "== 4. smoke test (one run)"
python3 "$HERE/exocolumn_grid.py" --exocolumn ExoColumn --smoke

echo "== 5. cases (${#CASES[@]} cases, $NJOBS at a time, stars $STARS)"
mkdir -p results logs
run_case() {
  local name="$1" n2="$2" co2="$3" rh="${4:-1.0}"
  if [ -s "$WORK/results/${name}_limits.csv" ]; then echo "  skip: $name (results exist)"; return 0; fi
  local tree="$WORK/tree_$name"
  rm -rf "$tree"
  mkdir -p "$tree"
  # a private copy of the built tree: the executable writes fixed files in it
  (cd "$WORK/ExoColumn" && tar --exclude=.git --exclude='*.pdf' --exclude='*.png' -cf - .) | (cd "$tree" && tar -xf -)
  python3 "$HERE/exocolumn_grid.py" --exocolumn "$tree" --case "$name" --n2 "$n2" --co2 "$co2" --rh "$rh" \
          --stars "$STARS" --out "$WORK/results" > "$WORK/logs/$name.log" 2>&1 \
    && echo "  done: $name" || echo "  FAILED: $name (see logs/$name.log)"
}
export -f run_case
export WORK HERE STARS
printf '%s\n' "${CASES[@]}" | xargs -P "$NJOBS" -L 1 bash -c 'run_case $0 $1 $2 $3'

echo "== 6. summary"
python3 "$HERE/collect_exocolumn.py" "$WORK/results" | tee "$WORK/results/summary.txt"
echo
echo "Results are in $WORK/results"
