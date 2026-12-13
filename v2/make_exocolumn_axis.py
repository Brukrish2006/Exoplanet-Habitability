"""Superseded: the background-atmosphere table now comes from the full ExoColumn grid.

    python v2/make_exocolumn_axis.py

Table~tab:exocolumn_axis is written by make_paper_inputs.tab_atmosphere() from
data/exocolumn_grid/atmosphere_grid_limits.csv (60 atmospheres, written by
server/run_atmosphere_grid.sh). That grid contains the six cases of the earlier
table (data/exocolumn_grid/exocolumn_grid_limits.csv) and reproduces them
exactly; tests/test_consistency.py checks this. This script only rebuilds that
one table.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_paper_inputs as MPI  # noqa: E402

if __name__ == "__main__":
    MPI.tab_atmosphere()
    print("wrote paper/tab_exocolumn_axis.tex from", MPI.ATM_GRID)
