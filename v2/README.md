# v2: inner-edge uncertainty budget for known rocky exoplanets

Code, data, tables and figures for *Which uncertainty decides habitable-zone membership? An inner-edge uncertainty budget for known rocky exoplanets* (Adhikary 2026, in preparation). The manuscript source will be added here once the paper is accepted. This replaces the analysis in the repository root, which used a tuned gray model and had coefficient errors (see `../` history).

## Layout

| Path | What it is |
| --- | --- |
| `hzbudget/boundaries.py` | Every published inner and outer edge used in the paper, with its source. No fitted or tuned numbers. |
| `hzbudget/sample.py` | Host screening (Teff range, log g, main-sequence locus), the Gaia G vs G-Ks colour-magnitude check, and rocky-planet cuts. |
| `hzbudget/atmosphere.py` | Background-atmosphere term: ExoColumn limit ratios over the 60-atmosphere grid, priors, and the measurement / atmosphere / model variance split. |
| `hzbudget/history.py` | BHAC15 pre-main-sequence luminosity histories and the fraction of an eccentric orbit spent in the HZ. |
| `data/archive/` | The NASA Exoplanet Archive tables of 2026-12-12: the Planetary Systems table restricted to each planet's default parameter set (main sample) and PSCompPars (cross-check), gzipped. `QUERY.md` gives the ADQL queries. |
| `hzbudget/montecarlo.py` | Per-planet Monte Carlo, P(HZ) under each edge, tidal-locking estimate and rotation-aware 3-D edge, law-of-total-variance split. |
| `tests/test_boundaries.py` | Checks each boundary against published values. |
| `tests/test_consistency.py` | Checks that the count tables, figure inputs, LaTeX tables and numbers quoted in `main.tex` agree with the per-planet results (the checks on `main.tex` are skipped while the manuscript is not in the repository). Run `python -m pytest v2/tests`. |
| `run_analysis.py` | Writes every table in `tables/`: the main run, the sensitivity runs (recomputed insolation, default errors halved and doubled, HM26 outer edge, other weights on the boundaries), the two cross-check catalogs, the non-rocky planets, the size of each physical factor, the recount of the earlier manuscript's catalog (`baseline_recount_earlier_manuscript.csv`), and the revision tables: `gaia_cmd_screen.csv`, `rotation_aware_3d.csv`, `atmosphere_budget.csv` / `atmosphere_planets.csv` / `atmosphere_factors.csv`, `hwo_summary.csv` / `hwo_hpic_stars.csv`, `hwo_detectability.csv` / `hwo_detectability_stars.csv` (HWO target list weighted by single-visit completeness, `hzbudget/hwo.py`), `atmosphere_transfer_test.csv` (ExoColumn ratios scaled for the K13 and K14 edges), `budget_robustness.csv` (precision and host subsets, planet mass fixed, systematic floors), `precision_forecast.csv` / `precision_forecast_planets.csv` (every relevant planet's errors shrunk by a common factor, one quantity at a time, or down to the systematic floor; each planet's gain from halving its errors), `budget_definitions.csv` (other relevance thresholds, and the planets whose in/out label flips between edges), `edge_sensitivity.csv` (how far each 1-D edge moves per 100 K in host Teff and per unit ln M, against the planets' own errors), `pms_runaway_time.csv`, `eccentric_time_in_hz.csv`, `radius_inflation_summary.csv` / `radius_inflation_planets.csv`. |
| `make_paper_inputs.py` | Writes the LaTeX tables `paper/tab_*.tex` (except the hand-written `tab_setup.tex`) and `tables/numbers_for_text.json`. |
| `make_figures.py` | Draws the seven figures in `paper/figures/` from those tables. |
| `data/exocolumn_reference/` | ExoColumn per-mass runaway runs, copied unchanged with their MIT license from github.com/BlueMarbleSpace/ExoColumn (commit in `SOURCE_COMMIT.txt`). |
| `server/` | `run_exocolumn.sh` builds ExoColumn (2a6b4f7) with ExoRT (4ba8e44) on a Linux machine and runs the first six atmosphere cases; `run_atmosphere_grid.sh` reuses that build for the full grid (N2 0.5, 1, 2, 5 bar x CO2 3.3e-4, 1e-3, 3e-3, 1e-2, 5e-2 x relative humidity 1, 0.75, 0.5; 60 cases, about 45 minutes on 16 cores); `exocolumn_grid.py` runs one case; `collect_exocolumn.py` checks the baseline and splits each runaway shift into thermal and albedo parts. |
| `data/exocolumn_grid/` | `atmosphere_grid_limits.csv`: runaway and moist limits of the 60 cases x 7 stellar temperatures (Dec 2026); `atmosphere_grid_rows.tar.gz`: every individual run; `exocolumn_grid_limits.csv`: the earlier six cases, which the grid reproduces exactly. |
| `data/hpic/` | HWO Preliminary Input Catalog v1.1 (Tuchow, Stark & Mamajek 2024; Zenodo 17178761), with `SOURCE.md`. |
| `data/tracks/` | BHAC15 stellar evolution tracks (Baraffe et al. 2015), with `SOURCE.md`. |
| `data/tss25/` | HWO Target Stars and Systems 2025 list (Tuchow et al. 2025, PASP 137, 104402; Zenodo 17195128), with `SOURCE.md`. |
| `make_exocolumn_axis.py` | Superseded; rebuilds only `paper/tab_exocolumn_axis.tex`, which `make_paper_inputs.py` also writes. |
| `paper/` | `figures/`: the seven figures (PNG, and the PDF versions used in the paper). `make_paper_inputs.py` writes the LaTeX tables here. |

## Reproduce

```
python v2/run_analysis.py          # about 6 minutes
python v2/make_paper_inputs.py
python v2/make_figures.py
python -m pytest -q v2/tests
```

Every run uses a fixed seed per planet, so the tables come out identical. If you change the analysis, regenerate the LaTeX tables with `make_paper_inputs.py` rather than editing them by hand, then run the tests.

Needs Python 3.8+, numpy, scipy, pandas, matplotlib and pytest. `run_analysis.py` also reads `../PSCompPars_2026.07.11_02.37.36.csv` in the repository root, the snapshot behind the earlier manuscript.
