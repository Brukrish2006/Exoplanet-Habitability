# Archive snapshots used by v2

Downloaded 2026-12-12 (16:40 UTC) from the NASA Exoplanet Archive TAP service,
https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=<ADQL>&format=csv

| File | ADQL query | Rows |
| --- | --- | --- |
| PS_default_2026.12.12.csv | `select * from ps where default_flag=1` | 6477 |
| PSCompPars_2026.12.12.csv | `select * from pscomppars` | 6477 |

PS_default is the main sample (each planet's default parameter set, all values
from one reference). Where a default solution gives no host Teff (473 planets),
run_analysis.py takes Teff and its errors from PSCompPars of the same date
(hzbudget/sample.py, fill_host_teff); everything else stays as the default
solution gives it. PSCompPars, from the same date, is also run in full as a
cross-check. The July snapshot in the repository root
(PSCompPars_2026.07.11_02.37.36.csv) is the one behind the earlier AISR
manuscript; it is the second cross-check and the input of the baseline recount.
