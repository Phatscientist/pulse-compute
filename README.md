# pulse-compute

Public compute runner for one round of the 8DHD program; emptied once results are collected.

Round 12: `.github/workflows/r12.yml` runs one pipeline per branch `r12-<agent>` (code in `code/`, interface in the
workflow header). Main carries only the starting knot `data/A0_tT.npz` (checked against `data/SHA256SUMS_data`).
Results (JSON and logs) are committed back to each branch; field arrays stay in 2-day artifacts.
