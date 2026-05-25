# U.S. Bakken Formation — data metadata

| Item | Value |
|------|-------|
| Basin | Williston Basin (Bakken Formation) |
| Modality | Rock-Eval programmed-temperature pyrolysis |
| Public release | USGS / data.gov open CSV |
| Manuscript sample count | **196** lab samples |
| Features used | `S1`, `S2`, `TMAX`, `DEPTH` |
| Target | `TOC` (%) — modeled directly (no log transform) |

## Verification modules (geochemical)

- **D2** S2–TOC monotonic (primary supported module)
- **D5** HI-range projection
- **D3** Tmax–TOC monotonic (negative control — rejected in this dataset)

## Train sizes in manuscript

`n_train = 40, 60, 80` with **100 random repeats** each.
