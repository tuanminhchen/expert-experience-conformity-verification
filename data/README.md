# Data for expert-experience conformity verification

This repository **does not redistribute third-party raw datasets** unless licensing explicitly permits. Users should download public datasets and place them under `data/raw/` as described below.

## Brazil — Espírito Santo Basin well-log TOC

**Source:** Bione et al., *Comprehensive well-log and geochemical data set of the Espirito Santo Basin, SE Brazil*  
**DOI:** [10.5281/zenodo.10680486](https://doi.org/10.5281/zenodo.10680486)

### Recommended layout

```
data/raw/brazil/
├── cleaned_data.csv          # preferred (preprocessed, ~3,655 samples)
└── full_df.csv               # optional raw Zenodo export (auto-cleaned if cleaned_data.csv missing)
```

### Required columns (after preprocessing)

| Column | Description |
|--------|-------------|
| `DT`, `GR`, `RHOB`, `RESD` | Well logs |
| `TOC` | Lab-measured total organic carbon (%) |
| `WELL` | Well identifier (required for well-blocked robustness check) |

The loader adds `log_RESD = log1p(RESD)` and filters `TOC > 0`.

See also: `data/metadata/brazil_espirito_santo_metadata.md`

## U.S. Bakken — Rock-Eval pyrolysis TOC

**Source:** U.S. Geological Survey / data.gov — programmed-temperature pyrolysis, Bakken Formation

### Recommended layout

```
data/raw/bakken/
└── Total_organic_carbon_programmed_temperature_pyrolysis_Bakken_Formation.csv
```

### Required fields

Rock-Eval pyrolysis variables: `TOC`, `S1`, `S2`, `Tmax`, `Depth` (column names are auto-detected from common USGS aliases).

See also: `data/metadata/bakken_usgs_metadata.md`

## Processed manuscript outputs

Summary CSV files used in the manuscript are included under `outputs/brazil/` and `outputs/bakken/` so reviewers can inspect results without re-running full scans.

## Synthetic demo data

For pipeline smoke tests without downloading raw data:

```bash
bash scripts/quick_test.sh
```

Synthetic data validates code execution only; **numbers will not match the manuscript**.
