# Reproducibility guide

This document describes how to reproduce the expert-experience conformity verification experiments reported in the manuscript.

## Environment

- **Python:** 3.10 or newer recommended
- **Dependencies:** see `requirements.txt`

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data download

1. **Brazil:** Download from Zenodo DOI [10.5281/zenodo.10680486](https://doi.org/10.5281/zenodo.10680486). Place `cleaned_data.csv` (or `full_df.csv`) under `data/raw/brazil/`.
2. **Bakken:** Download the USGS Rock-Eval CSV and place it under `data/raw/bakken/`.

Details: `data/README.md`

## Quick smoke test (no raw data)

```bash
bash scripts/quick_test.sh
```

Uses synthetic datasets, 3–5 repeats, and writes to `outputs/tmp/`. Validates imports, module operators, and CSV writers. **Does not reproduce manuscript numbers.**

## Main experiments (manuscript protocol)

### Brazil well-log TOC

Sample-random splits; default **200 repeats**; train sizes **80, 150, 250**.

```bash
python src/run_brazil_scan.py --n-train 80 --n-repeats 200 --output outputs/brazil
```

Full sweep (all train sizes + combo modules):

```bash
python src/run_brazil_scan.py --n-repeats 200 --output outputs/brazil
```

### U.S. Bakken Rock-Eval TOC

Sample-random splits; default **100 repeats**; train sizes **40, 60, 80**.

```bash
python src/run_bakken_scan.py --n-train 60 --n-repeats 100 --output outputs/bakken
```

### Well-blocked robustness (Brazil appendix)

Requires Brazil sample-random summary CSV and `WELL` column in raw data.

```bash
python src/run_brazil_well_blocked.py --n-train 80 --n-repeats 100 --output outputs/brazil
```

**Important:** In each well-blocked repeat, approximately **15% of wells** are held out entirely for testing. Training and validation samples are drawn only from remaining wells. **`n_train=80` means 80 labeled training samples from non-test wells, not 80 wells.**

## Expected outputs

| Script | Primary outputs |
|--------|-----------------|
| `run_brazil_scan.py` | `detector_scan_summary.csv`, `combo_scan_summary.csv` |
| `run_bakken_scan.py` | `detector_scan_summary.csv`, `combo_scan_summary.csv` |
| `run_brazil_well_blocked.py` | `well_blocked_comparison_n80.csv` |

Detail CSVs (`*_detail.csv`) are written during full scans and can be large.

## Random seeds and splits

- **Sample-random:** For each repeat `seed`, `sklearn.model_selection.train_test_split(..., random_state=seed)` defines the test fold; training subsample uses `numpy.random.default_rng(seed)`.
- **Well-blocked:** Entire wells assigned to test via `numpy.random.default_rng(seed)`; train/val indices drawn only from non-test wells.
- **Baseline model:** `HistGradientBoostingRegressor(random_state=seed)` with fixed hyperparameters (see `src/metrics.py`).

## Validation-gated adoption

A constraint is applied on the test fold only if validation-set R² after constraint is **not lower** than baseline validation R².

## Manuscript summary CSVs

Precomputed summary files matching the manuscript are included under `outputs/brazil/` and `outputs/bakken/` for inspection without re-running full scans.

See `docs/paper_mapping.md` for table/figure correspondence.
