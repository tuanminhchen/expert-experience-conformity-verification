# Expert-Experience Conformity Verification for Source-Rock TOC Evaluation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This repository provides reproducible code and summary outputs for the manuscript:

> **An Expert-Experience Conformity Verification Framework for Data-Scarce Source-Rock Evaluation: International Applications to Brazil and U.S. Bakken TOC Datasets**

The workflow encodes qualitative domain rules as **verification modules** (range, monotonic, and combined constraints), evaluates their conformity relative to a data-driven baseline, and reports **median ΔR²**, **P(Δ>0)**, **adoption rate**, and robustness metrics under sparse-data random-split experiments.

## Key idea

Traditional explainable machine learning asks *which feature is important*. This framework asks *which expert experience remains useful under local data conditions*. Each module is a testable experience hypothesis that can be **accepted**, **downgraded**, or **rejected** based on conformity metrics—supporting auditable decision support rather than black-box prediction replacement.

## Case studies

1. **Brazil Espírito Santo Basin** — well-log TOC (3,655 samples, 86 wells)
2. **U.S. Bakken Formation** — Rock-Eval pyrolysis TOC (196 samples)

## Repository structure

```
├── src/                  Core library and run scripts
│   ├── common.py         Data loading, paths, synthetic demo data
│   ├── modules.py        Constraint operators and module libraries
│   ├── metrics.py        Splits, evaluation metrics, scan runners
│   ├── run_brazil_scan.py
│   ├── run_bakken_scan.py
│   └── run_brazil_well_blocked.py
├── data/                 Data instructions and metadata (no raw data in repo)
├── outputs/              Manuscript summary CSVs
├── figures/              Workflow schematic (Fig. 1)
├── scripts/              Shell helpers (quick_test, run_all)
└── docs/                 Reproducibility guide and paper mapping
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data availability

- **Brazil:** Public Zenodo release — [DOI: 10.5281/zenodo.10680486](https://doi.org/10.5281/zenodo.10680486)
- **Bakken:** Public USGS / data.gov Rock-Eval pyrolysis CSV

This repository **does not redistribute third-party raw datasets**. Download instructions: [`data/README.md`](data/README.md).

Place files under:

```
data/raw/brazil/cleaned_data.csv
data/raw/bakken/Total_organic_carbon_programmed_temperature_pyrolysis_Bakken_Formation.csv
```

Processed **summary CSVs** used in the manuscript are included under `outputs/`.

## Quick test (no raw data)

```bash
bash scripts/quick_test.sh
```

Uses synthetic data and minimal repeats to verify the pipeline runs end-to-end.

## Reproducing main results

```bash
# Brazil (200 repeats; use --n-train 80 for a single tier)
python src/run_brazil_scan.py --n-train 80 --n-repeats 200 --output outputs/brazil

# Bakken (100 repeats)
python src/run_bakken_scan.py --n-train 60 --n-repeats 100 --output outputs/bakken

# Well-blocked robustness (Brazil appendix)
python src/run_brazil_well_blocked.py --n-train 80 --n-repeats 100 --output outputs/brazil
```

Full protocol: [`docs/reproducibility.md`](docs/reproducibility.md)

## Outputs

| File | Content |
|------|---------|
| `detector_scan_summary.csv` | Per-module median ΔR², P(Δ>0), adoption, recommendation |
| `combo_scan_summary.csv` | Combined verification modules |
| `well_blocked_comparison_n80.csv` | Sample-random vs well-blocked medians (Brazil) |

Manuscript mapping: [`docs/paper_mapping.md`](docs/paper_mapping.md)

## Citation

If you use this repository, please cite the associated manuscript:

```bibtex
@article{chen2026expert,
  title={An Expert-Experience Conformity Verification Framework for Data-Scarce Source-Rock Evaluation: International Applications to Brazil and U.S. Bakken TOC Datasets},
  author={Chen, Junming and Cao, Qiang},
  year={2026},
  note={Manuscript under review}
}
```

## License

[MIT License](LICENSE)

## Contact

**Junming Chen**  
Guilin University of Aerospace Technology  
Email: 2023066@guat.edu.cn
