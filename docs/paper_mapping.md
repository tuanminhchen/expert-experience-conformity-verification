# Manuscript ↔ repository mapping

Manuscript: *An Expert-Experience Conformity Verification Framework for Data-Scarce Source-Rock Evaluation: International Applications to Brazil and U.S. Bakken TOC Datasets*

## Tables

| Manuscript item | Repository file |
|-----------------|-----------------|
| Table 2 — Brazil single modules (n_train=80) | `outputs/brazil/detector_scan_summary.csv` |
| Table 4 — Brazil combined modules | `outputs/brazil/combo_scan_summary.csv` |
| Table 6 — Bakken single modules (n_train=60) | `outputs/bakken/detector_scan_summary.csv` |
| Table 7 — Bakken combined modules | `outputs/bakken/combo_scan_summary.csv` |
| Appendix Table A1 — Brazil full n_train sweep | `outputs/brazil/detector_scan_summary.csv` |
| Appendix Table A2 — Bakken full n_train sweep | `outputs/bakken/detector_scan_summary.csv` |
| Appendix Table B1 — Well-blocked comparison | `outputs/brazil/well_blocked_comparison_n80.csv` |

## Figures

| Manuscript figure | Repository asset |
|-------------------|------------------|
| Fig. 1 — Workflow schematic | `figures/fig01_workflow.svg` |
| Fig. 2 — Isotonic constraint | Generated separately (see project Plot scripts) |
| Figs. 3–10 — Result plots | Regenerate from summary CSVs (not bundled in minimal release) |

## Key manuscript numbers (Brazil, n_train=80)

| Module | Median ΔR² |
|--------|------------|
| D2 | 0.081 |
| D4 | 0.080 |
| D5 | 0.084 |
| D6 | 0.100 |

## Key manuscript numbers (Bakken)

| Setting | Module | Median ΔR² | Note |
|---------|--------|------------|------|
| n_train=40 | D2 | 0.139 | Recommended |
| n_train=60 | D2 | 0.061 | Recommended |
| n_train=60 | D3 (Tmax–TOC) | ~0.000 | Rejected by conformity scan |

## Well-blocked (Appendix B1, n_train=80)

| Module | Sample-random | Well-blocked | P(Δ>0) |
|--------|---------------|--------------|--------|
| D2 | 0.081 | 0.113 | 0.92 |
| D4 | 0.080 | 0.109 | 0.89 |
| D5 | 0.084 | 0.097 | 0.93 |
| D6 | 0.100 | 0.138 | 0.87 |

## Code entry points

| Experiment | Script |
|------------|--------|
| Brazil scan | `src/run_brazil_scan.py` |
| Bakken scan | `src/run_bakken_scan.py` |
| Well-blocked | `src/run_brazil_well_blocked.py` |
| Module definitions | `src/modules.py` |
| Metrics & scan engine | `src/metrics.py` |
