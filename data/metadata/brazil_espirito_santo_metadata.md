# Brazil Espírito Santo Basin — data metadata

| Item | Value |
|------|-------|
| Basin | Espírito Santo Basin, southeastern Brazil |
| Modality | Well logs + lab TOC |
| Public release | Zenodo DOI **10.5281/zenodo.10680486** |
| Manuscript sample count | 3,655 depth samples from **86 wells** (after QC) |
| Features used | `DT`, `GR`, `RHOB`, `log_RESD` |
| Target | `TOC` (%) — model trained on `log1p(TOC)` |

## Quality control (as in manuscript)

- `TOC > 0`
- Finite `DT`, `GR`, `RHOB`, `RESD`
- Pooled samples for methodologic assessment (no layer tags in released tables)

## Well-blocked check

Requires `WELL` column. Approximately **15% of wells** are held out entirely per repeat; `n_train=80` denotes **80 labeled training samples** drawn from non-test wells, not 80 wells.
