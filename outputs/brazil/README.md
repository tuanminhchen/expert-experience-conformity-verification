# Brazil manuscript summary outputs

These CSV files match the statistics reported in the English manuscript (sample-random main experiments + well-blocked appendix).

| File | Description |
|------|-------------|
| `detector_scan_summary.csv` | Single-module conformity (n_train=80/150/250, 200 repeats) |
| `combo_scan_summary.csv` | Combined modules at n_train=80 |
| `well_blocked_comparison_n80.csv` | Sample-random vs well-blocked (Appendix Table B1) |

Regenerate with:

```bash
python src/run_brazil_scan.py --n-repeats 200 --output outputs/brazil
python src/run_brazil_well_blocked.py --n-repeats 100 --n-train 80 --output outputs/brazil
```
