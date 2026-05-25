# Bakken manuscript summary outputs

| File | Description |
|------|-------------|
| `detector_scan_summary.csv` | Single-module conformity (n_train=40/60/80, 100 repeats) |
| `combo_scan_summary.csv` | Combined modules at n_train=60 |

Regenerate with:

```bash
python src/run_bakken_scan.py --n-repeats 100 --output outputs/bakken
```
