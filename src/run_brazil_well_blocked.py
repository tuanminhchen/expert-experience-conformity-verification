#!/usr/bin/env python3
"""Well-blocked robustness check for Brazil core modules (Appendix Table B1)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from common import DEFAULT_OUT, REPO_ROOT, BasinConfig, load_brazil_data  # noqa: E402
from modules import brazil_config  # noqa: E402
from metrics import compliance_stats, fit_predict_one_seed, split_indices_by_well  # noqa: E402

CORE_IDS = ["D0", "D2", "D4", "D5", "D6"]


def direction_label(sr_med: float, wb_med: float, wb_ppos: float) -> str:
    if sr_med <= 0.005:
        return "Reference baseline" if wb_med <= 0.005 else "N/A"
    if wb_med <= 0.005 or wb_ppos < 0.50:
        return "Not supported"
    if wb_med < sr_med * 0.70 or (sr_med - wb_med) > 0.02:
        return "Supported (weakened)"
    return "Supported"


def run_well_blocked(
    out_dir: Path,
    n_repeats: int = 100,
    n_train: int = 80,
    test_well_frac: float = 0.15,
    data=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if data is None:
        data = load_brazil_data()
    if "well" not in data.aux:
        raise ValueError("WELL column required in Brazil data for well-blocked check")

    wells = np.asarray(data.aux["well"])
    full_cfg = brazil_config()
    detectors = [d for d in full_cfg.detectors if d["detector_id"] in CORE_IDS]
    cfg = BasinConfig(
        case_id=full_cfg.case_id,
        feature_names=full_cfg.feature_names,
        detectors=detectors,
        use_log_target=full_cfg.use_log_target,
        range_cap_min=full_cfg.range_cap_min,
        mono_blend=full_cfg.mono_blend,
    )

    summary_path = out_dir / "detector_scan_summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"{summary_path} not found. Run run_brazil_scan.py first for sample-random baselines."
        )
    sr_summary = pd.read_csv(summary_path)
    sr_n80 = sr_summary[sr_summary["n_train_simulated"] == n_train].set_index("detector_id")

    detail_rows: list[dict] = []
    t0 = time.time()
    for det in detectors:
        for seed in range(n_repeats):
            idx_train, idx_val, idx_test = split_indices_by_well(
                wells, n_train, test_well_frac, seed
            )
            r2_b, r2_d, adopted = fit_predict_one_seed(
                data, cfg, idx_train, idx_test, idx_val, det, seed
            )
            detail_rows.append(
                {
                    "split_mode": "well_blocked",
                    "n_train": n_train,
                    "detector_id": det["detector_id"],
                    "name_en": det["name_en"],
                    "seed": seed,
                    "n_test_wells": len(np.unique(wells[idx_test])),
                    "n_test_samples": len(idx_test),
                    "delta_r2": r2_d - r2_b,
                    "constraint_adopted": adopted,
                    "r2_base": r2_b,
                    "r2_detector": r2_d,
                }
            )
        sub = [r for r in detail_rows if r["detector_id"] == det["detector_id"]]
        stats = compliance_stats(np.array([r["delta_r2"] for r in sub]))
        print(
            f"  {det['detector_id']}: well-blocked median ΔR²={stats['delta_r2_median']:.4f}, "
            f"P+={stats['p_delta_positive']:.2f} ({time.time() - t0:.0f}s total)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(detail_rows)
    detail.to_csv(out_dir / "well_blocked_detail.csv", index=False)

    comp_rows: list[dict] = []
    for det in detectors:
        did = det["detector_id"]
        sub = detail[detail["detector_id"] == did]
        wb_stats = compliance_stats(sub["delta_r2"].to_numpy())
        sr_med = float(sr_n80.loc[did, "delta_r2_median"]) if did in sr_n80.index else 0.0
        comp_rows.append(
            {
                "module": did,
                "sample_random_delta_r2_median": round(sr_med, 3),
                "well_blocked_delta_r2_median": round(wb_stats["delta_r2_median"], 3),
                "well_blocked_p_delta_positive": ""
                if did == "D0"
                else round(wb_stats["p_delta_positive"], 2),
                "direction": direction_label(sr_med, wb_stats["delta_r2_median"], wb_stats["p_delta_positive"]),
            }
        )

    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out_dir / "well_blocked_comparison_n80.csv", index=False)
    print(f"Wrote {out_dir / 'well_blocked_comparison_n80.csv'}")
    return detail, comp


def main() -> None:
    ap = argparse.ArgumentParser(description="Brazil well-blocked robustness check")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT / "brazil")
    ap.add_argument("--n-repeats", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--test-well-frac", type=float, default=0.15)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    out_dir = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    if args.synthetic:
        from common import make_synthetic_brazil

        data = make_synthetic_brazil(n=200, n_wells=20)
    else:
        data = load_brazil_data()

    n_wells = len(np.unique(data.aux.get("well", [])))
    print(
        f"Brazil well-blocked: n={data.n}, wells={n_wells}, "
        f"n_train={args.n_train}, repeats={args.n_repeats}",
        flush=True,
    )
    run_well_blocked(out_dir, args.n_repeats, args.n_train, args.test_well_frac, data=data)


if __name__ == "__main__":
    main()
