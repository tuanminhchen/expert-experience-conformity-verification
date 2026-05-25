#!/usr/bin/env python3
"""Run verification-module scan for U.S. Bakken Rock-Eval TOC."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from common import DEFAULT_OUT, REPO_ROOT, load_bakken_data  # noqa: E402
from modules import bakken_config  # noqa: E402
from metrics import run_combo_scan, run_detector_scan, write_catalog  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="U.S. Bakken geochemical conformity scan")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT / "bakken")
    ap.add_argument("--n-repeats", type=int, default=100)
    ap.add_argument("--train-sizes", type=str, default="40,60,80")
    ap.add_argument("--n-train", type=int, default=None, help="If set, run only this train size")
    ap.add_argument("--test-size", type=float, default=0.20)
    ap.add_argument("--combo-n-train", type=int, default=60)
    ap.add_argument("--skip-combo", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic demo data (quick test)")
    ap.add_argument("--progress-every", type=int, default=10)
    args = ap.parse_args()

    if args.synthetic:
        from common import make_synthetic_bakken

        data = make_synthetic_bakken()
    else:
        data = load_bakken_data()

    cfg = bakken_config()
    out_dir = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = [args.n_train] if args.n_train is not None else [int(x) for x in args.train_sizes.split(",")]
    print(f"Bakken: n={data.n}, train_sizes={sizes}, output={out_dir}", flush=True)

    write_catalog(cfg, out_dir)
    if args.no_resume:
        for name in (
            "detector_scan_detail.csv",
            "detector_scan_summary.csv",
            "combo_scan_detail.csv",
            "combo_scan_summary.csv",
        ):
            p = out_dir / name
            if p.is_file():
                p.unlink()

    run_detector_scan(
        data,
        cfg,
        out_dir,
        n_repeats=args.n_repeats,
        train_sizes=sizes,
        test_size=args.test_size,
        resume=not args.no_resume,
        progress_every=args.progress_every,
    )
    if not args.skip_combo:
        run_combo_scan(
            data,
            cfg,
            out_dir,
            n_repeats=args.n_repeats,
            n_train=args.combo_n_train if args.n_train is None else args.n_train,
            test_size=args.test_size,
        )
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
