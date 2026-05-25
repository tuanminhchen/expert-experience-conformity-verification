"""Splitting, evaluation metrics, and scan runners."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from common import BasinConfig, BasinData
from modules import apply_detector


def split_indices(
    n: int,
    n_train_target: int,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n)
    idx_train_val, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)
    n_tr = min(n_train_target, max(10, int(len(idx_train_val) * 0.85)))
    rng = np.random.default_rng(seed)
    idx_train = rng.choice(idx_train_val, size=n_tr, replace=False)
    idx_val = np.array([i for i in idx_train_val if i not in idx_train])
    if len(idx_val) < max(5, len(idx_train_val) // 10):
        idx_val = idx_train_val[-max(5, len(idx_train_val) // 5) :]
    return idx_train, idx_val, idx_test


def split_indices_by_well(
    well_ids: np.ndarray,
    n_train_target: int,
    test_well_frac: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hold out entire wells for test; train/val drawn only from remaining wells."""
    rng = np.random.default_rng(seed)
    wells = np.asarray(well_ids)
    unique = np.unique(wells)
    n_test_w = max(1, int(round(len(unique) * test_well_frac)))
    test_wells = set(rng.choice(unique, size=n_test_w, replace=False))
    test_idx = np.where(np.isin(wells, list(test_wells)))[0]
    pool_idx = np.where(~np.isin(wells, list(test_wells)))[0]
    if len(pool_idx) < 20:
        raise ValueError("Too few samples left after well holdout")
    n_tr = min(n_train_target, max(10, int(len(pool_idx) * 0.85)))
    n_tr = min(n_tr, len(pool_idx) - max(5, len(pool_idx) // 10))
    train_idx = rng.choice(pool_idx, size=n_tr, replace=False)
    val_idx = np.array([i for i in pool_idx if i not in set(train_idx)])
    if len(val_idx) < max(5, len(pool_idx) // 10):
        val_idx = pool_idx[-max(5, len(pool_idx) // 5) :]
    return train_idx, val_idx, test_idx


def _aux_slice(data: BasinData, idxs: np.ndarray) -> dict:
    out: dict[str, Any] = {}
    for key, val in data.aux.items():
        if val is None:
            out[key] = None
        else:
            out[key] = np.asarray(val)[idxs]
    return out


def fit_predict_one_seed(
    data: BasinData,
    cfg: BasinConfig,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    val_idx: np.ndarray,
    detector: dict,
    seed: int,
) -> tuple[float, float, bool]:
    x, y, y_model = data.X, data.y, data.y_model
    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    x_test, y_test = x[test_idx], y[test_idx]
    y_train_m = y_model[train_idx]

    model = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.1,
        max_iter=400,
        min_samples_leaf=15,
        random_state=seed,
    )
    model.fit(x_train, y_train_m)
    if cfg.use_log_target:
        y_test_pred = np.clip(np.expm1(model.predict(x_test)), 0.0, None)
        y_val_pred = np.clip(np.expm1(model.predict(x_val)), 0.0, None)
    else:
        y_test_pred = np.clip(model.predict(x_test), 0.0, None)
        y_val_pred = np.clip(model.predict(x_val), 0.0, None)

    r2_base = float(r2_score(y_test, y_test_pred))
    if not any(
        detector.get(k)
        for k in ("use_range", "mono_names", "use_s2_toc", "use_hi_range")
    ):
        return r2_base, r2_base, False

    aux_train = _aux_slice(data, train_idx)
    aux_val = _aux_slice(data, val_idx)
    aux_test = _aux_slice(data, test_idx)

    y_det = apply_detector(y_test_pred, detector, cfg, x_train, x_test, y_train, aux_train, aux_test)
    y_val_det = apply_detector(y_val_pred, detector, cfg, x_train, x_val, y_train, aux_train, aux_val)

    adopted = r2_score(y_val, y_val_det) >= r2_score(y_val, y_val_pred)
    if adopted:
        y_test_pred = y_det
    r2_det = float(r2_score(y_test, y_test_pred))
    return r2_base, r2_det, bool(adopted)


def compliance_stats(delta: np.ndarray) -> dict[str, float]:
    return {
        "delta_r2_median": float(np.median(delta)),
        "delta_r2_q10": float(np.quantile(delta, 0.10)),
        "delta_r2_q90": float(np.quantile(delta, 0.90)),
        "p_delta_positive": float(np.mean(delta > 0)),
        "delta_r2_mean": float(np.mean(delta)),
    }


def grade_recommendation(stats: dict[str, float]) -> tuple[str, str, str]:
    p_pos = stats["p_delta_positive"]
    med = stats["delta_r2_median"]
    if p_pos >= 0.70 and med > 0.01:
        return "High", "Low", "Recommended"
    if p_pos >= 0.50:
        return "Medium", "Medium", "Use with caution"
    return "Low", "High", "Not recommended"


def module_recommendation(detector: dict, stats: dict[str, float]) -> tuple[str, str, str]:
    det_id = str(detector.get("detector_id", ""))
    if det_id == "D0":
        return "N/A", "N/A", "Reference baseline"
    if det_id == "D1":
        return "High", "Low", "Safety-only module"
    stability, risk, rec = grade_recommendation(stats)
    if rec == "Not recommended":
        rec = "Rejected by conformity scan"
    return stability, risk, rec


def _format_mono_constraint(mono_names: list[str], mono_increasing: dict[str, bool] | None) -> str:
    inc = mono_increasing or {}
    parts = [f"{n}{'↑' if inc.get(n, True) else '↓'}" for n in mono_names]
    return "mono[" + ",".join(parts) + "]"


def write_catalog(cfg: BasinConfig, out_dir: Path) -> None:
    rows = []
    for det in cfg.detectors:
        parts: list[str] = []
        if det.get("use_range"):
            parts.append("range")
        if det.get("mono_names"):
            parts.append(_format_mono_constraint(det["mono_names"], det.get("mono_increasing")))
        if det.get("use_s2_toc"):
            parts.append("s2_toc")
        if det.get("use_hi_range"):
            parts.append("hi_range")
        rows.append(
            {
                "detector_id": det["detector_id"],
                "name_en": det["name_en"],
                "geologic_rule_en": det["geologic_rule_en"],
                "constraint_form": "|".join(parts) if parts else "none",
                "case": cfg.case_id,
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "detector_catalog.csv", index=False)


def rebuild_detector_summary(detail_path: Path, cfg: BasinConfig, n_total: int) -> pd.DataFrame:
    detail = pd.read_csv(detail_path)
    rows: list[dict] = []
    for det in cfg.detectors:
        for n_train in sorted(detail["n_train"].unique()):
            sub = detail[(detail["n_train"] == n_train) & (detail["detector_id"] == det["detector_id"])]
            if sub.empty:
                continue
            stats = compliance_stats(sub["delta_r2"].to_numpy())
            stability, risk, rec = module_recommendation(det, stats)
            rows.append(
                {
                    "case": cfg.case_id,
                    "n_train_simulated": int(n_train),
                    "n_total": n_total,
                    "detector_id": det["detector_id"],
                    "name_en": det["name_en"],
                    "geologic_rule_en": det["geologic_rule_en"],
                    "adoption_rate": float(sub["constraint_adopted"].astype(bool).mean()),
                    "stability": stability,
                    "risk_level": risk,
                    "recommendation": rec,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def run_detector_scan(
    data: BasinData,
    cfg: BasinConfig,
    out_dir: Path,
    n_repeats: int,
    train_sizes: list[int],
    test_size: float = 0.15,
    resume: bool = True,
    progress_every: int = 10,
    summary_cfg: BasinConfig | None = None,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / "detector_scan_detail.csv"
    summary_path = out_dir / "detector_scan_summary.csv"

    done: set[tuple] = set()
    if resume and detail_path.is_file():
        old = pd.read_csv(detail_path)
        done = {(int(r["n_train"]), str(r["detector_id"]), int(r["seed"])) for _, r in old.iterrows()}

    wrote_header = not detail_path.exists() or detail_path.stat().st_size == 0
    total_blocks = len(train_sizes) * len(cfg.detectors)
    t0_all = time.time()

    block_idx = 0
    for n_train in train_sizes:
        for det in cfg.detectors:
            block_idx += 1
            block_rows: list[dict] = []
            t0_block = time.time()
            ran_new = skipped = 0

            for seed in range(n_repeats):
                key = (n_train, det["detector_id"], seed)
                if key in done:
                    skipped += 1
                    continue
                idx_train, idx_val, idx_test = split_indices(data.n, n_train, test_size, seed)
                r2_b, r2_d, adopted = fit_predict_one_seed(
                    data, cfg, idx_train, idx_test, idx_val, det, seed
                )
                block_rows.append(
                    {
                        "case": cfg.case_id,
                        "experiment": "single_detector_scan",
                        "n_train": n_train,
                        "detector_id": det["detector_id"],
                        "name_en": det["name_en"],
                        "seed": seed,
                        "n_test": len(idx_test),
                        "r2_base": r2_b,
                        "r2_detector": r2_d,
                        "delta_r2": r2_d - r2_b,
                        "constraint_adopted": adopted,
                    }
                )
                done.add(key)
                ran_new += 1
                if progress_every > 0 and (ran_new % progress_every == 0 or seed == n_repeats - 1):
                    print(
                        f"  [{cfg.case_id}] block {block_idx}/{total_blocks} "
                        f"n_train={n_train} {det['detector_id']} seed {seed + 1}/{n_repeats} "
                        f"(new={ran_new}, skip={skipped}, {time.time() - t0_block:.0f}s)",
                        flush=True,
                    )

            if block_rows:
                pd.DataFrame(block_rows).to_csv(
                    detail_path, mode="a", header=wrote_header, index=False
                )
                wrote_header = False

            sub = pd.read_csv(detail_path)
            sub = sub[(sub["n_train"] == n_train) & (sub["detector_id"] == det["detector_id"])]
            stats = compliance_stats(sub["delta_r2"].to_numpy())
            print(
                f"[done] [{cfg.case_id}] block {block_idx}/{total_blocks} "
                f"n_train={n_train} {det['detector_id']}: "
                f"median dR2={stats['delta_r2_median']:.4f}, P+={stats['p_delta_positive']:.2f}, "
                f"total {time.time() - t0_all:.0f}s",
                flush=True,
            )

    scfg = summary_cfg or cfg
    rebuild_detector_summary(detail_path, scfg, data.n).to_csv(summary_path, index=False)
    print(f"[{cfg.case_id}] detector scan finished in {time.time() - t0_all:.0f}s -> {summary_path}")
    return detail_path, summary_path


def run_combo_scan(
    data: BasinData,
    cfg: BasinConfig,
    out_dir: Path,
    n_repeats: int,
    n_train: int,
    test_size: float = 0.15,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_rows: list[dict] = []
    summary_rows: list[dict] = []
    combos = list(cfg.combo_detectors.items())
    t0 = time.time()

    for ci, (combo_id, det) in enumerate(combos, start=1):
        deltas: list[float] = []
        t0_combo = time.time()
        for seed in range(n_repeats):
            idx_train, idx_val, idx_test = split_indices(data.n, n_train, test_size, seed)
            r2_b, r2_d, adopted = fit_predict_one_seed(
                data, cfg, idx_train, idx_test, idx_val, det, seed
            )
            delta = r2_d - r2_b
            deltas.append(delta)
            detail_rows.append(
                {
                    "case": cfg.case_id,
                    "combo_id": combo_id,
                    "detector_id": det["detector_id"],
                    "name_en": det["name_en"],
                    "n_train": n_train,
                    "seed": seed,
                    "delta_r2": delta,
                    "constraint_adopted": adopted,
                    "r2_base": r2_b,
                    "r2_detector": r2_d,
                }
            )
            if (seed + 1) % 10 == 0 or seed == n_repeats - 1:
                print(
                    f"  [{cfg.case_id}] combo {ci}/{len(combos)} {combo_id} "
                    f"seed {seed + 1}/{n_repeats} ({time.time() - t0_combo:.0f}s)",
                    flush=True,
                )
        stats = compliance_stats(np.array(deltas))
        stability, risk, rec = module_recommendation(det, stats)
        summary_rows.append(
            {
                "case": cfg.case_id,
                "combo_id": combo_id,
                "detector_id": det["detector_id"],
                "name_en": det["name_en"],
                "n_train": n_train,
                "stability": stability,
                "risk_level": risk,
                "recommendation": rec,
                **stats,
            }
        )

    dpath = out_dir / "combo_scan_detail.csv"
    spath = out_dir / "combo_scan_summary.csv"
    pd.DataFrame(detail_rows).to_csv(dpath, index=False)
    pd.DataFrame(summary_rows).to_csv(spath, index=False)
    print(f"[{cfg.case_id}] combo scan finished in {time.time() - t0:.0f}s -> {spath}")
    return dpath, spath
