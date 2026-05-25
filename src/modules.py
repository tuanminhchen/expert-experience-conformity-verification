"""Constraint operators, verification modules, and basin configurations."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from common import BAKKEN_FEATURES, BRAZIL_FEATURES, BasinConfig

# --- constraint operators ---


def apply_range(
    y_pred: np.ndarray,
    y_train: np.ndarray,
    floor: float = 0.0,
    cap_mult: float = 1.1,
    cap_min: float = 15.0,
) -> np.ndarray:
    y_max = max(float(np.max(y_train)) * cap_mult, cap_min)
    return np.clip(y_pred, floor, y_max)


def apply_mono_blend(
    y_pred: np.ndarray,
    x_train: np.ndarray,
    x_apply: np.ndarray,
    y_train: np.ndarray,
    mono_specs: list[tuple[int, bool]],
    blend: float = 0.35,
) -> np.ndarray:
    out = y_pred.copy()
    for j, increasing in mono_specs:
        ir = IsotonicRegression(increasing=increasing, out_of_bounds="clip")
        ir.fit(x_train[:, j], y_train)
        y_iso = ir.predict(x_apply[:, j])
        out = (1.0 - blend) * out + blend * y_iso
    return np.clip(out, 0.0, None)


def fit_s2_toc_linear(s2_train: np.ndarray, toc_train: np.ndarray) -> tuple[float, float]:
    s2 = np.asarray(s2_train, float)
    toc = np.asarray(toc_train, float)
    mask = np.isfinite(s2) & np.isfinite(toc) & (toc > 1e-6)
    if mask.sum() < 5:
        return 1.0, 0.0
    design = np.column_stack([toc[mask], np.ones(mask.sum())])
    try:
        coef, *_ = np.linalg.lstsq(design, s2[mask], rcond=None)
        a, b = float(coef[0]), float(coef[1])
        if not np.isfinite(a) or abs(a) < 1e-8:
            return 1.0, 0.0
        return a, b
    except Exception:
        return 1.0, 0.0


def apply_s2_toc_soft(
    y_pred: np.ndarray,
    s2_apply: np.ndarray,
    a: float,
    b: float,
    lam: float = 0.05,
) -> np.ndarray:
    y = np.asarray(y_pred, float).copy()
    s2 = np.asarray(s2_apply, float)
    mask = np.isfinite(s2) & np.isfinite(a) & (abs(a) > 1e-8)
    if mask.any():
        toc_from_s2 = (s2 - b) / a
        y[mask] = (1.0 - lam) * y[mask] + lam * toc_from_s2[mask]
    return np.clip(y, 0.0, None)


def apply_hi_range(y_pred: np.ndarray, s2_apply: np.ndarray, hi_min: float, hi_max: float) -> np.ndarray:
    y = np.asarray(y_pred, float).copy()
    s2 = np.asarray(s2_apply, float)
    mask = np.isfinite(s2)
    if not mask.any() or hi_max <= hi_min:
        return np.clip(y, 0.0, None)
    toc_low = 100.0 * s2 / max(hi_max, 1e-8)
    if hi_min > 0:
        toc_high = 100.0 * s2 / hi_min
        y[mask] = np.clip(y[mask], toc_low[mask], toc_high[mask])
    else:
        y[mask] = np.maximum(y[mask], toc_low[mask])
    return np.clip(y, 0.0, None)


def fit_hi_bounds(hi_train: np.ndarray, q_low: float = 0.01, q_high: float = 0.99) -> tuple[float, float]:
    hi = np.asarray(hi_train, float)
    hi = hi[np.isfinite(hi)]
    if len(hi) < 5:
        return 0.0, 1e9
    lo = float(np.quantile(hi, q_low))
    hi_v = float(np.quantile(hi, q_high))
    if hi_v <= lo:
        return 0.0, 1e9
    return lo, hi_v


def _mono_specs(
    feature_names: list[str],
    mono_names: list[str],
    mono_increasing: dict[str, bool] | None = None,
) -> list[tuple[int, bool]]:
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    inc = mono_increasing or {}
    return [(name_to_idx[n], inc.get(n, True)) for n in mono_names if n in name_to_idx]


def apply_detector(
    y_pred: np.ndarray,
    detector: dict,
    cfg: BasinConfig,
    x_train: np.ndarray,
    x_apply: np.ndarray,
    y_train: np.ndarray,
    aux_train: dict,
    aux_apply: dict,
) -> np.ndarray:
    y = y_pred.copy()
    if detector.get("use_range"):
        y = apply_range(y, y_train, cap_min=cfg.range_cap_min)
    mono = detector.get("mono_names") or []
    if mono:
        specs = _mono_specs(cfg.feature_names, mono, detector.get("mono_increasing"))
        if specs:
            y = apply_mono_blend(y, x_train, x_apply, y_train, specs, blend=cfg.mono_blend)
    if detector.get("use_s2_toc"):
        s2_tr = aux_train.get("s2")
        s2_ap = aux_apply.get("s2")
        if s2_tr is not None and s2_ap is not None:
            a, b = fit_s2_toc_linear(s2_tr, y_train)
            y = apply_s2_toc_soft(y, s2_ap, a, b, lam=cfg.s2_toc_lambda)
    if detector.get("use_hi_range"):
        s2_tr = aux_train.get("s2")
        s2_ap = aux_apply.get("s2")
        if s2_tr is not None and s2_ap is not None:
            hi_tr = 100.0 * np.asarray(s2_tr, float) / np.maximum(y_train, 1e-6)
            hi_lo, hi_hi = fit_hi_bounds(hi_tr)
            y = apply_hi_range(y, s2_ap, hi_lo, hi_hi)
    return y


# --- Brazil module library ---

BRAZIL_DETECTORS = [
    {
        "detector_id": "D0",
        "name_en": "Unconstrained baseline",
        "geologic_rule_en": "Data-driven only, no geologic constraint",
    },
    {
        "detector_id": "D1",
        "name_en": "TOC range bound",
        "geologic_rule_en": "TOC within physically plausible interval",
        "use_range": True,
    },
    {
        "detector_id": "D2",
        "name_en": "GR–TOC monotonic",
        "geologic_rule_en": "Higher gamma ray tends to associate with higher TOC",
        "mono_names": ["GR"],
    },
    {
        "detector_id": "D4",
        "name_en": "Resistivity–TOC monotonic",
        "geologic_rule_en": "Higher deep resistivity tends to associate with higher TOC",
        "mono_names": ["log_RESD"],
    },
    {
        "detector_id": "D5",
        "name_en": "RHOB–TOC monotonic (decreasing)",
        "geologic_rule_en": "Lower bulk density tends to associate with higher TOC",
        "mono_names": ["RHOB"],
        "mono_increasing": {"RHOB": False},
    },
    {
        "detector_id": "D6",
        "name_en": "Combined monotonic (GR + RESD)",
        "geologic_rule_en": "Joint monotonic trends from GR and resistivity",
        "mono_names": ["GR", "log_RESD"],
    },
    {
        "detector_id": "D1+D6",
        "name_en": "Range + combined monotonic",
        "geologic_rule_en": "Range safety bound plus GR/RESD monotonic fusion",
        "use_range": True,
        "mono_names": ["GR", "log_RESD"],
    },
]

BRAZIL_COMBOS = {
    "E0": BRAZIL_DETECTORS[0],
    "E1": BRAZIL_DETECTORS[2],
    "E2": BRAZIL_DETECTORS[3],
    "E3": {
        "detector_id": "D2+D4",
        "name_en": "GR + resistivity monotonic",
        "geologic_rule_en": "Dual monotonic evidence from GR and resistivity",
        "mono_names": ["GR", "log_RESD"],
    },
    "E4": BRAZIL_DETECTORS[6],
}


def brazil_config() -> BasinConfig:
    return BasinConfig(
        case_id="Brazil_Espirito_Santo",
        feature_names=BRAZIL_FEATURES,
        detectors=BRAZIL_DETECTORS,
        combo_detectors=BRAZIL_COMBOS,
        use_log_target=True,
        range_cap_min=20.0,
    )


# --- Bakken module library ---

BAKKEN_DETECTORS = [
    {
        "detector_id": "D0",
        "name_en": "Unconstrained baseline",
        "geologic_rule_en": "Rock-Eval features only, no post-hoc constraint",
    },
    {
        "detector_id": "D1",
        "name_en": "TOC range bound",
        "geologic_rule_en": "Non-negative TOC with training-set upper cap",
        "use_range": True,
    },
    {
        "detector_id": "D2",
        "name_en": "S2–TOC monotonic",
        "geologic_rule_en": "Higher S2 pyrolysis yield tends to associate with higher TOC",
        "mono_names": ["S2"],
    },
    {
        "detector_id": "D3",
        "name_en": "Tmax–TOC monotonic",
        "geologic_rule_en": "Thermal maturity trend from Tmax",
        "mono_names": ["TMAX"],
    },
    {
        "detector_id": "D4",
        "name_en": "S2–TOC consistency",
        "geologic_rule_en": "Soft alignment with S2 = a·TOC + b fitted on training set",
        "use_s2_toc": True,
    },
    {
        "detector_id": "D5",
        "name_en": "HI-range projection",
        "geologic_rule_en": "Hydrogen index bounds from training-set quantiles",
        "use_hi_range": True,
    },
    {
        "detector_id": "D6",
        "name_en": "Combined S2 monotonic + S2–TOC",
        "geologic_rule_en": "Monotonic S2 trend plus S2–TOC consistency",
        "mono_names": ["S2"],
        "use_s2_toc": True,
    },
    {
        "detector_id": "D1+D6",
        "name_en": "Range + combined geochemical",
        "geologic_rule_en": "Range bound plus S2 monotonic and S2–TOC fusion",
        "use_range": True,
        "mono_names": ["S2"],
        "use_s2_toc": True,
    },
]

BAKKEN_COMBOS = {
    "E0": BAKKEN_DETECTORS[0],
    "E1": BAKKEN_DETECTORS[3],
    "E2": BAKKEN_DETECTORS[2],
    "E3": BAKKEN_DETECTORS[6],
    "E4": BAKKEN_DETECTORS[7],
}


def bakken_config() -> BasinConfig:
    return BasinConfig(
        case_id="US_Bakken",
        feature_names=BAKKEN_FEATURES,
        detectors=BAKKEN_DETECTORS,
        combo_detectors=BAKKEN_COMBOS,
        use_log_target=False,
        range_cap_min=25.0,
        s2_toc_lambda=0.05,
    )
