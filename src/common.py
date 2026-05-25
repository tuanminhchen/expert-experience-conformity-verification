"""Paths, data containers, and dataset loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BRAZIL_RAW = RAW_DIR / "brazil"
BAKKEN_RAW = RAW_DIR / "bakken"
DEFAULT_OUT = REPO_ROOT / "outputs"

BRAZIL_FEATURES = ["DT", "GR", "RHOB", "log_RESD"]
BAKKEN_FEATURES = ["S1", "S2", "TMAX", "DEPTH"]


@dataclass
class BasinConfig:
    case_id: str
    feature_names: list[str]
    detectors: list[dict]
    combo_detectors: dict[str, dict] = field(default_factory=dict)
    use_log_target: bool = True
    range_cap_min: float = 15.0
    mono_blend: float = 0.35
    s2_toc_lambda: float = 0.05


@dataclass
class BasinData:
    X: np.ndarray
    y: np.ndarray
    y_model: np.ndarray
    n: int
    aux: dict[str, Any] = field(default_factory=dict)


def read_csv_smart(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(path, engine="python", encoding="latin1")


def detect_bakken_columns(df: pd.DataFrame) -> dict[str, str]:
    aliases = {
        "TOC": ["TOC", "TOC (%)", "TOC (%) ", "TOC_wt_pct"],
        "S1": ["S1 (mg HC/g)", "S1", "S1 (%)"],
        "S2": ["S2 (mg HC/g)", "S2", "S2 (%)"],
        "TMAX": ["TMAX (°C)", "TMAX", "Tmax"],
        "DEPTH": ["Depth (m)", "Depth", "DEPTH"],
    }
    out: dict[str, str] = {}
    for key, candidates in aliases.items():
        for name in candidates:
            if name in df.columns:
                out[key] = name
                break
    return out


def load_brazil_data(cleaned_path: Path | None = None) -> BasinData:
    """Load Brazil Espírito Santo well-log TOC data from data/raw/brazil/."""
    if cleaned_path is None:
        cleaned_path = BRAZIL_RAW / "cleaned_data.csv"
    if not cleaned_path.is_file():
        raw = BRAZIL_RAW / "full_df.csv"
        if not raw.is_file():
            raise FileNotFoundError(
                "Brazil data not found. Download from Zenodo (DOI: 10.5281/zenodo.10680486) "
                "and place cleaned_data.csv or full_df.csv under data/raw/brazil/. "
                "See data/README.md."
            )
        usecols = ["DT", "GR", "RHOB", "RESD", "TOC", "WELL"]
        df = pd.read_csv(raw, usecols=usecols, low_memory=False)
        df["TOC"] = pd.to_numeric(df["TOC"], errors="coerce")
        df = df[df["TOC"].notna() & (df["TOC"] > 0)]
        for col in ("DT", "GR", "RHOB", "RESD"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["DT", "GR", "RHOB", "RESD"])
        df["log_RESD"] = np.log1p(df["RESD"].clip(lower=0))
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cleaned_path, index=False)
    else:
        df = pd.read_csv(cleaned_path)
        if "log_RESD" not in df.columns and "RESD" in df.columns:
            df["log_RESD"] = np.log1p(pd.to_numeric(df["RESD"], errors="coerce").clip(lower=0))

    for col in BRAZIL_FEATURES:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in Brazil data")

    extra = ["WELL"] if "WELL" in df.columns else []
    sub = df[BRAZIL_FEATURES + ["TOC"] + extra].dropna(subset=BRAZIL_FEATURES + ["TOC"])
    x = sub[BRAZIL_FEATURES].values.astype(float)
    y = sub["TOC"].values.astype(float)
    aux: dict[str, Any] = {}
    if "WELL" in sub.columns:
        aux["well"] = sub["WELL"].values
    return BasinData(X=x, y=y, y_model=np.log1p(np.clip(y, 0.0, None)), n=len(y), aux=aux)


def load_bakken_data(data_csv: Path | None = None) -> BasinData:
    """Load U.S. Bakken Rock-Eval pyrolysis data from data/raw/bakken/."""
    if data_csv is None:
        data_csv = BAKKEN_RAW / "Total_organic_carbon_programmed_temperature_pyrolysis_Bakken_Formation.csv"
    if not data_csv.is_file():
        raise FileNotFoundError(
            "Bakken data not found. Download the USGS/data.gov Rock-Eval CSV and place it under "
            "data/raw/bakken/. See data/README.md."
        )
    df = read_csv_smart(data_csv)
    colmap = detect_bakken_columns(df)
    if "TOC" not in colmap:
        raise ValueError(f"TOC column not found in {data_csv}")

    rows: list[dict[str, float]] = []
    toc_col = colmap["TOC"]
    for _, row in df.iterrows():
        toc = pd.to_numeric(row[toc_col], errors="coerce")
        if not np.isfinite(toc):
            continue
        s1 = pd.to_numeric(row.get(colmap.get("S1", ""), np.nan), errors="coerce")
        s2 = pd.to_numeric(row.get(colmap.get("S2", ""), np.nan), errors="coerce")
        tmax = pd.to_numeric(row.get(colmap.get("TMAX", ""), np.nan), errors="coerce")
        depth = pd.to_numeric(row.get(colmap.get("DEPTH", ""), np.nan), errors="coerce")
        if not all(np.isfinite(v) for v in (s1, s2, tmax, depth)):
            continue
        rows.append({"S1": s1, "S2": s2, "TMAX": tmax, "DEPTH": depth, "TOC": toc})

    sub = pd.DataFrame(rows)
    x = sub[BAKKEN_FEATURES].values.astype(float)
    y = sub["TOC"].values.astype(float)
    return BasinData(X=x, y=y, y_model=y.copy(), n=len(y), aux={"s2": sub["S2"].values.astype(float)})


def make_synthetic_brazil(n: int = 120, n_wells: int = 12, seed: int = 0) -> BasinData:
    """Small synthetic dataset for quick_test (not for manuscript numbers)."""
    rng = np.random.default_rng(seed)
    wells = rng.integers(0, n_wells, size=n)
    gr = rng.uniform(40, 120, size=n)
    dt = rng.uniform(60, 100, size=n)
    rhob = rng.uniform(2.2, 2.7, size=n)
    log_resd = rng.uniform(0.5, 2.5, size=n)
    toc = np.clip(0.5 + 0.015 * gr - 0.3 * rhob + rng.normal(0, 0.2, n), 0.1, 8.0)
    x = np.column_stack([dt, gr, rhob, log_resd])
    return BasinData(
        X=x.astype(float),
        y=toc.astype(float),
        y_model=np.log1p(toc).astype(float),
        n=n,
        aux={"well": wells},
    )


def make_synthetic_bakken(n: int = 80, seed: int = 0) -> BasinData:
    """Small synthetic Rock-Eval dataset for quick_test."""
    rng = np.random.default_rng(seed)
    s1 = rng.uniform(0.1, 2.0, size=n)
    s2 = rng.uniform(0.5, 15.0, size=n)
    tmax = rng.uniform(420, 460, size=n)
    depth = rng.uniform(2000, 2800, size=n)
    toc = np.clip(0.8 + 0.08 * s2 + rng.normal(0, 0.3, n), 0.2, 12.0)
    x = np.column_stack([s1, s2, tmax, depth])
    return BasinData(X=x.astype(float), y=toc.astype(float), y_model=toc.copy(), n=n, aux={"s2": s2})
