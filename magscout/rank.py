"""Ranking and active-learning selection.

Score for spintronic altermagnets (all terms optional; missing data -> neutral):
  + w_T     * min(T_N, T_cap) / T_cap          high ordering temperature
  + w_split * min(splitting, s_cap) / s_cap    large non-relativistic spin splitting
  - w_hull  * e_hull / hull_tol                thermodynamic stability
  + w_new   * novel                            not already in the literature DB
Hard filters: must be an altermagnet; e_hull <= hull_max.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


@dataclass
class Weights:
    w_T: float = 1.0
    w_split: float = 1.0
    w_hull: float = 1.0
    w_new: float = 0.5
    T_cap: float = 600.0       # K
    s_cap: float = 1.0         # eV
    hull_tol: float = 0.1      # eV/atom
    hull_max: float = 0.2      # eV/atom


def score(row: Dict, w: Weights = Weights()) -> Optional[float]:
    if not row.get("is_altermagnet"):
        return None
    eh = row.get("e_hull")
    if eh is not None and eh > w.hull_max:
        return None
    s = 0.0
    if row.get("T_N_K") is not None:
        s += w.w_T * min(max(row["T_N_K"], 0.0), w.T_cap) / w.T_cap
    if row.get("spin_split_eV") is not None:
        s += w.w_split * min(row["spin_split_eV"], w.s_cap) / w.s_cap
    if eh is not None:
        s -= w.w_hull * eh / w.hull_tol
    if row.get("novel"):
        s += w.w_new
    return s


def rank(rows: Iterable[Dict], w: Weights = Weights()) -> List[Dict]:
    out = []
    for r in rows:
        sc = score(r, w)
        if sc is not None:
            out.append({**r, "score": round(sc, 4)})
    return sorted(out, key=lambda r: -r["score"])


def select_for_dft(rows: Sequence[Dict], k: int, uncertainty_key: str = "T_N_std",
                   beta: float = 1.0) -> List[Dict]:
    """Upper-confidence-bound pick for the next DFT batch: score + beta*sigma.
    Rows without an uncertainty fall back to their score."""
    def ucb(r):
        return r.get("score", 0.0) + beta * float(r.get(uncertainty_key) or 0.0) / 600.0
    return sorted(rows, key=ucb, reverse=True)[:k]


def write_csv(rows: List[Dict], path: Path, fields: Optional[List[str]] = None) -> Path:
    path = Path(path)
    if not rows:
        path.write_text("")
        return path
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    return path


def read_csv(path: Path) -> List[Dict]:
    def conv(v):
        if v in ("", "None"):
            return None
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v) if any(ch in v for ch in ".eE") else int(v)
        except ValueError:
            return v
    with Path(path).open() as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]
