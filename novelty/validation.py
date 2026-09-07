"""Validation harness — Consensual Assessment Technique (CAT).

The step that turns "I built a novelty scorer" into "I validated a novelty scorer
against human judgment and it explains X% of the variance."

Procedure (Amabile's CAT):
  1. Several independent raters score a sample of ideas for novelty on a Likert
     scale (see data/ratings_template.csv for the input format).
  2. Check inter-rater reliability with Krippendorff's ordinal alpha. If raters
     don't agree, there is no "human consensus" to validate against — stop here.
  3. Take the per-idea human consensus (mean rating) and correlate it with each
     automated axis and the composite (Spearman rho, Pearson r, R^2).

Krippendorff's alpha uses the ``krippendorff`` package if installed and otherwise
a self-contained coincidence-matrix implementation (nominal/ordinal/interval).
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Ratings I/O
# ---------------------------------------------------------------------------
def read_ratings_csv(path: str) -> Tuple[np.ndarray, List[str], List[str]]:
    """Read long-format ratings CSV with columns: rater, idea_id, rating.

    Returns (matrix [raters x items] with np.nan for missing, item_ids, rater_ids).
    """
    by_rater: Dict[str, Dict[str, float]] = defaultdict(dict)
    items: List[str] = []
    seen_items = set()
    with open(path, newline="", encoding="utf-8") as f:
        # Allow '#' comment lines and blank lines anywhere in the file.
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        for row in csv.DictReader(lines):
            rater = row["rater"].strip()
            item = row["idea_id"].strip()
            by_rater[rater][item] = float(row["rating"])
            if item not in seen_items:
                seen_items.add(item)
                items.append(item)
    raters = sorted(by_rater)
    mat = np.full((len(raters), len(items)), np.nan)
    for ri, rater in enumerate(raters):
        for ci, item in enumerate(items):
            if item in by_rater[rater]:
                mat[ri, ci] = by_rater[rater][item]
    return mat, items, raters


# ---------------------------------------------------------------------------
# Inter-rater reliability: Krippendorff's alpha
# ---------------------------------------------------------------------------
def _metric(level: str):
    if level == "nominal":
        return lambda a, b, cum, idx: 0.0 if a == b else 1.0
    if level == "interval":
        return lambda a, b, cum, idx: (a - b) ** 2

    # ordinal: squared difference of cumulative rank counts
    def ordinal(a, b, cum, idx):
        va, vb = sorted((a, b))
        s = 0.0
        for val, c in cum.items():
            if va <= val <= vb:
                s += c
        s -= (cum[a] + cum[b]) / 2.0
        return s * s

    return ordinal


def krippendorff_alpha(matrix: np.ndarray, level: str = "ordinal") -> float:
    """Krippendorff's alpha. matrix = raters x units, np.nan for missing."""
    try:  # prefer the reference implementation when available
        import krippendorff  # type: ignore

        return float(krippendorff.alpha(reliability_data=matrix, level_of_measurement=level))
    except Exception:
        pass

    # Self-contained coincidence-matrix fallback.
    data = np.asarray(matrix, dtype=float)
    n_units = data.shape[1]
    values = sorted({v for v in data.ravel() if not math.isnan(v)})
    if len(values) < 2:
        return float("nan")

    coincidence: Dict[Tuple[float, float], float] = defaultdict(float)
    for u in range(n_units):
        col = data[:, u]
        col = col[~np.isnan(col)]
        m_u = len(col)
        if m_u < 2:
            continue
        for a in col:
            for b in col:
                coincidence[(a, b)] += 1.0 / (m_u - 1)

    n_v = {v: sum(coincidence[(v, w)] for w in values) for v in values}
    n_total = sum(n_v.values())
    if n_total < 2:
        return float("nan")
    cum = {v: n_v[v] for v in values}

    metric = _metric(level)
    idx = {v: i for i, v in enumerate(values)}
    d_obs = sum(
        coincidence[(a, b)] * metric(a, b, cum, idx) for a in values for b in values
    )
    d_exp = sum(
        n_v[a] * n_v[b] * metric(a, b, cum, idx) for a in values for b in values
    ) / (n_total - 1)
    if d_exp == 0:
        return float("nan")
    return float(1.0 - d_obs / d_exp)


# ---------------------------------------------------------------------------
# Consensus + correlation
# ---------------------------------------------------------------------------
def consensus_scores(matrix: np.ndarray, item_ids: Sequence[str]) -> Dict[str, float]:
    means = np.nanmean(matrix, axis=0)
    return {item: float(m) for item, m in zip(item_ids, means)}


@dataclass
class AxisValidation:
    axis: str
    n: int
    pearson_r: float
    spearman_rho: float
    r_squared: float

    def summary(self) -> str:
        return (
            f"{self.axis:>16}: r={self.pearson_r:+.3f}  rho={self.spearman_rho:+.3f}  "
            f"R^2={self.r_squared:.3f}  (n={self.n})"
        )


@dataclass
class ValidationResult:
    krippendorff_alpha: float
    level: str
    axes: List[AxisValidation] = field(default_factory=list)
    n_items: int = 0
    n_raters: int = 0

    def summary(self) -> str:
        rel = (
            "reliable" if self.krippendorff_alpha >= 0.667
            else "tentative" if self.krippendorff_alpha >= 0.5
            else "unreliable — interpret correlations with caution"
        )
        lines = [
            f"Inter-rater reliability (Krippendorff ordinal alpha) = "
            f"{self.krippendorff_alpha:.3f}  [{rel}]",
            f"  raters={self.n_raters}, items={self.n_items}",
            "Automated score vs. human novelty consensus:",
        ]
        lines += ["  " + a.summary() for a in self.axes]
        return "\n".join(lines)


def _corr(auto: Sequence[float], human: Sequence[float], axis: str) -> AxisValidation:
    from scipy.stats import pearsonr, spearmanr

    a = np.asarray(auto, dtype=float)
    h = np.asarray(human, dtype=float)
    if len(a) < 3 or np.std(a) == 0 or np.std(h) == 0:
        return AxisValidation(axis, len(a), float("nan"), float("nan"), float("nan"))
    r = float(pearsonr(a, h)[0])
    rho = float(spearmanr(a, h)[0])
    return AxisValidation(axis, len(a), r, rho, r * r)


def validate_scores(
    auto_by_axis: Dict[str, Dict[str, float]],
    ratings_csv: str,
    level: str = "ordinal",
) -> ValidationResult:
    """Correlate precomputed automated scores against human CAT ratings.

    ``auto_by_axis`` maps axis name -> {idea_id: score}. Only idea_ids present in
    both the ratings file and the automated scores are used.
    """
    matrix, item_ids, raters = read_ratings_csv(ratings_csv)
    alpha = krippendorff_alpha(matrix, level=level)
    human = consensus_scores(matrix, item_ids)

    axes: List[AxisValidation] = []
    for axis, scores in auto_by_axis.items():
        common = [i for i in item_ids if i in scores and not math.isnan(human[i])]
        axes.append(
            _corr([scores[i] for i in common], [human[i] for i in common], axis)
        )
    return ValidationResult(
        krippendorff_alpha=alpha, level=level, axes=axes,
        n_items=len(item_ids), n_raters=len(raters),
    )
