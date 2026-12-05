"""Statistics for paired comparisons across subjects."""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p values."""
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]).clip(max=1.0)
    out = np.empty_like(adj)
    out[o] = adj
    return out


def boot_ci(d: np.ndarray, n: int = 10000) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean."""
    rs = np.random.RandomState(0)
    m = d[rs.randint(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon_p(d: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p value of paired differences (1 if all differences are zero)."""
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
