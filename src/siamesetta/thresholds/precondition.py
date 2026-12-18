"""Does the histogram actually satisfy the mixture's premise?"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .mixture import mistakes_histogram

DEFAULT_MAX_RATIO = 0.5


@dataclass(frozen=True)
class BimodalityCheck:
    ok: bool
    ratio: Optional[float]
    valley_bin: Optional[int]
    mode_bins: Optional[tuple]
    reason: str


def _local_modes(hist: np.ndarray):
    """Local maxima with non-zero mass."""
    last = len(hist) - 1
    return [m for m in range(len(hist))
            if hist[m] > 0
            and hist[m] >= hist[max(m - 1, 0)] and hist[m] >= hist[min(m + 1, last)]]


def bimodality_ratio(mistakes, k: int = 12) -> BimodalityCheck:
    """Valley depth between the two tallest modes, over the smaller mode's height."""
    hist = mistakes_histogram(mistakes, k)
    if hist.sum() <= 0:
        return BimodalityCheck(False, None, None, None, "empty histogram")

    modes = _local_modes(hist)
    if len(modes) < 2:
        return BimodalityCheck(False, None, None, None,
                               "fewer than two modes: histogram is unimodal")
    lo, hi = sorted(sorted(modes, key=lambda m: -hist[m])[:2])
    if hi - lo < 2:
        return BimodalityCheck(False, None, None, (lo, hi),
                               "the two tallest modes are adjacent: no valley between them")

    segment = hist[lo + 1:hi]
    valley = int(lo + 1 + int(np.argmin(segment)))
    smaller_mode = float(min(hist[lo], hist[hi]))
    if smaller_mode <= 0:
        return BimodalityCheck(False, None, valley, (lo, hi), "degenerate mode height")
    ratio = float(hist[valley]) / smaller_mode
    return BimodalityCheck(True, ratio, valley, (lo, hi), "measured")


def check_premise(mistakes, k: int = 12,
                  max_ratio: float = DEFAULT_MAX_RATIO) -> BimodalityCheck:
    """Bimodality precondition: trust the mixture only when this passes."""
    check = bimodality_ratio(mistakes, k)
    if not check.ok:
        return check
    if check.ratio >= max_ratio:
        return BimodalityCheck(
            False, check.ratio, check.valley_bin, check.mode_bins,
            f"valley ratio {check.ratio:.3f} >= {max_ratio}: the two modes are not "
            f"separated, so the mixture's premise does not hold on this dataset")
    return BimodalityCheck(True, check.ratio, check.valley_bin, check.mode_bins,
                           f"valley ratio {check.ratio:.3f} < {max_ratio}")
