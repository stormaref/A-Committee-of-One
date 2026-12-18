"""Label-free selection of the detection threshold `tau_d`."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .mixture import MixtureFit, crossing, fit_mixture, mistakes_histogram, tail_quantile

MECHANISM_CROSSING = "mixture crossing"
MECHANISM_QUANTILE = "pi-quantile"
MECHANISM_MIN_FLOOR = "tau_d >= ceil(k/2) floor"
MECHANISM_RETENTION = "retention floor"
MECHANISM_UNDEFINED_CROSSING = "UNDEFINED: mixture has no crossing"
MECHANISM_UNDEFINED_RETENTION = "UNDEFINED: retention unreachable at any tau_d"

_RULE_MECHANISM = {"crossing": MECHANISM_CROSSING, "quantile": MECHANISM_QUANTILE}


@dataclass(frozen=True)
class ThresholdSelection:
    """The chosen threshold and everything needed to audit how it was chosen."""

    tau_d: Optional[int]
    tau_r: int
    mechanism: str
    raw: Optional[int]
    after_min_floor: Optional[int]
    retention: float
    fit: MixtureFit

    @property
    def noise_rate_estimate(self) -> float:
        """pi_hat."""
        return self.fit.pi

    @property
    def guard_changed_it(self) -> bool:
        return self.mechanism in (MECHANISM_MIN_FLOOR, MECHANISM_RETENTION)

    @property
    def is_defined(self) -> bool:
        return self.tau_d is not None


def retention(mistakes, mode_count, tau_d: int, tau_r: int) -> float:
    """Fraction of samples surviving cleaning at (tau_d, tau_r)."""
    mistakes = np.asarray(mistakes)
    mode_count = np.asarray(mode_count)
    n = len(mistakes)
    if n == 0:
        return 1.0
    removed = int(np.sum((mistakes >= tau_d) & (mode_count < tau_r)))
    return (n - removed) / n


def select_tau_d(mistakes, mode_count, k: int = 12, tau_r: int = 6,
                 min_keep: float = 0.80, min_tau_d: Optional[int] = None,
                 rule: str = "crossing",
                 init: Tuple[float, float, float] = (0.30, 0.05, 0.95)
                 ) -> ThresholdSelection:
    """Choose `tau_d` from the mistakes histogram, reading no clean labels."""
    if rule not in ("crossing", "quantile"):
        raise ValueError(f"unknown rule {rule!r}; expected 'crossing' or 'quantile'")
    if min_tau_d is None:
        min_tau_d = math.ceil(k / 2)

    hist = mistakes_histogram(mistakes, k)
    fit = fit_mixture(hist, k, init=init)
    raw = crossing(fit) if rule == "crossing" else tail_quantile(hist, fit.pi)

    if raw is None:
        return ThresholdSelection(None, tau_r, MECHANISM_UNDEFINED_CROSSING,
                                  None, None, float("nan"), fit)

    after_floor = max(raw, min_tau_d)
    tau_d = after_floor
    while tau_d <= k and retention(mistakes, mode_count, tau_d, tau_r) < min_keep:
        tau_d += 1
    if tau_d > k:
        return ThresholdSelection(None, tau_r, MECHANISM_UNDEFINED_RETENTION,
                                  raw, after_floor, float("nan"), fit)

    if tau_d > after_floor:
        mechanism = MECHANISM_RETENTION
    elif after_floor > raw:
        mechanism = MECHANISM_MIN_FLOOR
    else:
        mechanism = _RULE_MECHANISM[rule]
    return ThresholdSelection(int(tau_d), tau_r, mechanism, raw, after_floor,
                              retention(mistakes, mode_count, tau_d, tau_r), fit)
