"""Two-component binomial mixture over the `mistakes` histogram."""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

EPS = 1e-12

_LOG_COEF_CACHE = {}


def _log_binom_coef(k: int) -> np.ndarray:
    """log C(k, m) for m = 0..k, cached (k is tiny and fixed in practice)."""
    if k not in _LOG_COEF_CACHE:
        _LOG_COEF_CACHE[k] = np.array(
            [math.lgamma(k + 1) - math.lgamma(m + 1) - math.lgamma(k - m + 1)
             for m in range(k + 1)]
        )
    return _LOG_COEF_CACHE[k]


def binom_pmf(k: int, p: float) -> np.ndarray:
    """Binom(m; k, p) for m = 0..k, evaluated in log space."""
    p = min(max(float(p), EPS), 1.0 - EPS)
    m = np.arange(k + 1)
    return np.exp(_log_binom_coef(k) + m * math.log(p) + (k - m) * math.log1p(-p))


def mistakes_histogram(mistakes, k: int) -> np.ndarray:
    """The k+1 numbers the selector is allowed to see."""
    counts = np.bincount(np.asarray(mistakes, dtype=np.int64), minlength=k + 1)
    return counts[: k + 1].astype(float)


@dataclass(frozen=True)
class MixtureFit:
    """A fitted two-component binomial mixture."""

    pi: float
    p_clean: float
    p_noisy: float
    k: int
    loglik: float
    iters: int
    converged: bool

    @property
    def separation(self) -> float:
        """p_noisy - p_clean; how far apart the two components sit."""
        return self.p_noisy - self.p_clean

    def posterior(self) -> np.ndarray:
        """P(noisy | m) for m = 0..k under the fitted model."""
        num_n = self.pi * binom_pmf(self.k, self.p_noisy)
        num_c = (1.0 - self.pi) * binom_pmf(self.k, self.p_clean)
        return num_n / np.maximum(num_n + num_c, EPS)

    def expected_histogram(self, n: float) -> np.ndarray:
        """Expected bin counts for a sample of size n, for goodness-of-fit checks."""
        mix = (self.pi * binom_pmf(self.k, self.p_noisy)
               + (1.0 - self.pi) * binom_pmf(self.k, self.p_clean))
        return n * mix


def fit_mixture(hist, k: int,
                init: Tuple[float, float, float] = (0.30, 0.05, 0.95),
                max_iter: int = 2000, tol: float = 1e-13) -> MixtureFit:
    """Fit the mixture by EM on `hist` (length k+1)."""
    hist = np.asarray(hist, dtype=float)
    n = float(hist.sum())
    if n <= 0:
        raise ValueError("empty histogram: nothing to fit")
    m = np.arange(k + 1, dtype=float)

    pi, p_clean, p_noisy = init
    prev_ll = -np.inf
    loglik = -np.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        b_clean = binom_pmf(k, p_clean)
        b_noisy = binom_pmf(k, p_noisy)
        num_n = pi * b_noisy
        num_c = (1.0 - pi) * b_clean
        den = np.maximum(num_n + num_c, EPS)
        resp = num_n / den
        loglik = float(np.sum(hist * np.log(den)))

        w_noisy = float(np.sum(hist * resp))
        w_clean = float(np.sum(hist * (1.0 - resp)))
        pi = w_noisy / n
        if w_noisy > EPS:
            p_noisy = float(np.sum(hist * resp * m)) / (k * w_noisy)
        if w_clean > EPS:
            p_clean = float(np.sum(hist * (1.0 - resp) * m)) / (k * w_clean)
        pi = min(max(pi, EPS), 1.0 - EPS)
        p_noisy = min(max(p_noisy, EPS), 1.0 - EPS)
        p_clean = min(max(p_clean, EPS), 1.0 - EPS)

        if abs(loglik - prev_ll) < tol * max(1.0, abs(loglik)):
            converged = True
            break
        prev_ll = loglik

    if p_clean > p_noisy:
        p_clean, p_noisy, pi = p_noisy, p_clean, 1.0 - pi
    return MixtureFit(pi=pi, p_clean=p_clean, p_noisy=p_noisy, k=k,
                      loglik=loglik, iters=it, converged=converged)


def crossing(fit: MixtureFit) -> Optional[int]:
    """Smallest m at which the noisy component outweighs the clean one."""
    lhs = fit.pi * binom_pmf(fit.k, fit.p_noisy)
    rhs = (1.0 - fit.pi) * binom_pmf(fit.k, fit.p_clean)
    hits = np.nonzero(lhs > rhs)[0]
    return int(hits[0]) if hits.size else None


def tail_quantile(hist, pi: float) -> int:
    """Smallest m whose upper tail P(mistakes >= m) is at most `pi`."""
    hist = np.asarray(hist, dtype=float)
    total = hist.sum()
    if total <= 0:
        raise ValueError("empty histogram")
    tail = np.cumsum(hist[::-1])[::-1] / total
    for m in range(len(hist)):
        if tail[m] <= pi:
            return m
    return len(hist) - 1
