"""Steps 3-4. The functions of scaling_laws.ipynb, with constants fitted on OUR runs (not web text)."""
import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

WEB = dict(E=1.8172, A=482.01, B=2085.43, alpha=0.3478, beta=0.3658)   # Chinchilla, Besiroglu et al. (2024)


def size_error(N, c):
    return c["A"] / np.power(N, c["alpha"])


def text_error(D, c):
    return c["B"] / np.power(D, c["beta"])


def loss(N, D, c):
    """L(N, D) = E + A/N^alpha + B/D^beta."""
    return c["E"] + size_error(N, c) + text_error(D, c)


def size_needed(D, target, c):
    """Solve L(N, D) = target for N. Below the floor E + B/D^beta there is no answer."""
    gap = target - c["E"] - text_error(D, c)
    with np.errstate(over="ignore"):
        return None if gap <= 0 else float(np.power(c["A"] / gap, 1 / c["alpha"]))


def best_size(D, c):
    """Where alpha A / N^alpha = beta B / D^beta: the trade between model and text stops helping (inf if the fit is degenerate)."""
    with np.errstate(over="ignore"):
        return float(np.power(c["alpha"] * c["A"] / (c["beta"] * c["B"]) * np.power(float(D), c["beta"]), 1 / c["alpha"]))


def fit(N, D, L, delta=1e-3):
    """Fit E, A, alpha, B, beta to our runs (Hoffmann et al.: Huber loss on log L, many starting points)."""
    lN, lD, lL = np.log(N), np.log(D), np.log(L)

    def objective(x):
        a, b, e, al, be = x
        r = logsumexp(np.stack([a - al * lN, b - be * lD, np.full_like(lN, e)]), axis=0) - lL
        return np.where(np.abs(r) <= delta, 0.5 * r**2, delta * (np.abs(r) - 0.5 * delta)).sum()

    best = None
    for a, b, al, be in itertools.product([0, 5, 10, 15], [0, 5, 10, 15], [0.1, 0.3, 0.6], [0.1, 0.3, 0.6]):
        res = minimize(objective, [a, b, np.log(min(L)) - 0.05, al, be], method="L-BFGS-B")
        if best is None or res.fun < best.fun:
            best = res
    a, b, e, al, be = best.x
    return dict(E=float(np.exp(e)), A=float(np.exp(a)), B=float(np.exp(b)), alpha=float(al), beta=float(be))


def fit_kaplan(N, L):
    """Kaplan: L = (Nc/N)^alpha_N, a straight line in log-log."""
    slope, icpt = np.polyfit(np.log(N), np.log(L), 1)
    return dict(alpha_N=float(-slope), N_c=float(np.exp(icpt / -slope)))


# ---- Step 4: which architecture for N ----
def count(blocks, width, vocabulary):
    """N ~ 12 * blocks * width^2 + vocabulary * width."""
    return 12 * blocks * width**2 + vocabulary * width


def choose_architecture(N, vocabulary, shape=64):
    """Width = shape * blocks; try blocks = 1, 2, 3, ... and keep the closest count."""
    options = [(blocks, shape * blocks) for blocks in range(1, 200)]
    return min(options, key=lambda o: abs(np.log(count(*o, vocabulary) / N)))
