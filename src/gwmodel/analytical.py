"""Analytical solutions used to check numerical models."""

from __future__ import annotations

import numpy as np
from scipy.special import exp1


def theis_drawdown(r, t, Q: float, T: float, S: float):
    """Theis (1935) drawdown for a fully penetrating well in a confined aquifer.

    s = Q / (4 pi T) * W(u),  u = r^2 S / (4 T t),  W(u) = E1(u).

    ``Q`` is the pumping rate as a positive number (L^3/T), ``T`` the
    transmissivity (L^2/T) and ``S`` the storativity (-). ``r`` and ``t`` broadcast.
    """
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    u = r**2 * S / (4.0 * T * t)
    return Q / (4.0 * np.pi * T) * exp1(u)


def dupuit_recharge_head(x, L: float, h1: float, h2: float, K: float, W: float):
    """Steady unconfined head between two fixed heads with uniform recharge.

    Dupuit-Forchheimer solution:
    h(x)^2 = h1^2 - (h1^2 - h2^2) x / L + (W / K) x (L - x)

    Heads are saturated thickness above a flat aquifer base; ``x`` runs from the
    ``h1`` boundary (x = 0) to the ``h2`` boundary (x = L).
    """
    x = np.asarray(x, dtype=float)
    return np.sqrt(h1**2 - (h1**2 - h2**2) * x / L + (W / K) * x * (L - x))


def dupuit_divide(L: float, h1: float, h2: float, K: float, W: float) -> float:
    """Location of the groundwater divide (maximum head) for the Dupuit case."""
    return L / 2 - K * (h1**2 - h2**2) / (2 * W * L)
