"""Hydrograph separation: estimate the baseflow part of a streamflow record."""

from __future__ import annotations

import numpy as np
import pandas as pd


def eckhardt(q: pd.Series, a: float = 0.98, bfi_max: float = 0.8) -> pd.Series:
    """Eckhardt (2005) recursive digital filter on daily flow.

    ``a`` is the recession constant and ``bfi_max`` the maximum baseflow index
    (0.8 is typical for perennial streams on porous aquifers). Gaps are
    interpolated before filtering. Baseflow never exceeds total flow.
    """
    qv = q.interpolate(limit_direction="both").to_numpy(dtype=float)
    b = np.empty_like(qv)
    b[0] = qv[0] * bfi_max
    for t in range(1, len(qv)):
        b[t] = ((1 - bfi_max) * a * b[t - 1] + (1 - a) * bfi_max * qv[t]) / (1 - a * bfi_max)
        b[t] = min(b[t], qv[t])
    return pd.Series(b, index=q.index, name="baseflow")
