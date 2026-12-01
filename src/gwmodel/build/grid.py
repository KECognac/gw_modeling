"""Structured grid (DIS) construction."""

from __future__ import annotations

import flopy
import numpy as np


def cell_centers(nrow: int, ncol: int, delr, delc) -> tuple[np.ndarray, np.ndarray]:
    """Cell-center x and y (2-D arrays) with the origin at the lower-left corner.

    Rows run north to south (row 0 is the top of the map), as in MODFLOW.
    """
    delr = np.broadcast_to(np.asarray(delr, dtype=float), (ncol,))
    delc = np.broadcast_to(np.asarray(delc, dtype=float), (nrow,))
    x = np.cumsum(delr) - delr / 2
    y_from_top = np.cumsum(delc) - delc / 2
    y = delc.sum() - y_from_top
    return np.meshgrid(x, y)


def planar_surface(nrow: int, ncol: int, delr, delc, z0: float, sx: float = 0.0, sy: float = 0.0):
    """Elevation of a tilted plane at cell centers: ``z0 + sx * x + sy * y``.

    ``sx`` and ``sy`` are slopes (rise per unit length) toward the east and north.
    """
    x, y = cell_centers(nrow, ncol, delr, delc)
    return z0 + sx * x + sy * y


def geometric_spacing(n_half: int, d_min: float, factor: float) -> np.ndarray:
    """Symmetric cell widths that grow geometrically away from a central cell.

    Returns ``2 * n_half + 1`` widths: ``[..., d_min*f^2, d_min*f, d_min, d_min*f, ...]``.
    Useful for well problems where resolution matters near the well only.
    """
    side = d_min * factor ** np.arange(1, n_half + 1)
    return np.concatenate([side[::-1], [d_min], side])


def add_dis(
    gwf,
    nlay: int,
    nrow: int,
    ncol: int,
    delr,
    delc,
    top,
    botm,
    idomain=None,
    length_units: str = "meters",
    xorigin: float = 0.0,
    yorigin: float = 0.0,
    angrot: float = 0.0,
):
    """Add a DIS package. ``botm`` is a list with one value or 2-D array per layer."""
    return flopy.mf6.ModflowGwfdis(
        gwf,
        length_units=length_units,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=1 if idomain is None else idomain,
        xorigin=xorigin,
        yorigin=yorigin,
        angrot=angrot,
    )
