"""Thickness of the unconsolidated (alluvial) aquifer from well depths.

Along the Lower Poudre, wells completed in the alluvium, valley fill or terrace
deposits are typically drilled to the shale bedrock, so their total depth is a
direct (if slightly low) estimate of the thickness of unconsolidated deposits.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

from gwmodel.process.gridding import AOIGrid

# USGS aquifer codes: 111xxxx = Holocene, 112xxxx = Pleistocene deposits
# (alluvium, valley fill, terrace, glacial outwash). DWR names the alluvial aquifer.
USGS_UNCONSOLIDATED = ("111", "112")
DWR_UNCONSOLIDATED = ("ALLUVIAL",)


def unconsolidated_depths(sites: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Wells completed in unconsolidated deposits, with a known depth.

    ``sites`` needs ``aquifer``, ``source`` (USGS / DWR) and ``well_depth_m``.
    """
    aq = sites["aquifer"].fillna("").astype(str).str.upper()
    usgs = (sites.source == "USGS") & aq.str[:3].isin(USGS_UNCONSOLIDATED)
    dwr = (sites.source == "DWR") & aq.isin(DWR_UNCONSOLIDATED)
    ok = (usgs | dwr) & (sites.well_depth_m > 0)
    return sites[ok].copy()


def thickness_surface(x, y, depth_m, grid: AOIGrid, default: float, neighbors: int = 8,
                      search_m: float = 4000.0, min_m: float = 5.0,
                      max_m: float = 60.0) -> np.ndarray:
    """Interpolate point thicknesses onto the grid (m, NaN outside the domain).

    Inverse-distance weighting (power 2) of log-thickness over the ``neighbors``
    nearest wells, blended toward ``default`` away from the data with weight
    exp(-(d / search_m)^2), where d is the distance to the nearest well.
    """
    x, y, depth_m = (np.asarray(a, float) for a in (x, y, depth_m))
    mg = grid.modelgrid
    act = grid.idomain == 1
    cx, cy = mg.xcellcenters[act], mg.ycellcenters[act]
    k = min(neighbors, len(x))
    d, i = cKDTree(np.c_[x, y]).query(np.c_[cx, cy], k=k)
    d, i = d.reshape(len(cx), k), i.reshape(len(cx), k)
    w = 1.0 / np.maximum(d, 50.0) ** 2
    logt = (w * np.log(depth_m[i])).sum(axis=1) / w.sum(axis=1)
    blend = np.exp(-((d[:, 0] / search_m) ** 2))
    t = np.exp(blend * logt + (1 - blend) * np.log(default))
    out = np.full(grid.shape, np.nan)
    out[act] = np.clip(t, min_m, max_m)
    return out
