"""Georeferenced structured grid and raster/vector -> grid-cell operations.

The helpers assume a regular, unrotated grid (constant ``delr == delc``) whose
lower-left corner is at ``(xoff, yoff)`` in a projected CRS, with rasters and
vectors already in that CRS.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from flopy.discretization import StructuredGrid
from flopy.utils.gridintersect import GridIntersect


@dataclass
class AOIGrid:
    modelgrid: StructuredGrid   # 2-D geometry only (no top/botm yet)
    idomain: np.ndarray         # (nrow, ncol) 1 inside the AOI polygon, else 0
    cell_size: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.modelgrid.nrow, self.modelgrid.ncol

    @property
    def ytop(self) -> float:
        return self.modelgrid.yoffset + self.modelgrid.nrow * self.cell_size


def make_grid(polygon: gpd.GeoDataFrame, cell_size: float) -> AOIGrid:
    """Grid covering ``polygon`` (projected CRS), snapped to multiples of ``cell_size``.

    Cells whose centers fall inside the polygon are active.
    """
    xmin, ymin, xmax, ymax = polygon.total_bounds
    xmin, ymin = np.floor(xmin / cell_size) * cell_size, np.floor(ymin / cell_size) * cell_size
    ncol = int(np.ceil((xmax - xmin) / cell_size))
    nrow = int(np.ceil((ymax - ymin) / cell_size))
    mg = StructuredGrid(
        delc=np.full(nrow, cell_size), delr=np.full(ncol, cell_size),
        xoff=xmin, yoff=ymin, crs=polygon.crs,
    )
    geom = polygon.union_all()
    idomain = shapely.contains_xy(geom, mg.xcellcenters, mg.ycellcenters).astype(int)
    return AOIGrid(mg, idomain, cell_size)


def point_cells(grid: AOIGrid, x, y) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of each point (-1 where outside the grid)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    col = np.floor((x - grid.modelgrid.xoffset) / grid.cell_size).astype(int)
    row = np.floor((grid.ytop - y) / grid.cell_size).astype(int)
    nrow, ncol = grid.shape
    bad = (row < 0) | (row >= nrow) | (col < 0) | (col >= ncol)
    row[bad], col[bad] = -1, -1
    return row, col


def raster_to_grid(da, grid: AOIGrid, stat: str = "mean") -> np.ndarray:
    """Aggregate raster pixels to grid cells by ``stat`` ('mean', 'min' or 'max').

    Each pixel is assigned to the cell containing its center. Cells with no
    valid pixels are NaN.
    """
    X, Y = np.meshgrid(da.x.values, da.y.values)
    v = np.asarray(da.values, dtype=float)
    row, col = point_cells(grid, X.ravel(), Y.ravel())
    ok = (row >= 0) & np.isfinite(v.ravel())
    nrow, ncol = grid.shape
    idx = row[ok] * ncol + col[ok]
    vals = v.ravel()[ok]
    n = nrow * ncol
    count = np.bincount(idx, minlength=n).astype(float)
    if stat == "mean":
        out = np.bincount(idx, weights=vals, minlength=n) / np.where(count > 0, count, np.nan)
    elif stat in ("min", "max"):
        out = np.full(n, np.inf if stat == "min" else -np.inf)
        (np.minimum if stat == "min" else np.maximum).at(out, idx, vals)
        out[count == 0] = np.nan
    else:
        raise ValueError(stat)
    return out.reshape(nrow, ncol)


def class_fraction(da, grid: AOIGrid, classes) -> np.ndarray:
    """Fraction of each cell's pixels whose class is in ``classes`` (e.g. NLCD codes)."""
    v = np.asarray(da.values)
    mask = da.copy(data=np.where(np.isfinite(v), np.isin(v, classes).astype(float), np.nan))
    return np.nan_to_num(raster_to_grid(mask, grid, "mean"))


def sample_raster(da, x, y) -> np.ndarray:
    """Raster value at points (nearest pixel)."""
    import xarray as xr

    return da.sel(x=xr.DataArray(np.asarray(x)), y=xr.DataArray(np.asarray(y)), method="nearest").values


def lines_to_cells(lines: gpd.GeoDataFrame, grid: AOIGrid, keep=()) -> pd.DataFrame:
    """Intersect line features with the grid.

    Returns one row per (feature, cell) with ``row``, ``col``, ``length`` (m)
    and the ``keep`` attribute columns of the feature.
    """
    gi = GridIntersect(grid.modelgrid)
    recs = []
    for _, f in lines.iterrows():
        res = gi.intersect(f.geometry, geo_dataframe=False)
        for cellid, length in zip(res["cellids"], res["lengths"]):
            r, c = (cellid if isinstance(cellid, tuple) else grid.modelgrid.get_lrc(cellid)[0][1:])
            recs.append({"row": int(r), "col": int(c), "length": float(length),
                         **{k: f[k] for k in keep}})
    return pd.DataFrame(recs, columns=["row", "col", "length", *keep])


def polygons_to_cells(polys: gpd.GeoDataFrame, grid: AOIGrid, keep=()) -> pd.DataFrame:
    """Intersect polygons with the grid: one row per (feature, cell) with overlap ``area``."""
    gi = GridIntersect(grid.modelgrid)
    recs = []
    for _, f in polys.iterrows():
        res = gi.intersect(f.geometry, geo_dataframe=False)
        for cellid, area in zip(res["cellids"], res["areas"]):
            r, c = (cellid if isinstance(cellid, tuple) else grid.modelgrid.get_lrc(cellid)[0][1:])
            recs.append({"row": int(r), "col": int(c), "area": float(area),
                         **{k: f[k] for k in keep}})
    return pd.DataFrame(recs, columns=["row", "col", "area", *keep])
