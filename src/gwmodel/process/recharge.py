"""Recharge and ET inputs from gridMET (and land cover for irrigation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Transformer

from gwmodel.process.gridding import AOIGrid


def soil_bucket_recharge(pr, pet, capacity_mm: float, pet_factor: float = 1.0,
                         s0_fraction: float = 0.5) -> np.ndarray:
    """Daily tipping-bucket soil-water balance; returns recharge (mm/d).

    Each day: add precipitation, remove actual ET (the lesser of the stored
    water and ``pet_factor * pet``), and drain anything above ``capacity_mm`` as
    recharge. Works on arrays shaped (time, ...); NaNs give NaN recharge.
    """
    pr = np.asarray(pr, dtype=float)
    pet = np.asarray(pet, dtype=float) * pet_factor
    s = np.full(pr.shape[1:], capacity_mm * s0_fraction)
    out = np.empty_like(pr)
    for t in range(pr.shape[0]):
        s = s + pr[t]
        s = s - np.minimum(s, pet[t])
        r = np.maximum(s - capacity_mm, 0.0)
        s = s - r
        out[t] = r
    return out


def gridmet_recharge(ds: xr.Dataset, capacity_mm: float, pet_factor: float) -> xr.DataArray:
    """Daily bucket recharge (mm/d) on the gridMET grid."""
    r = soil_bucket_recharge(ds["pr"].values, ds["pet"].values, capacity_mm, pet_factor)
    return xr.DataArray(r, coords=ds["pr"].coords, dims=ds["pr"].dims, name="recharge")


def monthly_mean(da: xr.DataArray) -> xr.DataArray:
    """Mean daily rate for each calendar month (time labelled by month start)."""
    return da.resample(time="MS").mean()


def to_grid(da: xr.DataArray, grid: AOIGrid) -> np.ndarray:
    """Sample a (time, lat, lon) gridMET field at model cell centers (nearest).

    Returns (time, nrow, ncol). Cells with no data get the field's mean.
    """
    tr = Transformer.from_crs(grid.modelgrid.crs, 4326, always_xy=True)
    lon, lat = tr.transform(grid.modelgrid.xcellcenters, grid.modelgrid.ycellcenters)
    vals = da.sel(lon=xr.DataArray(lon, dims=("row", "col")),
                  lat=xr.DataArray(lat, dims=("row", "col")), method="nearest").values
    fill = np.nanmean(vals, axis=(1, 2), keepdims=True)
    return np.where(np.isfinite(vals), vals, fill)


def irrigation_rates(fraction: np.ndarray, rate_mm_per_year: float, months, period_start) -> list:
    """Irrigation recharge (m/d) per stress period on cells with irrigated ``fraction``.

    The annual amount is spread evenly over the days of the irrigation
    ``months``. Steady periods (``None`` start) get the annual average.
    """
    months = set(months)
    season_days = sum(pd.Period(f"2001-{m:02d}").days_in_month for m in months)
    in_season = fraction * rate_mm_per_year / 1000.0 / season_days
    annual = fraction * rate_mm_per_year / 1000.0 / 365.25
    out = []
    for start in period_start:
        if start is None:
            out.append(annual)
        elif start.month in months:
            out.append(in_season)
        else:
            out.append(np.zeros_like(fraction))
    return out
