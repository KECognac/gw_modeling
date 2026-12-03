"""File-based caching for downloaded datasets."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rioxarray
import xarray as xr

from gwmodel.config import load_settings


def raw_dir(aoi_name: str) -> Path:
    """``data/raw/<aoi_name>/``, created if needed."""
    d = load_settings().data_dir / "raw" / aoi_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cached(path: Path, fetch: Callable, refresh: bool = False):
    """Return the dataset at ``path``, calling ``fetch()`` and saving it first if needed.

    The file type follows the extension: ``.gpkg`` (GeoDataFrame), ``.parquet``
    (DataFrame), ``.nc`` (xarray Dataset), ``.tif`` (xarray DataArray raster).
    """
    path = Path(path)
    if path.exists() and not refresh:
        return _read(path)
    obj = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(obj, path)
    return _read(path)


def _write(obj, path: Path):
    ext = path.suffix
    if ext == ".gpkg":
        obj.to_file(path, driver="GPKG")
    elif ext == ".parquet":
        obj.to_parquet(path)
    elif ext == ".nc":
        obj = obj.drop_attrs() if hasattr(obj, "drop_attrs") else obj
        obj.to_netcdf(path)
    elif ext == ".tif":
        obj.rio.to_raster(path, compress="deflate")
    else:
        raise ValueError(f"don't know how to cache '{ext}' files")


def _read(path: Path):
    ext = path.suffix
    if ext == ".gpkg":
        return gpd.read_file(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".nc":
        with xr.open_dataset(path) as ds:
            return ds.load()
    if ext == ".tif":
        with rioxarray.open_rasterio(path, masked=True) as da:
            return da.squeeze("band", drop=True).load()
    raise ValueError(f"don't know how to read '{ext}' files")
