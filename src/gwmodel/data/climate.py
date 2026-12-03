"""gridMET daily climate (~4 km): precipitation and reference ET."""

from __future__ import annotations

import pygridmet

from gwmodel.data.cache import cached, raw_dir


def get_gridmet(aoi_name: str, geometry, start: str, end: str,
                variables=("pr", "pet"), refresh: bool = False):
    """Daily gridMET variables over ``geometry`` (EPSG:4326) as an xarray Dataset.

    ``pr`` is precipitation (mm/d) and ``pet`` is grass reference ET (mm/d).
    Cells outside the geometry are NaN, so pass a buffered geometry.
    """

    def fetch():
        ds = pygridmet.get_bygeom(geometry, (start, end), variables=list(variables), crs=4326)
        return ds[list(variables)]

    tag = f"{start[:4]}_{end[:4]}"
    return cached(raw_dir(aoi_name) / f"gridmet_{tag}.nc", fetch, refresh)
