"""Spatial downloads: watershed boundary, elevation, hydrography, land cover."""

from __future__ import annotations

import geopandas as gpd
import py3dep
import pygeohydro
from pynhd import WaterData

from gwmodel.data.cache import cached, raw_dir


def get_huc(aoi_name: str, huc: str, refresh: bool = False) -> gpd.GeoDataFrame:
    """Watershed Boundary Dataset polygon for a HUC-2 ... HUC-12 code (EPSG:4326)."""
    level = len(huc)
    if level not in (2, 4, 6, 8, 10, 12):
        raise ValueError(f"'{huc}' is not a valid HUC code")

    def fetch():
        g = WaterData(f"wbd{level:02d}").byfilter(f"huc{level} = '{huc}'")
        if g.empty:
            raise ValueError(f"HUC {huc} not found in WBD")
        return g.to_crs(4326)

    return cached(raw_dir(aoi_name) / f"huc{huc}.gpkg", fetch, refresh)


def get_dem(aoi_name: str, geometry, resolution: int, crs: str, refresh: bool = False):
    """3DEP bare-earth DEM (m, NAVD88) over ``geometry`` (in EPSG:4326), returned in ``crs``."""

    def fetch():
        dem = py3dep.get_dem(geometry, resolution, crs=4326)
        return dem.rio.reproject(crs, resolution=resolution)

    return cached(raw_dir(aoi_name) / f"dem_{resolution}m.tif", fetch, refresh)


def get_flowlines(aoi_name: str, geometry, refresh: bool = False) -> gpd.GeoDataFrame:
    """NHDPlus v2 flowlines (with value-added attributes) intersecting ``geometry``."""
    fetch = lambda: WaterData("nhdflowline_network").bygeom(geometry, 4326)
    return cached(raw_dir(aoi_name) / "nhd_flowlines.gpkg", fetch, refresh)


def get_waterbodies(aoi_name: str, geometry, refresh: bool = False) -> gpd.GeoDataFrame:
    """NHDPlus v2 waterbodies (lakes, reservoirs, ponds) intersecting ``geometry``."""
    fetch = lambda: WaterData("nhdwaterbody").bygeom(geometry, 4326)
    return cached(raw_dir(aoi_name) / "nhd_waterbodies.gpkg", fetch, refresh)


def get_nlcd(aoi_name: str, gdf: gpd.GeoDataFrame, year: int, crs: str, refresh: bool = False):
    """NLCD land cover classes (30 m) over ``gdf``'s geometry, returned in ``crs``."""

    def fetch():
        lc = pygeohydro.nlcd_bygeom(gdf, resolution=30, years={"cover": [year]})
        da = next(iter(lc.values()))[f"cover_{year}"]
        return da.rio.reproject(crs, resolution=30, nodata=255)

    return cached(raw_dir(aoi_name) / f"nlcd_{year}.tif", fetch, refresh)
