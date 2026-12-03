"""USGS water data (streamflow and groundwater levels) via ``dataretrieval``.

Uses the USGS Water Data OGC APIs (``dataretrieval.waterdata``), which replace
the legacy NWIS web services. Calls are wrapped here so an endpoint change only
needs fixing in one place.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
from dataretrieval import waterdata

from gwmodel.data.cache import cached, raw_dir

CFS_TO_M3D = 0.0283168466 * 86400.0
FT_TO_M = 0.3048


def _to_gdf(df) -> gpd.GeoDataFrame:
    gdf = df if isinstance(df, gpd.GeoDataFrame) else gpd.GeoDataFrame(df, geometry="geometry")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf


def get_daily_streamflow(aoi_name: str, bbox, start: str, end: str,
                         refresh: bool = False) -> gpd.GeoDataFrame:
    """Daily mean discharge (00060, statistic 00003) for every gage in ``bbox``.

    ``bbox`` is (west, south, east, north) in degrees. Returns long-format rows
    with ``monitoring_location_id``, ``time``, ``q_cfs``, ``q_m3d`` and geometry.
    """

    def fetch():
        df, _ = waterdata.get_daily(
            bbox=list(bbox), parameter_code="00060", statistic_id="00003", time=f"{start}/{end}"
        )
        df = _to_gdf(df)
        df["time"] = pd.to_datetime(df["time"])
        df = df.rename(columns={"value": "q_cfs"})
        df["q_m3d"] = df["q_cfs"] * CFS_TO_M3D
        keep = ["monitoring_location_id", "time", "q_cfs", "q_m3d", "approval_status", "geometry"]
        return df[keep]

    return cached(raw_dir(aoi_name) / f"usgs_daily_q_{start[:4]}_{end[:4]}.gpkg", fetch, refresh)


def get_monitoring_locations(aoi_name: str, bbox, site_type_code: str,
                             refresh: bool = False) -> gpd.GeoDataFrame:
    """Monitoring-location metadata (e.g. ``"ST"`` streams, ``"GW"`` wells) in ``bbox``."""

    def fetch():
        df, _ = waterdata.get_monitoring_locations(bbox=list(bbox), site_type_code=site_type_code)
        return _to_gdf(df)

    return cached(raw_dir(aoi_name) / f"usgs_sites_{site_type_code}.gpkg", fetch, refresh)


def get_gw_levels(aoi_name: str, bbox, refresh: bool = False) -> gpd.GeoDataFrame:
    """All USGS depth-to-water field measurements (72019, ft below land surface) in ``bbox``.

    In this region most are historical (1950s-70s); recent monitoring is done by
    the state (see ``gwmodel.data.dwr``).
    """

    def fetch():
        df, _ = waterdata.get_field_measurements(bbox=list(bbox), parameter_code="72019")
        df = _to_gdf(df)
        df["time"] = pd.to_datetime(df["time"])
        df["dtw_m"] = df["value"].astype(float) * FT_TO_M
        keep = ["monitoring_location_id", "time", "value", "dtw_m", "qualifier", "geometry"]
        return df[keep].rename(columns={"value": "dtw_ft"})

    return cached(raw_dir(aoi_name) / "usgs_gw_levels.gpkg", fetch, refresh)
