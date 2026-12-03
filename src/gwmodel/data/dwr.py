"""Colorado Division of Water Resources (DWR): groundwater levels and streamflow.

The state runs the active water-level network in Colorado (many wells are
former USGS sites) and operates some former USGS streamgages, such as the
Cache la Poudre near Greeley (CLAGRECO, USGS 06752500). Public REST API, no
key needed for modest use: https://dwr.state.co.us/Rest/GET/Help
"""

from __future__ import annotations

import time

import geopandas as gpd
import pandas as pd
import requests

from gwmodel.data.cache import cached, raw_dir

API = "https://dwr.state.co.us/Rest/GET/api/v2"
BASE = f"{API}/groundwater/waterlevels"
FT_TO_M = 0.3048
CFS_TO_M3D = 0.0283168466 * 86400.0


def _get_all(endpoint: str, params: dict, page_size: int = 5000, pause: float = 0.2,
             base: str = BASE) -> list[dict]:
    """Fetch every page of a DWR endpoint."""
    rows, page = [], 1
    while True:
        p = {"format": "json", "pageSize": page_size, "pageIndex": page, **params}
        for attempt in range(4):  # the API times out now and then on large pages
            try:
                r = requests.get(f"{base}/{endpoint}/", params=p, timeout=180)
                break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
        if r.status_code == 404:  # DWR returns 404 when there are no results
            break
        r.raise_for_status()
        js = r.json()
        rows.extend(js.get("ResultList", []))
        if page >= js.get("PageCount", 1):
            break
        page += 1
        time.sleep(pause)
    return rows


def get_wells(aoi_name: str, lat: float, lon: float, radius_mi: float,
              refresh: bool = False) -> gpd.GeoDataFrame:
    """Water-level wells within ``radius_mi`` of a point (EPSG:4326 points)."""

    def fetch():
        rows = _get_all("wells", {"latitude": lat, "longitude": lon, "radius": radius_mi,
                                  "units": "miles"})
        df = pd.DataFrame(rows)
        for c in ("porStart", "porEnd", "measurementDate"):
            df[c] = pd.to_datetime(df[c], errors="coerce")
        return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)

    return cached(raw_dir(aoi_name) / "dwr_wells.gpkg", fetch, refresh)


def get_measurements(aoi_name: str, well_ids, start: str, refresh: bool = False) -> pd.DataFrame:
    """Water-level measurements since ``start`` for the given DWR ``wellId``s.

    One request per well, so filter the well list first. Depths are converted
    to meters (``dtw_m``, depth below land surface).
    """
    well_ids = sorted({int(w) for w in well_ids})
    mmddyyyy = pd.Timestamp(start).strftime("%m/%d/%Y")

    def fetch():
        rows = []
        for wid in well_ids:
            rows.extend(_get_all("wellmeasurements", {"wellId": wid, "min-measurementDate": mmddyyyy}))
            time.sleep(0.2)
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["measurementDate"], utc=True).dt.tz_localize(None).dt.normalize()
        df["dtw_m"] = df["depthWaterBelowLandSurface"].astype(float) * FT_TO_M
        return df[["wellId", "wellName", "time", "depthWaterBelowLandSurface", "dtw_m",
                   "elevationOfWater", "dataSource", "published"]]

    return cached(raw_dir(aoi_name) / f"dwr_measurements_{start[:4]}.parquet", fetch, refresh)


def get_streamflow_daily(aoi_name: str, abbrev: str, start: str, end: str,
                         refresh: bool = False) -> gpd.GeoDataFrame:
    """Daily mean streamflow for a DWR station (same columns as the USGS table).

    ``monitoring_location_id`` is ``"DWR-<abbrev>"``.
    """

    def fetch():
        fmt = lambda d: pd.Timestamp(d).strftime("%m/%d/%Y")
        rows = _get_all("surfacewatertsday", {"abbrev": abbrev, "min-measDate": fmt(start),
                                              "max-measDate": fmt(end)},
                        base=f"{API}/surfacewater")
        st = _get_all("surfacewaterstations", {"abbrev": abbrev}, base=f"{API}/surfacewater")[0]
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["measDate"].str[:10])
        df["q_cfs"] = df["value"].astype(float)
        df["q_m3d"] = df["q_cfs"] * CFS_TO_M3D
        df["monitoring_location_id"] = f"DWR-{abbrev}"
        df["approval_status"] = df["flagA"]
        geom = gpd.points_from_xy([st["longitude"]] * len(df), [st["latitude"]] * len(df))
        keep = ["monitoring_location_id", "time", "q_cfs", "q_m3d", "approval_status"]
        return gpd.GeoDataFrame(df[keep], geometry=geom, crs=4326)

    return cached(raw_dir(aoi_name) / f"dwr_daily_q_{abbrev}_{start[:4]}_{end[:4]}.gpkg",
                  fetch, refresh)


# --- wells: structures, pumping records, permits -------------------------------

# Permit fields kept locally. Owner names and addresses are dropped on download.
PERMIT_FIELDS = ["receipt", "permit", "permitCurrentStatusDescr", "county", "waterDistrict",
                 "latitude", "longitude", "locationAccuracy", "permitCategoryDescr",
                 "dateWellCompleted", "dateWellPlugged", "associatedAquifers", "associatedUses",
                 "depthTotal", "topPerforatedCasing", "bottomPerforatedCasing", "pumpTestYield", "wdid",
                 "staticWaterLevel", "staticWaterLevelDate", "elevation"]
AF_TO_M3 = 1233.48184


def get_structures(aoi_name: str, districts, refresh: bool = False) -> gpd.GeoDataFrame:
    """Administrative structures (WDIDs: ditches, wells, pumps, outfalls, ...) with coordinates."""

    def fetch():
        rows = []
        for wd in districts:
            rows.extend(_get_all("structures", {"waterDistrict": wd}, page_size=50000, base=API))
        df = pd.DataFrame(rows)
        df = df[df.latdecdeg.notna()]
        keep = ["wdid", "structureName", "structureType", "waterSource", "ciuCode", "porStart",
                "porEnd", "associatedPermits", "waterDistrict", "streamMile", "latdecdeg", "longdecdeg"]
        df = df[keep].reset_index(drop=True)
        return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longdecdeg, df.latdecdeg), crs=4326)

    tag = "_".join(str(d) for d in districts)
    return cached(raw_dir(aoi_name) / f"dwr_structures_wd{tag}.gpkg", fetch, refresh)


def get_well_structures(aoi_name: str, districts, refresh: bool = False) -> gpd.GeoDataFrame:
    """Well structures (WDIDs) in the given water districts."""
    s = get_structures(aoi_name, districts, refresh)
    return s[s.structureType.isin(["WELL", "WELL FIELD"])].reset_index(drop=True)


def get_divrec_monthly(aoi_name: str, wdids, start: str, end: str, tag: str,
                       refresh: bool = False) -> pd.DataFrame:
    """Monthly diversion / release totals (m^3) per structure.

    Uses DWR's ``Total (Diversion)`` and ``Total (Release)`` water classes, which
    sum a structure's individual classes. Columns: ``wdid``, ``month`` (first
    day), ``kind`` (Diversion | Release), ``af``, ``m3``.
    """
    wdids = sorted(set(wdids))
    fmt = lambda d: pd.Timestamp(d).strftime("%m/%Y")

    def fetch():
        rows = []
        for w in wdids:
            rows.extend(_get_all("divrecmonth", {"wdid": w, "min-dataMeasDate": fmt(start),
                                                 "max-dataMeasDate": fmt(end)},
                                 base=f"{API}/structures/divrec"))
            time.sleep(0.15)
        df = pd.DataFrame(rows)
        cols = ["wdid", "month", "kind", "af", "m3"]
        if df.empty:
            return pd.DataFrame(columns=cols)
        df["kind"] = df.wcIdentifier.str.extract(r"Total \((\w+)\)")[0]
        df = df[df.kind.isin(["Diversion", "Release"]) & (df.measUnits == "ACFT")]
        df["month"] = pd.to_datetime(df.dataMeasDate.str[:7] + "-01")
        df = df.groupby(["wdid", "month", "kind"], as_index=False).dataValue.sum()
        df = df.rename(columns={"dataValue": "af"})
        df["m3"] = df.af * AF_TO_M3
        return df[cols]

    return cached(raw_dir(aoi_name) / f"dwr_divrec_month_{tag}_{start[:4]}_{end[:4]}.parquet",
                  fetch, refresh)


def get_well_pumping(aoi_name: str, wdids, start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Annual recorded pumping (m^3/yr) per well WDID and year.

    DWR reports each well's diversions under several water classes, which repeat
    the same water (summing them double counts), so this keeps the largest class
    per well and year.
    """
    wdids = sorted(set(wdids))

    def fetch():
        rows = []
        for w in wdids:
            rows.extend(_get_all("divrecyear", {"wdid": w, "min-dataMeasDate": start[:4],
                                                "max-dataMeasDate": end[:4]},
                                 base=f"{API}/structures/divrec"))
            time.sleep(0.15)
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(columns=["wdid", "year", "af", "m3"])
        df = df[df.measUnits == "ACFT"]
        df["year"] = df.dataMeasDate.astype(int)
        out = df.groupby(["wdid", "year"], as_index=False).dataValue.max().rename(columns={"dataValue": "af"})
        out["m3"] = out.af * AF_TO_M3
        return out

    return cached(raw_dir(aoi_name) / f"dwr_well_pumping_{start[:4]}_{end[:4]}.parquet", fetch, refresh)


def get_well_permits(aoi_name: str, counties, refresh: bool = False) -> gpd.GeoDataFrame:
    """Well permits in the given counties (location, use, status, yield, depth only)."""

    def fetch():
        frames = []
        for county in counties:
            rows = _get_all("wellpermit", {"county": county}, page_size=5000,
                            base=f"{API}/wellpermits")
            d = pd.DataFrame(rows)
            frames.append(d[[c for c in PERMIT_FIELDS if c in d]])
        df = pd.concat(frames, ignore_index=True).dropna(subset=["latitude"])
        return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs=4326)

    return cached(raw_dir(aoi_name) / "dwr_well_permits.gpkg", fetch, refresh)
