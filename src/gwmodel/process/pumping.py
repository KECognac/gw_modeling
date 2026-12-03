"""Groundwater pumping from Colorado DWR records and well permits.

Two kinds of wells:
- **metered**: well structures (WDIDs) with annual diversion records;
- **unmetered**: constructed, unplugged irrigation-well permits that are not tied
  to a metered WDID. Their pumping is an estimate (yield x full-capacity days)
  that calibration can scale.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

GPM_TO_M3D = 0.00378541 * 1440.0
FT_TO_M = 0.3048


def well_table(structures: gpd.GeoDataFrame, pumping: pd.DataFrame, permits: gpd.GeoDataFrame,
               cfg: dict, years) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wells and their annual pumping.

    Returns ``(wells, annual)``: one row per well (``id``, ``kind``, ``x``, ``y``,
    ``depth_m``) and a (year x well id) table of pumping in m^3/yr. Metered
    wells pump 0 in years without a record.
    """
    years = list(years)
    rec = pumping[pumping.wdid.isin(structures.wdid)]
    met = structures[structures.wdid.isin(rec.wdid)].drop_duplicates("wdid")
    wells = pd.DataFrame({"id": "wdid" + met.wdid.astype(str), "kind": "metered",
                          "x": met.geometry.x, "y": met.geometry.y, "depth_m": np.nan})
    annual = (rec.assign(id="wdid" + rec.wdid.astype(str))
              .pivot_table(index="year", columns="id", values="m3", aggfunc="sum")
              .reindex(index=years, columns=wells.id).fillna(0.0))

    u = cfg.get("unmetered", {})
    if u.get("enabled"):
        p = permits.copy()
        uses = p.associatedUses.fillna("").str.contains("Irrigation", case=False)
        ok = (uses & (p.permitCurrentStatusDescr == "Well Constructed") & p.dateWellPlugged.isna()
              & ~p.permitCategoryDescr.isin(u.get("exclude_categories", []))
              & ~p.wdid.fillna("").str.strip().isin(set(met.wdid)))
        y = pd.to_numeric(p.pumpTestYield, errors="coerce")
        ok &= y.isna() | (y >= u.get("min_yield_gpm", 50))
        p, y = p[ok], y[ok].fillna(u.get("default_yield_gpm", 350))
        vol = y * GPM_TO_M3D * u.get("full_capacity_days", 10)          # m^3/yr
        uw = pd.DataFrame({"id": "permit" + p.receipt.astype(str).str.strip(), "kind": "unmetered",
                           "x": p.geometry.x, "y": p.geometry.y,
                           "depth_m": pd.to_numeric(p.depthTotal, errors="coerce") * FT_TO_M})
        uw = uw.drop_duplicates("id")
        ua = pd.DataFrame(np.tile(vol.loc[uw.index].to_numpy(), (len(years), 1)),
                          index=years, columns=uw.id)
        wells = pd.concat([wells, uw], ignore_index=True)
        annual = pd.concat([annual, ua], axis=1)
    return wells.reset_index(drop=True), annual


def period_rates(annual: pd.DataFrame, period_start, months) -> np.ndarray:
    """Pumping rate (m^3/d, positive = extraction) per stress period and well.

    ``period_start[0] is None`` (or the first period) is the steady spin-up: the
    mean annual volume / 365.25. Monthly periods get each year's volume spread
    evenly over the days of the pumping ``months``.
    """
    months = list(months)
    out = np.zeros((len(period_start), annual.shape[1]))
    out[0] = annual.mean(axis=0).to_numpy() / 365.25
    for k, t in enumerate(period_start[1:], start=1):
        t = pd.Timestamp(t)
        if t.month not in months or t.year not in annual.index:
            continue
        season_days = sum(pd.Timestamp(t.year, m, 1).days_in_month for m in months)
        out[k] = annual.loc[t.year].to_numpy() / season_days
    return out
