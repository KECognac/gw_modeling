"""Maps of the model domain on a web basemap (contextily)."""

from __future__ import annotations

import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import box


def cell_polygons(grid, rows, cols) -> gpd.GeoSeries:
    """Square polygons for model cells (model CRS)."""
    mg = grid.modelgrid
    h = grid.cell_size / 2.0
    x, y = mg.xcellcenters[rows, cols], mg.ycellcenters[rows, cols]
    return gpd.GeoSeries([box(a - h, b - h, a + h, b + h) for a, b in zip(x, y)], crs=mg.crs)


def _scalebar(ax, km: float = 10.0):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs, ys = x0 + 0.04 * (x1 - x0), y0 + 0.04 * (y1 - y0)
    ax.plot([xs, xs + km * 1000], [ys, ys], color="k", lw=3, solid_capstyle="butt")
    ax.text(xs + km * 500, ys + 0.012 * (y1 - y0), f"{km:g} km", ha="center", va="bottom", fontsize=9,
            bbox={"fc": "w", "ec": "none", "alpha": 0.7, "pad": 1})
    ax.annotate("N", xy=(x1 - 0.05 * (x1 - x0), y1 - 0.06 * (y1 - y0)),
                xytext=(x1 - 0.05 * (x1 - x0), y1 - 0.14 * (y1 - y0)), ha="center", fontsize=11,
                fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 1.5})


def domain_map(inp, data, ax=None, basemap: str | None = "Esri.WorldTopoMap", zoom: int | str = "auto",
               head_targets: bool = False, tile_cache: str | Path | None = None, figsize=(12, 12),
               gages=()):
    """Model domain and boundary conditions on a web basemap.

    Shows the watershed divide (no flow), the eastern-divide GHB, the Poudre
    (SFR/RIV: gaged and other reaches), stream drains, reservoirs, DWR diversions
    and returns, pumping wells and streamgages. Land-surface seepage drains cover
    every other active cell and are not drawn. ``basemap`` is an xyzservices name
    (e.g. ``"Esri.WorldImagery"``, ``"OpenTopoMap"``, ``"CartoDB.Positron"``) or None.
    Tiles are cached in ``tile_cache`` when given. Streamgages within 4 km of the
    river are drawn, plus any listed in ``gages`` (e.g. the config's flow gages).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    crs = inp.grid.modelgrid.crs
    huc = data.huc.to_crs(crs)
    huc.plot(ax=ax, facecolor="none", edgecolor="none")  # sets the extent
    xmin, ymin, xmax, ymax = huc.total_bounds
    pad = 0.04 * max(xmax - xmin, ymax - ymin)
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)

    if basemap:
        try:
            import contextily as ctx

            if tile_cache:
                Path(tile_cache).mkdir(parents=True, exist_ok=True)
                ctx.set_cache_dir(str(tile_cache))
            ctx.add_basemap(ax, crs=crs, source=ctx.providers.query_name(basemap), zoom=zoom,
                            attribution_size=7)
        except (ImportError, OSError, ValueError) as e:  # no contextily, offline, unknown basemap
            warnings.warn(f"basemap not drawn: {e}", stacklevel=2)

    handles = []
    act = inp.idomain[0] == 1
    # Shade the area outside the model so the domain stands out
    outside = gpd.GeoSeries([box(xmin - pad, ymin - pad, xmax + pad, ymax + pad)], crs=crs).difference(
        huc.union_all())
    outside.plot(ax=ax, color="w", alpha=0.45, zorder=1)
    huc.boundary.plot(ax=ax, color="k", lw=1.8, zorder=6)
    handles.append(Line2D([], [], color="k", lw=1.8, label="watershed divide (no flow)"))

    def cells(rows, cols, label, **kw):
        if len(rows):
            cell_polygons(inp.grid, np.asarray(rows, int), np.asarray(cols, int)).plot(ax=ax, zorder=3, **kw)
            handles.append(Patch(facecolor=kw.get("color", kw.get("facecolor")), edgecolor=kw.get("edgecolor", "none"),
                                 alpha=kw.get("alpha", 1.0), label=label))

    st = inp.drains[inp.drains.kind == "streams"]
    cells(st.row, st.col, f"streams (DRN, {len(st)} cells)", color="tab:cyan", alpha=0.65, lw=0)
    rs = inp.reservoirs
    cells(rs.row, rs.col, f"reservoirs (RIV, {len(rs)} cells)", color="tab:purple", alpha=0.75, lw=0)
    g = inp.ghb
    cells(g.row, g.col, f"eastern divide (GHB, {len(g)} cells)", facecolor="tab:red", edgecolor="darkred",
          alpha=0.6, lw=0.3)
    rv = inp.river.reset_index(drop=True)
    pkg = "SFR" if len(inp.river_inflow) else "RIV"
    for bname, color, label in (("gaged_reach", "navy", "Poudre, gaged reach"),
                                ("other_reach", "royalblue", "Poudre, other reach")):
        sel = rv.boundname == bname
        cells(rv.row[sel], rv.col[sel], f"{label} ({pkg}, {sel.sum()} cells)", color=color, lw=0)

    mg = inp.grid.modelgrid
    fl = inp.river_flows[inp.river_flows.reach >= 0] if len(inp.river_flows) else inp.river_flows
    for role, marker, color in (("diversion", "v", "darkorange"), ("return", "^", "forestgreen")):
        d = fl[fl.role == role]
        if len(d):
            r = rv.loc[d.reach.astype(int)]
            ax.plot(mg.xcellcenters[r.row, r.col], mg.ycellcenters[r.row, r.col], marker, color=color, ms=9,
                    mec="k", mew=0.7, ls="none", zorder=7)
            handles.append(Line2D([], [], marker=marker, color=color, mec="k", ls="none", ms=9,
                                  label=f"DWR {role}s ({len(d)})"))

    w = inp.wells
    for kind, marker, color, size in (("unmetered", "o", "gold", 3.5), ("metered", "s", "tab:blue", 6)):
        sel = (w.kind == kind).to_numpy()
        if sel.any():
            ax.plot(mg.xcellcenters[w.row[sel], w.col[sel]], mg.ycellcenters[w.row[sel], w.col[sel]], marker,
                    color=color, mec="k", mew=0.4, ms=size, ls="none", zorder=5)
            handles.append(Line2D([], [], marker=marker, color=color, mec="k", ls="none", ms=size,
                                  label=f"pumping wells, {kind} ({sel.sum()})"))

    if head_targets:
        lt = inp.heads_longterm
        ax.plot(lt.x, lt.y, ".", color="k", ms=2.5, zorder=4)
        handles.append(Line2D([], [], marker=".", color="k", ls="none", label=f"head targets ({len(lt)})"))

    # Streamgages on or near the modeled river (within 4 km of a river cell)
    gp = inp.gage_points.drop_duplicates("monitoring_location_id")
    rx, ry = mg.xcellcenters[rv.row, rv.col], mg.ycellcenters[rv.row, rv.col]
    near = [np.hypot(rx - p.x, ry - p.y).min() < 4000.0 or gid in set(gages)
            for p, gid in zip(gp.geometry, gp.monitoring_location_id)]
    inside = gp[np.array(near, bool)]
    ax.plot(inside.geometry.x, inside.geometry.y, "*", color="yellow", mec="k", ms=15, ls="none", zorder=8)
    for _, p in inside.iterrows():
        ax.annotate(p.monitoring_location_id, (p.geometry.x, p.geometry.y), xytext=(6, 6),
                    textcoords="offset points", fontsize=8, zorder=9,
                    bbox={"fc": "w", "ec": "none", "alpha": 0.75, "pad": 1})
    handles.append(Line2D([], [], marker="*", color="yellow", mec="k", ls="none", ms=13,
                          label="streamgages on the river"))

    _scalebar(ax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.92,
              title=f"Every other active cell ({int(act.sum()):,}) has a land-surface seepage drain",
              title_fontsize=7)
    return ax
