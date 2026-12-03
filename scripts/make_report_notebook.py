"""Write notebooks/20_lower_poudre_report.ipynb (the report source, without outputs).

The report text lives here so it can be edited as plain Python/Markdown. Render the
report with ``python scripts/build_report.py``; this script only regenerates the
notebook when the text changes.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# Lower Cache la Poudre River groundwater model

*A MODFLOW 6 model of the alluvial and upland aquifers between Fort Collins and Greeley,
Colorado: construction, calibration and results.*"""),

code("""import warnings
warnings.filterwarnings("ignore")
import logging, subprocess
logging.disable(logging.WARNING)
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import flopy
from IPython.display import Markdown, display

from gwmodel import load_settings
from gwmodel import calibration as cal
from gwmodel.config import load_yaml
from gwmodel.data.fetch import fetch_aoi_data
from gwmodel.models.aoi import (prepare_inputs, build_aoi, residual_stats,
                                simulated_heads_at, discharge_to_river)
from gwmodel.post.budget import budget_table, percent_discrepancy
from gwmodel.post.maps import domain_map

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9})
pd.set_option("display.precision", 2)
fmt = lambda v, d=0: f"{v:,.{d}f}"

s = load_settings()
cfg = load_yaml("aoi_lower_poudre.yaml")
name = cfg["name"]
data = fetch_aoi_data(cfg, verbose=False)
inp = prepare_inputs(cfg, data)
info = inp.info
mg = inp.grid.modelgrid
act = inp.idomain[0] == 1
huc = data.huc.to_crs(mg.crs)
cell_area = inp.grid.cell_size ** 2
gain = info["winter_gain_m3d"]

c_ss = cal.Calibration.load(s.model_ws(f"{name}/calib") / "calibrated")
c_tr = cal.Calibration.load(s.model_ws(f"{name}/calib_tr") / "calibrated")
inp_ss = cal.apply_calibration(inp, c_ss)
inp_tr = cal.apply_calibration(inp, c_tr)

def run(inputs, sub, transient=False, reuse=False):
    ws = s.model_ws(f"{name}/{sub}")
    mname = f"{name}_{'tr' if transient else 'ss'}"
    if not (reuse and (ws / f"{mname}.head.obs.csv").exists()):
        sim = build_aoi(cfg, inputs, ws, s.mf6, transient=transient)
        sim.write_simulation(silent=True)
        assert sim.run_simulation(silent=True)[0], f"MODFLOW failed in {ws}"
    return ws, mname

ws_u, n_ss = run(inp, "steady")
ws_c, _ = run(inp_ss, "calibrated_steady")
ws_tu, n_tr = run(inp, "transient", transient=True, reuse=True)
ws_tc, _ = run(inp_tr, "calibrated_tr_transient", transient=True, reuse=True)

head = lambda ws: flopy.utils.HeadFile(str(ws / f"{n_ss}.hds")).get_data()
h_u, h_c = head(ws_u), head(ws_c)
lt, pm = inp.heads_longterm.copy(), inp.heads_permits.copy()
stats = {}
for label, h in (("uncalibrated", h_u), ("calibrated", h_c)):
    lt[label] = simulated_heads_at(h, lt)
    pm[label] = simulated_heads_at(h, pm)
    stats[label] = {"lt": residual_stats(lt.head_median, lt[label]), "pm": residual_stats(pm.head_median, pm[label])}
q_u, q_c = discharge_to_river(ws_u, n_ss).iloc[-1], discharge_to_river(ws_c, n_ss).iloc[-1]
fit = {"uncalibrated": cal.transient_fit(cfg, inp, ws_tu, n_tr),
       "calibrated": cal.transient_fit(cfg, inp, ws_tc, n_tr)}
ps_ss = cal.parameter_summary(s.model_ws(f"{name}/calib"))
ps_tr = cal.parameter_summary(s.model_ws(f"{name}/calib_tr"))
lo, hi = cfg["calibration"]["observations"]["discharge_fraction"]

def show(ax, arr, title, **kw):
    im = ax.imshow(np.ma.masked_where(~act, arr), extent=mg.extent, **kw)
    huc.boundary.plot(ax=ax, color="k", lw=0.8)
    ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    return im"""),

md("## Summary"),
code("""ft = fit["calibrated"]; fu = fit["uncalibrated"]
r_tr = ft["discharge"].sim / ft["discharge"].gain
hd_rmse = lambda f: float(np.sqrt(((f["hdiff"].sim - f["hdiff"].value) ** 2).mean()))
display(Markdown(f\"\"\"
This report describes a two-layer MODFLOW 6 model of the Lower Cache la Poudre River
watershed (HUC-10 1019000710, about {fmt(act.sum() * cell_area / 1e6)} km²) in northern
Colorado. The model represents the Poudre's alluvial aquifer and the thinner upland
deposits that drain to it, on {fmt(act.sum())} active 250 m cells per layer. It is built
entirely from public data (USGS, Colorado DWR, NHDPlus, 3DEP, gridMET and NLCD) by a
scripted Python/FloPy workflow. It is calibrated with PEST++ against groundwater levels
and the winter streamflow gain of the river.

- **Heads.** Calibration cuts the head RMSE at {len(lt)} long-term monitoring-well targets
  from {stats['uncalibrated']['lt']['RMSE']:.1f} m to {stats['calibrated']['lt']['RMSE']:.2f} m
  (scaled RMSE {stats['calibrated']['lt']['scaled_RMSE_%']:.1f}% of the observed head
  range), with a mean error of {stats['calibrated']['lt']['ME']:+.1f} m. The
  {len(pm)} well-permit static levels fit with an RMSE of {stats['calibrated']['pm']['RMSE']:.1f} m
  and little bias ({stats['calibrated']['pm']['ME']:+.1f} m).
- **River discharge.** Steady groundwater discharge to the gaged reach rises from
  {100 * q_u / gain:.0f}% to {100 * q_c / gain:.0f}% of the observed winter gain between
  the Timnath and Greeley gages. The monthly (transient) calibration raises it to a median
  of {100 * r_tr.median():.0f}% of each winter month's gain.
- **Seasonal heads.** The transient calibration cuts the monthly head-change RMSE at the
  four wells measured since 2010 from {hd_rmse(fu):.2f} m to {hd_rmse(ft):.2f} m. It does
  this mostly through a better-connected streambed and a higher specific yield.
- **What is still missing.** The model doesn't reproduce a 2012–2013 drought low in one
  well, because unmetered pumping is the same every year. It also sits 3–5 m above the
  recent levels in the valley wells. Recharge and upland K still trade off against each
  other, and three parameters sit at their bounds in the transient calibration.
\"\"\"))"""),

md("""## 1. Study area

The Cache la Poudre River leaves the Front Range at Fort Collins and crosses about 50 km of
semi-arid plains before joining the South Platte River east of Greeley. The model domain is
the HUC-10 watershed *Coalbank Creek–Cache la Poudre River*, which spans that reach. Its
northern half is rolling upland drained by intermittent creeks. Its southern edge is the
Poudre valley, a 1–3 km wide belt of sand and gravel alluvium.

**Geology.** Unconsolidated deposits overlie low-permeability Cretaceous bedrock: the
Laramie Formation, Fox Hills Sandstone and Pierre Shale. The deposits are Holocene valley
alluvium along the river, and Pleistocene terrace gravel, eolian sand and silt on the
uplands. Well logs show the deposits are typically 8–18 m thick.

**Water use.** Irrigation dominates. A dense network of ditches diverts the river in summer,
and seepage from ditches and flooded fields is the main source of groundwater recharge.
Rainfall alone is about 350 mm/yr, less than potential evapotranspiration. Irrigation
wells, gravel pits and many small reservoirs complete the picture. In winter most
diversions stop, and the river gains water from the aquifer, from wastewater effluent and
from delayed irrigation returns."""),
code("""fig, ax = plt.subplots(figsize=(10, 10))
domain_map(inp, data, ax=ax, tile_cache=s.data_dir / "raw" / name / "tiles",
           gages=cfg["observations"]["gages"].values())
ax.set_title("Figure 1. Model domain and boundary conditions", loc="left", fontsize=10)
plt.show()"""),

md("""## 2. Data

All inputs are public and are downloaded by the workflow (`gwmodel.data.fetch`), then
cached locally.

| Data | Source | Used for |
|---|---|---|
| Watershed boundary (HUC-10 1019000710) | USGS Watershed Boundary Dataset | model domain |
| Elevation, 30 m (lidar-derived where available) | USGS 3DEP | model top, river and drain elevations, head datum |
| Streams, canals and water bodies | NHDPlus v2 | river, stream drains, reservoirs |
| Land cover, 2019 | NLCD | irrigated area |
| Daily precipitation and reference ET, 2010–2023 | gridMET | recharge and ET |
| Daily streamflow | USGS (Timnath, 06752280) and Colorado DWR (Greeley, CLAGRECO) | river inflow, winter-gain target, streamflow checks |
| Ditch diversions and return flows | Colorado DWR structures and diversion records | river diversions and returns (SFR) |
| Groundwater levels | USGS and Colorado DWR monitoring wells | head targets |
| Well permits and well-structure pumping records | Colorado DWR | pumping wells, layer-1 thickness, static-level head targets |

Owner names and addresses are removed from the permit data on download."""),
code("""years = pd.concat([data.usgs_gw.time.dt.year, data.dwr_levels.time.dt.year])
fig, ax = plt.subplots(figsize=(8, 2.8))
(years // 10 * 10).value_counts().sort_index().plot.bar(ax=ax, color="tab:purple")
ax.set_xlabel("decade"); ax.set_ylabel("water-level measurements")
ax.set_title("Figure 2. Groundwater-level measurements by decade (USGS + DWR, all wells)", loc="left", fontsize=10)
plt.show()"""),
md("""Most monitoring-well measurements are from a 1950s–70s survey era. Only four wells inside
the domain have repeated measurements in the 2010–2023 model period: two transducer
records near Windsor, one near Fort Collins and one semiannual well. Several DWR
monitoring wells are former USGS wells. The workflow merges them, so a well's records from
both agencies become one record. Driller-reported static water levels on DWR well permits
add hundreds of recent, if noisy, readings in the uplands, where monitoring wells are
sparse."""),

md("""## 3. Model construction

The model is built by `gwmodel.models.aoi` from the settings in
`config/aoi_lower_poudre.yaml`. Every number below comes from that file or from the data.

### 3.1 Code, grid and layers"""),
code("""mf6v = subprocess.run([str(s.mf6), "--version"], capture_output=True, text=True).stdout.strip().split("\\n")[0]
t1 = (inp.top - inp.botm[0])[act]
nrow, ncol = inp.grid.shape
grid = pd.DataFrame.from_dict({
    "Code": f"MODFLOW 6 ({mf6v.split(':')[-1].strip()}), built with FloPy {flopy.__version__}",
    "Formulation": "Newton-Raphson with under-relaxation (cells can dry and rewet smoothly)",
    "Projection": f"{cfg['aoi']['crs']} (NAD83 / UTM zone 13N), meters and days",
    "Cell size": f"{inp.grid.cell_size:.0f} m × {inp.grid.cell_size:.0f} m (uniform)",
    "Rows × columns": f"{nrow} × {ncol} ({nrow * inp.grid.cell_size / 1000:.1f} km × {ncol * inp.grid.cell_size / 1000:.2f} km)",
    "Active cells": f"{fmt(act.sum())} per layer ({fmt(act.sum() * cell_area / 1e6)} km²); inactive outside the watershed",
    "Layers": "2",
    "Model top": "mean 3DEP elevation in each cell",
    "Layer 1": f"unconsolidated deposits; thickness from well depths, median {np.median(t1):.1f} m (5th–95th percentile {np.percentile(t1, 5):.0f}–{np.percentile(t1, 95):.0f} m)",
    "Layer 2": f"bedrock, {cfg['grid']['layers']['thickness'][1]:.0f} m thick",
    "Cell type": "convertible (unconfined) in both layers",
}, orient="index", columns=["Setting"])
grid"""),
md("""**Layer-1 thickness from wells.** Along the Lower Poudre, wells completed in
unconsolidated deposits are usually drilled down to the shale bedrock, so their total
depth estimates the thickness of the deposits. The wells used are USGS wells with
alluvial or terrace aquifer codes, and DWR wells listed as alluvial. Thickness is
interpolated by inverse-distance weighting of log-thickness over the 8 nearest wells.
Beyond about 4 km from any well it blends toward the median well depth, and it is clipped
to 5–60 m. An early version used a flat 25 m layer, about twice the typical well depth.
Replacing it was the largest single improvement to the fit (section 4.2)."""),
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
plt.colorbar(show(axes[0], inp.top, "Land surface (m)", cmap="terrain", vmin=1380, vmax=1700), ax=axes[0], shrink=0.7)
plt.colorbar(show(axes[1], inp.top - inp.botm[0], "Layer-1 thickness (m)", cmap="cividis", vmin=5, vmax=25), ax=axes[1], shrink=0.7)
zone = np.where(inp.alluvium, 1.0, 0.0)
im = show(axes[2], zone, "Layer-1 zones", cmap=plt.matplotlib.colors.ListedColormap(["#e6d3a3", "#3b7dd8"]))
axes[2].legend(handles=[plt.matplotlib.patches.Patch(color="#3b7dd8", label=f"alluvium ({int((inp.alluvium & act).sum())} cells)"),
                        plt.matplotlib.patches.Patch(color="#e6d3a3", label="upland deposits")], loc="upper right", fontsize=8)
fig.suptitle("Figure 3. Model top, layer-1 thickness and hydraulic-property zones", x=0.01, ha="left", fontsize=10)
plt.show()"""),
code("""# West-east cross-section along the row through the middle of the river
rv = inp.river
r0 = int(np.median(rv.row))
cols = np.where(act[r0])[0]
x = mg.xcellcenters[r0, cols] / 1000
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.fill_between(x, inp.botm[0, r0, cols], inp.top[r0, cols], color="#e6d3a3", label="layer 1 (unconsolidated)")
ax.fill_between(x, inp.botm[1, r0, cols], inp.botm[0, r0, cols], color="0.75", label="layer 2 (bedrock)")
wt = np.where(h_c[0] > inp.botm[0], h_c[0], h_c[1])
ax.plot(x, wt[r0, cols], color="tab:blue", lw=1.5, label="calibrated water table")
ax.plot(x, inp.top[r0, cols], color="k", lw=0.8)
ax.set_xlabel("UTM easting (km)"); ax.set_ylabel("elevation (m)"); ax.legend(loc="upper right", fontsize=8)
ax.set_title(f"Figure 4. West–east cross-section along the Poudre valley (model row {r0 + 1}; vertical exaggeration about 50×)", loc="left", fontsize=10)
plt.show()"""),

md("### 3.2 Hydraulic properties"),
code("""p = cfg["properties"]
kk =lambda arr, m: float(np.median(arr[m]))
a1, u1 = act & inp.alluvium, act & ~inp.alluvium
props = pd.DataFrame({
    "Initial value": [p["k_alluvium"], p["k_upland"], p["k_bedrock"], p["anisotropy"], p["sy_alluvium"], p["sy_upland"], p["ss"]],
    "Steady calibration (median)": [kk(c_ss.k[0], a1), kk(c_ss.k[0], u1), kk(c_ss.k[1], act), kk(c_ss.k[0] / c_ss.k33[0], act), np.nan, np.nan, np.nan],
    "Transient calibration (median)": [kk(c_tr.k[0], a1), kk(c_tr.k[0], u1), kk(c_tr.k[1], act), kk(c_tr.k[0] / c_tr.k33[0], act),
                                       kk(inp_tr.sy[0], a1), kk(inp_tr.sy[0], u1), float(np.median(inp_tr.ss))],
    "Units": ["m/d", "m/d", "m/d", "–", "–", "–", "1/m"],
}, index=["Horizontal K, layer 1 alluvium", "Horizontal K, layer 1 uplands", "Horizontal K, layer 2 bedrock",
          "Anisotropy kh/kv", "Specific yield, alluvium", "Specific yield, uplands", "Specific storage"])
props.apply(lambda col: col.map(lambda v: v if isinstance(v, str) else ("–" if pd.isna(v) else (f"{v:.1e}" if abs(v) < 0.001 else f"{v:.3g}"))))"""),
md("""The **alluvium** is every cell less than 12 m above the nearest Poudre cell (height above
nearest drainage, from the model top). Everything else in layer 1 is **upland** deposits.
Layer-1 K is the zone value times a smooth multiplier field interpolated from 35 pilot
points about 5 km apart (section 4). Specific yield and storage apply only to the monthly
(transient) model."""),

md("""### 3.3 Boundary conditions

The watershed divide is a no-flow boundary, except on the flat eastern divide (see below).
Inside the domain, the boundary conditions are:"""),
code("""rvc, rsv, gh, w = inp.river, inp.reservoirs, inp.ghb, inp.wells
dr = inp.drains.kind.value_counts()
fl = inp.river_flows.role.value_counts() if len(inp.river_flows) else {}
bc = pd.DataFrame([
    ["Poudre River", "SFR (streamflow routing)", f"{len(rvc)} reaches",
     f"Flow enters at the Timnath gage and is routed downstream; {fl.get('diversion', 0)} DWR ditch diversions taken out and {fl.get('return', 0)} recorded returns added (monthly); ungaged inflow closes the gage balance; stage from Manning's equation (n = {cfg['streams']['river']['sfr']['mannings_n']}) over a streambed {cfg['streams']['river']['sfr']['depth_at_flight_m']} m below the NHDPlus/lidar water surface"],
    ["Tributary streams", "DRN", f"{dr.get('streams', 0)} cells", "NHDPlus streams; drain at the lowest DEM point in the cell minus 0.5 m, so they only receive groundwater"],
    ["Land surface", "DRN", f"{dr.get('surface_valley', 0) + dr.get('surface_upland', 0)} cells",
     "Drain at the model top in every other cell, so the water table cannot rise above ground (seeps, wet meadows); never below the nearest river stage, so gravel pits can't drain the river"],
    ["Reservoirs > 0.2 km²", "RIV", f"{len(rsv)} cells", f"Stage = water surface; bed K {cfg['streams']['reservoirs']['k_bed']} m/d (partly sealed by fine sediment)"],
    ["Eastern divide", "GHB (layer 1)", f"{len(gh)} cells", f"Head = land surface − {info['east_ghb_depth_to_water_m']:.1f} m (median depth to water in wells within 3 km), 1 km outside the domain; lets groundwater cross the flat divide in either direction"],
    ["Pumping", "WEL", f"{(w.kind == 'metered').sum()} metered + {(w.kind == 'unmetered').sum()} estimated wells",
     f"Metered: DWR annual diversion records ({fmt(info['pumping_metered_m3d'])} m³/d mean). Unmetered irrigation permits: yield × 10 full-capacity days per year ({fmt(info['pumping_unmetered_m3d'])} m³/d before calibration). May–September only in the monthly model"],
    ["Recharge", "RCH", "all active cells", "Precipitation (daily soil-water bucket) plus irrigation recharge on cropland and pasture (section 3.4)"],
    ["Evapotranspiration", "EVT", "all active cells", f"Maximum rate = gridMET reference ET; extinction depth {cfg['evt']['extinction_depth']} m"],
], columns=["Feature", "Package", "Extent", "How it is set"]).set_index("Feature")
bc.style.set_properties(**{"text-align": "left"})"""),

md("""### 3.4 Recharge and evapotranspiration

**Precipitation recharge** comes from a daily soil-water bucket driven by gridMET
precipitation and reference ET. The soil holds up to 100 mm of plant-available water,
actual ET is 0.8 × reference ET, and water drains below the root zone only when the
bucket overflows. In this climate that is rare, so precipitation recharge averages only a
few mm/yr.

**Irrigation recharge**, the deep percolation of applied water plus ditch seepage, is
200 mm/yr on NLCD cultivated land (pasture/hay and crops), spread over May–September.
Weighted by the irrigated fraction of each cell, that is about 100 mm/yr averaged over
the whole domain. Calibration multiplies total recharge by about 1.6–1.8."""),
code("""per = inp.tdis.period_start[1:]
tot = inp.recharge[1:][:, act].mean(axis=1) * 1000 * 365.25
pre = inp.recharge_precip[1:][:, act].mean(axis=1) * 1000 * 365.25
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 2]})
im = show(axes[0], inp.recharge[0] * 1000 * 365.25, "Mean recharge before calibration (mm/yr)", cmap="YlGnBu", vmin=0, vmax=250)
plt.colorbar(im, ax=axes[0], shrink=0.75)
ax = axes[1]
ax.bar(per, tot - pre, width=25, color="tab:green", label="irrigation")
ax.bar(per, pre, bottom=tot - pre, width=25, color="tab:blue", label="precipitation")
ax.set_ylabel("domain-mean rate (mm/yr)"); ax.legend(loc="upper left")
ax.set_title("Monthly recharge, domain mean (before calibration)", fontsize=10)
fig.suptitle("Figure 5. Recharge", x=0.01, ha="left", fontsize=10)
plt.show()"""),

md("""### 3.5 Time discretization and solver

The model runs in two modes:
- **Steady state:** one stress period at long-term mean stresses (2010–2023 averages of
  recharge, ET, pumping, river inflow and diversions).
- **Monthly (transient):** a one-day steady spin-up at mean stresses, followed by 168
  calendar months (January 2010 to December 2023), each with two time steps. A run takes
  about a minute.

The solver is MODFLOW 6's IMS with the *complex* preset: BiCGSTAB acceleration, a head
closure of 0.01 m and a flow-residual closure of 50 m³/d. Budget discrepancies are below
0.01%.

### 3.6 Observations"""),
code("""rc = inp.heads_recent
obs_tab = pd.DataFrame([
    ["Long-term heads", len(lt), "Median level at each USGS/DWR monitoring well, all years (mostly 1950s–70s); one target per well", f"σ = {cfg['calibration']['observations']['head_sigma_m']:.0f} m"],
    ["Permit static levels", len(pm), "Driller static water level on DWR well permits (mostly 2015–2025), median per cell; wells below the model bottom dropped", f"σ = {cfg['calibration']['observations']['permit_head_sigma_m']:.0f} m"],
    ["Monthly head changes", len(fit['calibrated']['hdiff']), f"{len(rc)} wells measured 2010–2023: monthly mean minus the well's mean (transient only)", f"σ = {cfg['calibration']['transient']['head_change_sigma_m']} m"],
    ["Winter river gain", "1 (steady) / " + str(len(fit['calibrated']['discharge'])) + " months (transient)",
     f"Groundwater discharge to the gaged reach must lie between {lo:.0%} and {hi:.0%} of the Timnath → Greeley gain in November–February ({fmt(gain)} m³/d long-term)", "inequality"],
    ["Reservoir seepage", 1, f"Net seepage no more than {cfg['calibration']['observations']['reservoir_seepage_max_m_per_yr']} m/yr over the reservoir area", "inequality"],
], columns=["Target group", "Count", "Definition", "Weight"]).set_index("Target group")
obs_tab"""),
md("""Observed heads are 3DEP land elevation minus measured depth to water, so the targets and
the model share one vertical datum. The winter gain is an **inequality**, not a single
value, because the gain between the gages also includes wastewater effluent, Boxelder
Creek and delayed ditch returns. Only part of it is groundwater."""),
code("""fig, ax = plt.subplots(figsize=(9, 8.5))
show(ax, inp.top, "", cmap="Greys", vmin=1300, vmax=1900, alpha=0.45)
ax.scatter(pm.x, pm.y, s=9, marker="^", color="tab:orange", edgecolor="k", lw=0.2, label=f"permit static levels ({len(pm)} cells)")
ax.scatter(lt.x, lt.y, s=9, color="tab:blue", edgecolor="k", lw=0.2, label=f"long-term monitoring wells ({len(lt)})")
ax.scatter(rc.x, rc.y, s=90, marker="*", color="yellow", edgecolor="k", lw=0.6, label=f"wells measured 2010–2023 ({len(rc)})", zorder=5)
ax.plot(mg.xcellcenters[inp.river.row, inp.river.col], mg.ycellcenters[inp.river.row, inp.river.col], ".", color="navy", ms=2)
ax.legend(loc="upper right", fontsize=8)
ax.set_title("Figure 6. Head targets", loc="left", fontsize=10)
plt.show()"""),

md("""## 4. Calibration

### 4.1 Method

The model is history-matched with **PEST++** (`pestpp-ies`, the iterative ensemble
smoother), set up through **pyemu**. IES updates an ensemble of 48 parameter sets drawn
from the prior. Each iteration costs one model run per ensemble member, however many
parameters there are. The result is a posterior ensemble. Its `base` member, started
from the prior mean, is the calibrated model. Each calibration ran four iterations on 10
parallel workers: about 5 minutes for the steady model and about an hour for the monthly
model.

Every parameter multiplies a value from section 3, so 1 means unchanged. The exception is
the GHB head offset, which is added in meters. Bounds are wide (usually 0.1–10×), and
physical limits on the final K and Sy are enforced.

| Parameter group | Multiplies |
|---|---|
| Layer-1 K zones (2) and 35 pilot points (range 10 km) | layer-1 K |
| Bedrock K, vertical K | layer-2 K; kv in both layers |
| Recharge | total recharge |
| Streambed and reservoir-bed conductance | SFR streambed K; reservoir RIV conductance |
| GHB conductance and head offset | eastern-divide GHB |
| Unmetered pumping | estimated pumping (metered pumping is fixed) |
| Specific yield (2 zones), specific storage | storage, monthly model only |

### 4.2 Model development through calibration

The steady calibration was rerun after each structural change, and pinned parameters or
implausible water budgets pointed to the next fix:

| Change | Head RMSE | Discharge, % of winter gain | Parameters at a bound |
|---|---|---|---|
| First model: no-flow divide, simple river stage, flat 25 m layer 1 | 4.82 m | 54% | bedrock K, vertical K, streambed |
| + GHB on the flat eastern divide | 4.73 m | 49% | bedrock K, streambed |
| + river stage from NHDPlus/lidar, skipping gravel pits | 4.50 m | 48% | bedrock K |
| + layer-1 thickness from well depths | 3.68 m | 60% | bedrock K, upland K |
| + realistic prior upland K (5 m/d) | 3.58 m | 74% | bedrock K |
| + pumping, metered and estimated | 3.62 m | 56% | bedrock K |
| + reservoir seepage limit (2 m/yr) | 3.64 m | 55% | none |
| + Poudre as SFR with DWR diversions and returns | 3.64 m | 55% | none |
| + land-surface drains kept above the river stage | 3.65 m | 51% | upland K |
| + river inflow and gain from the Timnath gage | 3.65 m | 49% | upland K |
| + merged USGS/DWR records, permit static levels (current) | 3.67 m | 48% | none |

Three findings shaped the model:
- **River stage and layer-1 thickness mattered most.** Gravel pits had dragged a
  running-minimum stage up to 19 m below the channel. A flat 25 m layer 1 doubled the
  real thickness of the deposits.
- **Gravel pits drained the river.** Before the drains were kept above the river stage,
  pit cells below the river took about 300,000 m³/d of river water through the aquifer.
- **The reservoir limit freed bedrock K.** Without it, the calibration traded recharge for
  reservoir seepage (about 5 m/yr).

### 4.3 Objective function"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(14, 4), constrained_layout=True)
for ax, sub, title in ((axes[0], "calib", "Steady calibration"), (axes[1], "calib_tr", "Transient calibration")):
    g = pd.read_csv(s.model_ws(f"{name}/{sub}") / "master" / "calib.phi.group.csv")
    cols = [c for c in g.columns if c not in ("iteration", "total_runs", "obs_realization", "par_realization", "realization")]
    m = g.groupby("iteration")[cols].mean()
    m = m.loc[:, m.max() > 1]
    colors = {"head": "tab:blue", "head_permit": "tab:orange", "hdiff": "tab:purple", "greater_q": "tab:green",
              "greater_qm": "tab:green", "less_q": "tab:olive", "less_qm": "tab:olive", "less_res": "tab:red"}
    ax.stackplot(m.index, m.T.values, labels=m.columns, alpha=0.85, colors=[colors.get(c, "0.5") for c in m.columns])
    ax.set_xticks(m.index); ax.set_xlabel("IES iteration"); ax.set_ylabel("ensemble-mean phi"); ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
fig.suptitle("Figure 7. Objective function (weighted squared residuals) by target group", x=0.01, ha="left", fontsize=10)
plt.show()"""),
md("""Both calibrations reduce phi steeply in the first iteration and level off by the fourth.
The steady calibration ends at about 970: about 690 from the monitoring heads and about
275 from the permit heads. That is close to the permit group's expected value (302
targets), but well above the monitoring group's (462). The remaining misfit is mostly
model structure, not measurement noise. In the transient calibration, the monthly
head-change and winter-discharge groups fall by about three-quarters, while the
long-term head phi falls to about what the steady calibration reached.

### 4.4 Calibrated parameters"""),
code("""cmp = pd.DataFrame({"lower": ps_tr["lower"], "upper": ps_tr["upper"],
                    "steady": ps_ss["base"], "transient": ps_tr["base"],
                    "transient p10–p90": ps_tr["post_p10"].map("{:.2f}".format) + "–" + ps_tr["post_p90"].map("{:.2f}".format),
                    "at bound (transient)": ps_tr["at_bound"].map({True: "yes", False: ""})}).loc[ps_tr.index]
cmp.index.name = "multiplier"
cmp.style.format(precision=2, na_rep="–")"""),
md("""Read the table as multipliers on the initial values (section 3.2). The main points:
- **Recharge rises about 60–80%.** That puts irrigation recharge at about 330–350 mm/yr
  on cropland, the high end for flood irrigation with ditch losses.
- **Upland K rises about 9×.** After the pilot points, the median upland K is about
  27–30 m/d (table in section 3.2). Upland K and recharge trade off: more water needs
  more transmissivity to carry it, and neither the steady nor the monthly heads separate
  them.
- **Alluvium K rises about 4×.** The median is about 70–80 m/d after the pilot points,
  which lower K in parts of the valley. That is plausible for valley gravel.
- **The monthly data change the river connection.** Streambed K, unconstrained by
  steady heads, rises about 10× in the transient calibration. Alluvium specific yield
  is about 0.30. Together they damp the seasonal head swing near the river.
- **Three parameters pin in the transient calibration:** bedrock K (lower bound), vertical
  K (upper) and upland specific yield (upper, 0.2). The monthly data ask for structure
  the current parameters can't supply.
- **The posterior ranges (p10–p90) are narrow.** Ensemble smoothers under-report
  uncertainty when structural error dominates, so treat them as a lower bound."""),
code("""fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
kw = dict(cmap="viridis", norm=plt.matplotlib.colors.LogNorm(0.5, 500))
plt.colorbar(show(axes[0], inp.k[0], "Layer-1 K, initial (m/d)", **kw), ax=axes[0], shrink=0.7)
plt.colorbar(show(axes[1], c_ss.k[0], "Layer-1 K, steady calibration (m/d)", **kw), ax=axes[1], shrink=0.7)
plt.colorbar(show(axes[2], c_tr.k[0], "Layer-1 K, transient calibration (m/d)", **kw), ax=axes[2], shrink=0.7)
fig.suptitle("Figure 8. Layer-1 hydraulic conductivity", x=0.01, ha="left", fontsize=10)
plt.show()"""),

md("""## 5. Results

Unless stated otherwise, results are from the **steady-state calibrated model** (long-term
mean conditions). The monthly results (section 5.4) use the transient calibration.

### 5.1 Water table"""),
code("""dry1 = h_c[0] <= inp.botm[0]
wt = np.where(dry1, h_c[1], h_c[0])
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
im = show(axes[0], wt, "Simulated water table (m)", cmap="viridis")
cs = axes[0].contour(mg.xcellcenters, mg.ycellcenters, np.ma.masked_where(~act, wt), levels=np.arange(1380, 1800, 20), colors="w", linewidths=0.6)
axes[0].clabel(cs, fmt="%d", fontsize=7); plt.colorbar(im, ax=axes[0], shrink=0.7)
plt.colorbar(show(axes[1], inp.top - wt, "Depth to water (m)", cmap="YlOrBr_r", vmin=0, vmax=40), ax=axes[1], shrink=0.7)
fig.suptitle("Figure 9. Calibrated steady-state water table", x=0.01, ha="left", fontsize=10)
plt.show()
display(Markdown(f"Layer 1 is dry in {int((act & dry1).sum()):,} of {act.sum():,} cells ({100 * (act & dry1).sum() / act.sum():.0f}%), "
                 "mostly in the northern uplands, where the water table lies in the bedrock."))"""),
md("""Groundwater flows from the northern and western uplands toward the Poudre, and down the
valley to the east. The water table is within a few meters of the surface along the
river and in irrigated bottomland. It is mostly 5–15 m deep beneath the uplands, and
deeper (20–40 m) under ridges and at the western edge near the foothills.

### 5.2 Fit to heads"""),
code("""st = pd.DataFrame({
    ("Monitoring wells (long-term)", "initial"): stats["uncalibrated"]["lt"], ("Monitoring wells (long-term)", "calibrated"): stats["calibrated"]["lt"],
    ("Permit static levels", "initial"): stats["uncalibrated"]["pm"], ("Permit static levels", "calibrated"): stats["calibrated"]["pm"]})
st.index = ["targets", "mean error (m)", "mean absolute error (m)", "RMSE (m)", "scaled RMSE (% of head range)"]
st.style.format(precision=2).format(precision=0, subset=pd.IndexSlice[["targets"], :])"""),
code("""fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
ax.scatter(pm.head_median, pm.calibrated, s=10, alpha=0.6, color="tab:orange", label="permit static levels")
ax.scatter(lt.head_median, lt.calibrated, s=10, alpha=0.7, color="tab:blue", label="monitoring wells")
lims = [min(lt.head_median.min(), pm.head_median.min()) - 5, max(lt.head_median.max(), pm.head_median.max()) + 5]
ax.plot(lims, lims, "k-", lw=0.8); ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
ax.set_xlabel("observed head (m)"); ax.set_ylabel("simulated head (m)"); ax.legend()
ax = axes[1]
show(ax, inp.top, "Residuals, simulated − observed (m)", cmap="Greys", vmin=1300, vmax=1900, alpha=0.45)
ax.scatter(pm.x, pm.y, c=pm.calibrated - pm.head_median, cmap="RdBu_r", vmin=-15, vmax=15, s=12, marker="^", edgecolor="k", lw=0.2)
sc = ax.scatter(lt.x, lt.y, c=lt.calibrated - lt.head_median, cmap="RdBu_r", vmin=-15, vmax=15, s=14, edgecolor="k", lw=0.3)
plt.colorbar(sc, ax=ax, shrink=0.7, label="residual (m); circles = monitoring wells, triangles = permits")
fig.suptitle("Figure 10. Calibrated steady-state heads against observations", x=0.01, ha="left", fontsize=10)
plt.show()"""),
md("""Simulated heads follow the observed range (about 1,400–1,650 m) closely, and the residuals
are a few meters compared with about 250 m of relief. Some residual clusters remain:
- **The western end, near Fort Collins: simulated too low.** This points to recharge from
  canals and reservoirs that the model doesn't represent, or underflow from the foothills.
- **Deep northern-upland permit wells: simulated too high,** where the water table is in
  the bedrock.

The long-term targets mostly date from the 1950s–70s, so part of the misfit is water-level
change since then.

### 5.3 Water budget and river exchange"""),
code("""bt = budget_table(ws_c / f"{n_ss}.lst")
drn = pd.read_csv(ws_c / f"{n_ss}.drn.obs.csv").iloc[-1]
rows = {
    "Recharge (precipitation + irrigation)": bt.loc["RCHA", "net"],
    "Reservoir seepage (RIV)": bt.loc["RIV", "net"],
    "Eastern divide (GHB), net": bt.loc["GHB", "net"],
    "Poudre River (SFR), net": bt.loc["SFR", "net"],
    "Valley seeps and drainage (land-surface DRN, valley)": drn["SURFACE_VALLEY_Q"],
    "Upland seeps (land-surface DRN, uplands)": drn["SURFACE_UPLAND_Q"],
    "Tributary streams (DRN)": drn["STREAMS_Q"],
    "Evapotranspiration": bt.loc["EVTA", "net"],
    "Pumping, metered": bt.loc["WEL", "net"],
    "Pumping, estimated (unmetered)": bt.loc["WEL2", "net"],
}
b = pd.Series(rows, name="net, m³/d (+ into the aquifer)").to_frame()
b["% of recharge"] = 100 * b.iloc[:, 0] / bt.loc["RCHA", "net"]
b.style.format({b.columns[0]: "{:,.0f}", "% of recharge": "{:.0f}"}, na_rep="")"""),
code("""seep = pd.read_csv(ws_c / f"{n_ss}.res.obs.csv")["RESERVOIRS_Q"].iloc[-1]
sfr = -pd.read_csv(ws_c / f"{n_ss}.sfr.obs.csv")["GAGED_REACH_Q"].iloc[-1]
display(Markdown(f\"\"\"
**Recharge** ({fmt(bt.loc['RCHA', 'net'])} m³/d) is the dominant inflow. **Reservoir
seepage** adds {fmt(seep)} m³/d, or {seep / inp.reservoirs.area.sum() * 365.25:.1f} m/yr over the reservoir area,
at its calibration limit. Most water leaves through evapotranspiration where the water
table is shallow, and through the tributary streams, which drain the uplands. The rest
goes to the valley seeps and the river. The budget discrepancy is
{percent_discrepancy(ws_c / f"{n_ss}.lst"):.3f}%.

**Groundwater discharge to the gaged reach** (river plus valley seeps) is {fmt(q_c)} m³/d,
or {100 * q_c / gain:.0f}% of the long-term winter gain of {fmt(gain)} m³/d. Of that, the
river gains {fmt(sfr)} m³/d directly. The target range is {lo:.0%}–{hi:.0%}, so the steady
model sits a little below it. Pumping removes {fmt(-bt.loc['WEL', 'net'] - bt.loc['WEL2', 'net'])} m³/d,
much of which would otherwise reach the river.
\"\"\"))"""),

md("""### 5.4 Monthly (transient) behaviour

The transient calibration fits the monthly model's seasonal head changes and winter
discharge, while keeping its steady spin-up close to the long-term targets."""),
code("""rows = {}
for label, f in fit.items():
    r = f["discharge"].sim / f["discharge"].gain
    rows[label] = {"spin-up head RMSE (m)": f["spinup"]["RMSE"], "spin-up mean error (m)": f["spinup"]["ME"],
                   "monthly head-change RMSE (m)": hd_rmse(f),
                   "winter discharge, median % of month's gain": 100 * r.median(),
                   f"winter months below {lo:.0%} of gain": int((r < lo).sum()),
                   f"winter months above {hi:.0%} of gain": int((r > hi).sum())}
t = pd.DataFrame(rows).rename(columns={"uncalibrated": "initial", "calibrated": "transient calibration"})
t.style.format(precision=2).format(precision=0, subset=pd.IndexSlice[[i for i in t.index if "months" in i or "%" in i], :])"""),
code("""rcw = inp.heads_recent.set_index("obsname")
fig, axes = plt.subplots(len(rcw), 1, figsize=(13, 2.4 * len(rcw)), sharex=True, constrained_layout=True)
for ax, (on, w) in zip(axes, rcw.iterrows()):
    for label, color, ls in (("uncalibrated", "tab:orange", "--"), ("calibrated", "tab:red", "-")):
        d = fit[label]["hdiff"].query("obsname == @on")
        tt = pd.to_datetime(d.month, format="%Y%m")
        if label == "uncalibrated":
            ax.plot(tt, d.value, "o", ms=3.5, color="k", label="observed")
        ax.plot(tt, d.sim, ls, color=color, lw=1.1, marker=".", ms=3, label="initial" if label == "uncalibrated" else "transient calibration")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_title(f"{w.site_id} ({w['name'].strip()})", loc="left", fontsize=9); ax.set_ylabel("change (m)")
axes[0].legend(loc="upper right", ncol=3, fontsize=8)
fig.suptitle("Figure 11. Monthly head change at the wells measured 2010–2023 (monthly mean minus the well's mean)", x=0.01, ha="left", fontsize=10)
plt.show()"""),
code("""h = pd.read_csv(ws_tc / f"{n_tr}.head.obs.csv"); h.columns = [c.upper() for c in h.columns]
h = h[h.TIME > inp.tdis.spinup_length + 0.5]
off = {f"{w.site_id}": h[on.upper()].mean() - inp.head_obs_recent.query("site_id == @w.site_id").head_m.mean() for on, w in rcw.iterrows()}
display(Markdown(
"Mean simulated minus observed head over 2010–2023 at these wells: "
+ "; ".join(f"{k} {v:+.1f} m" for k, v in off.items())
+ ". Only the monthly *changes* at these wells were calibration targets, not their levels."))"""),
md("""The transient calibration's clearest gain is at **DWR-1244**, near Fort Collins. The
initial model swung about ±1.5 m out of phase there, against an observed ±0.2 m. The
calibrated model swings about ±0.3 m.
- **NAWQA 15 and its replacement 15R, near Windsor:** fit well before and after
  calibration.
- **SB00606517BBC, read each March and October:** not fit. The observed record has a
  deep low in the 2012–2013 drought and recovery by 2015, and March levels mostly above
  October levels. Both point to pumping that rises in dry years, which the model's
  constant unmetered pumping can't show.
- **Absolute levels:** all four wells are simulated 3–5 m too high over 2010–2023."""),
code("""q = fit["calibrated"]["discharge"]; tt = pd.to_datetime(q.index, format="%Y%m")
fig, ax = plt.subplots(figsize=(13, 3.8))
ax.vlines(tt, lo * q.gain / 86400, hi * q.gain / 86400, color="tab:green", lw=5, alpha=0.35, label=f"target ({lo:.0%}–{hi:.0%} of the month's observed gain)")
ax.plot(tt, fit["uncalibrated"]["discharge"].sim / 86400, "o", ms=4, mfc="none", color="tab:orange", label="initial")
ax.plot(tt, q.sim / 86400, "o", ms=4, color="navy", label="transient calibration")
ax.set_ylabel("m³/s"); ax.legend(loc="upper left", fontsize=8)
ax.set_title("Figure 12. Groundwater discharge to the gaged reach in winter months", loc="left", fontsize=10)
plt.show()"""),
md("""Simulated winter discharge is steady from year to year, at about 1.6–2.4 m³/s. The
observed gain rises well above that in the wet years 2011–2016. The extra water is
probably delayed irrigation return flow and reservoir releases, which the model
doesn't route as groundwater."""),
code("""sfo = pd.read_csv(ws_tc / f"{n_tr}.sfr.obs.csv")
sfo.index = inp.tdis.to_dates(sfo.pop("time"))
sfo = sfo[sfo.index >= inp.tdis.period_start[1]]
obs_q = data.streamflow.pivot_table(index="time", columns="monitoring_location_id", values="q_m3d")
fig, axes = plt.subplots(2, 1, figsize=(13, 5.8), sharex=True, constrained_layout=True)
for ax, gid, lbl in zip(axes, ("USGS-06752280", "DWR-CLAGRECO"), ("Timnath (upstream)", "Greeley (downstream)")):
    col = "FLOW_" + gid.replace("-", "_").upper()
    if col not in sfo or gid not in obs_q:
        continue
    o = obs_q[gid].resample("MS").mean() / 86400
    m = (-sfo[col]).resample("MS").mean() / 86400
    ax.plot(o.index, o, color="k", lw=1, label="observed")
    ax.plot(m.index, m, color="tab:red", lw=1, label="simulated")
    ax.set_yscale("log"); ax.set_ylabel("m³/s"); ax.set_title(f"{lbl}, {gid}", loc="left", fontsize=9)
axes[0].legend(loc="upper right")
fig.suptitle("Figure 13. Monthly mean Poudre streamflow, transient calibration", x=0.01, ha="left", fontsize=10)
plt.show()"""),
md("""Routed streamflow follows the snowmelt peaks and the irrigation-season lows at both
gages. Flows at the Timnath gage are close by construction, because it is the inflow.
At Greeley, simulated flow runs somewhat high in winter. The ungaged inflow that closes
the gage balance already contains groundwater discharge, which the model then adds again
through the river–aquifer exchange.

## 6. Limitations and next steps

The model reproduces the regional water table, the sense and approximate size of
groundwater discharge to the Poudre, and the seasonal head swings near the river. It
is suited to regional water-budget and scenario questions. It is not suited to
predictions at individual wells. Its main limitations, in rough order of importance:

1. **Pumping doesn't vary from year to year.** Unmetered irrigation pumping is an estimate
   (yield × 10 days per year), the same every year. Scaling it by each season's
   irrigation demand would let dry years such as 2012 pump harder.
2. **Recent absolute heads are not targets.** The four recent wells are simulated 3–5 m
   too high. Their 2010–2023 means are better measured than the 1950s–70s medians, and
   should be targets with a small error.
3. **Recharge and upland K trade off.** Independent recharge estimates, from lysimeters
   or water-balance studies of Poudre-valley flood irrigation, would break the tie.
4. **The bedrock is one uniform layer.** Bedrock K and vertical K pin in the transient
   calibration. Zoning layer 2 (Laramie/Fox Hills vs Pierre Shale) is the obvious
   refinement.
5. **The winter-gain target is noisy.** Wet-year gains include return flows. A bound on
   dry winters, or on the multi-year median, would test discharge more cleanly.
6. **Reservoirs are always full.** Reservoir stage and seepage are fixed. DWR storage
   records would make them seasonal and replace the assumed seepage limit.

## Appendix: reproducing this report

The workflow is in the [`gw_modeling`](https://github.com/KECognac/gw_modeling) repository.
From the repository root, with the `gw_modeling` conda environment:

```bash
python scripts/build_aoi.py config/aoi_lower_poudre.yaml          # download data, build and run the model
python scripts/calibrate_aoi.py config/aoi_lower_poudre.yaml      # steady calibration (~5 min)
python scripts/calibrate_aoi.py config/aoi_lower_poudre.yaml --calibrate transient   # monthly (~1 h)
python scripts/build_report.py                                    # this report -> reports/
```

Notebooks 10–13 in `notebooks/` walk through each step in more detail."""),
code("""display(Markdown(f"*Rendered {pd.Timestamp.now():%Y-%m-%d %H:%M} from `notebooks/20_lower_poudre_report.ipynb`.*"))"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "gw_modeling", "display_name": "gw_modeling", "language": "python"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "20_lower_poudre_report.ipynb"
nbf.write(nb, out)
print(f"wrote {out}")
