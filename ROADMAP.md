# gw_modeling — Development Roadmap

A staged plan for building a reproducible MODFLOW 6 / FloPy workflow, moving from
a known example → a synthetic model → a real-world area of interest (AOI) driven by
public data (USGS NWIS, 3DEP elevation, NHD hydrography, gridMET climate).

Each phase produces a working, runnable model before the next phase begins, and
later phases reuse the code written in earlier ones.

---

## Proposed repository layout

```
gw_modeling/
├── README.md
├── ROADMAP.md
├── environment.yml              # conda env (flopy, geospatial, data clients)
├── .gitignore                   # ignore data/, models/, *.hds, *.cbc, etc.
├── config/
│   ├── settings.yaml            # path to mf6 exe, cache dirs
│   ├── synthetic.yaml           # parameters for Phase 2 model
│   └── aoi_<name>.yaml          # one file per real-world model
├── src/gwmodel/                 # installable package (pip install -e .)
│   ├── config.py                # load YAML, locate mf6 executable
│   ├── build/
│   │   ├── simulation.py        # TDIS, IMS, GWF skeleton
│   │   ├── grid.py              # DIS / DISV construction, modelgrid helpers
│   │   └── packages.py          # NPF, STO, IC, OC, CHD, GHB, RIV, DRN, SFR, RCH, EVT, WEL
│   ├── data/                    # download + cache + clean (no modeling logic)
│   │   ├── aoi.py               # AOI from HUC or shapefile, CRS handling
│   │   ├── dem.py               # 3DEP elevation
│   │   ├── hydrography.py       # NHDPlus flowlines, waterbodies
│   │   ├── nwis.py              # USGS streamflow + groundwater levels
│   │   └── gridmet.py           # precip, PET, temperature
│   ├── process/                 # data → model inputs
│   │   ├── intersect.py         # GridIntersect wrappers (raster/vector → cells)
│   │   ├── recharge.py          # gridMET → recharge rates per stress period
│   │   ├── baseflow.py          # hydrograph separation for flux targets
│   │   └── targets.py           # head/flow observation targets
│   └── post/
│       ├── heads.py             # maps, cross sections, hydrographs
│       ├── budget.py            # list file / cbc / zone budgets
│       └── compare.py           # simulated vs observed, residual stats
├── scripts/                     # thin CLI entry points (one per phase/model)
├── notebooks/                   # exploration + teaching notebooks
│   ├── 00_run_release_example.ipynb
│   ├── 01_synthetic_steady.ipynb
│   ├── 02_synthetic_transient.ipynb
│   └── 10_aoi_<name>.ipynb
├── tests/                       # pytest: mass balance, analytical comparisons
├── data/                        # (gitignored) raw/ and processed/ caches
└── models/                      # (gitignored) generated MF6 input/output
```

Guiding principles:
- **Config-driven**: a model is defined by a YAML file; code is generic.
- **Separate download / process / build / post**: downloads are cached so models
  rebuild offline and fast.
- **Notebooks explore, the package does the work**: once a notebook cell is
  useful, move it into `src/gwmodel/` and call it from the notebook.
- **Every model has a sanity test** (converges, budget error < 1%, matches an
  analytical or reference solution where one exists).

---

## Phase 0 — Environment and toolchain

1. **Clear the macOS quarantine flag on MODFLOW.** The binaries in
   `/Applications/mf6.8.2_macarm/bin` were downloaded via Chrome and carry
   `com.apple.quarantine`, so macOS currently kills `mf6` on launch:
   ```bash
   xattr -dr com.apple.quarantine /Applications/mf6.8.2_macarm
   ```
   Then confirm with `/Applications/mf6.8.2_macarm/bin/mf6 --version`.
2. **Create a conda environment** (`environment.yml`), roughly:
   - Modeling: `flopy`, `numpy`, `pandas`, `scipy`, `matplotlib`
   - Geospatial: `geopandas`, `shapely`, `pyproj`, `rasterio`, `rioxarray`,
     `xarray`, `netcdf4`
   - Data clients: `dataretrieval` (USGS water data), HyRiver packages
     `py3dep` (3DEP DEM), `pynhd` (NHD + WBD/HUCs), `pygridmet` (gridMET),
     `pygeohydro` (NWIS helpers, land cover, soils)
   - Optional/later: `sfrmaker` (SFR from NHDPlus), `pyemu` (PEST++),
     `gridgen` / `triangle` via `flopy.utils` for unstructured grids
   - Dev: `jupyterlab`, `pytest`, `ruff`
3. **Point the code at the executable** via `config/settings.yaml` or an
   `MF6_EXE` environment variable, so nothing hardcodes `/Applications/...`.
4. Make `src/gwmodel` installable (`pyproject.toml`, `pip install -e .`).

**Done when:** `python -c "import flopy; print(flopy.__version__)"` works and
`mf6` runs from Python via `flopy.run_model` / `sim.run_simulation()`.

---

## Phase 1 — Run a release example (validate the toolchain)

The release ships ready-to-run input files in `examples/`. Good first choices:

| Example | Why |
|---|---|
| `ex-gwf-twri01` | Classic 3-layer steady-state problem (CHD, DRN, WEL, RCH). The FloPy docs build this same model from scratch, so you can compare. |
| `ex-gwf-bcf2ss-p01a` | Small 2-layer river/recharge problem. |
| `ex-gwf-toth` | Regional flow cells, nice for visualization. |
| `ex-gwf-sfr-p01` | First look at the SFR package (needed in Phase 3). |

Steps:
1. Copy `ex-gwf-twri01` to `models/twri01/` and run `mf6` directly in that folder.
2. Load it with `flopy.mf6.MFSimulation.load(sim_ws=...)`, inspect packages,
   change the executable path, re-run from Python.
3. Post-process: read `.hds` with `flopy.utils.HeadFile` (or
   `gwf.output.head()`), read the budget, plot heads with `flopy.plot.PlotMapView`.
4. **Rebuild the same model in FloPy from scratch** and confirm heads match the
   loaded version (to round-off). This is the best way to learn the FloPy API.

**Done when:** `notebooks/00_run_release_example.ipynb` runs end-to-end and a
test checks your rebuilt TWRI heads against the reference run.

---

## Phase 2 — Synthetic (non-georeferenced) model

Build a parameterized “sandbox” model whose builder functions are the same ones
the AOI model will use later.

### 2a. Steady state
- Rectangular `DIS` grid (e.g., 50×50 cells, 1–3 layers), arbitrary units.
- `NPF` (K, unconfined option, Newton formulation), `IC`, `OC`, `IMS`.
- Boundaries: `CHD` on one edge (a “lake”), `RIV` or `DRN` down the middle (a
  “stream”), uniform `RCH`, a pumping `WEL`.
- Outputs: head map, budget table, stream gain/loss.

### 2b. Transient
- `TDIS` with a steady spin-up period plus monthly stress periods.
- `STO` (Ss, Sy), time-varying recharge (seasonal sine wave) and pumping.
- `OBS` package for head and flux observations at chosen cells.

### 2c. Validation and exploration
- Compare drawdown from a single well to the **Theis** solution (confined
  layer, large domain) → unit test.
- Compare a 1-D recharge/river case to the analytical Dupuit solution.
- Simple sensitivity: vary K, recharge, riverbed conductance; see how heads and
  stream baseflow respond.
- Try a `DISV` (quadtree or Voronoi) version to learn unstructured grids before
  refinement around real streams.

**Done when:** `config/synthetic.yaml` drives a build → run → plot script,
and tests pass (convergence, budget % discrepancy < 1%, Theis match).

---

## Phase 3 — Real-world AOI model

### 3a. Define the AOI and coordinate system
- Choose AOI as a **HUC-8/10/12 watershed** (`pynhd.WaterData` WBD layers) or a
  user shapefile. Watersheds are convenient because divides make natural
  no-flow boundaries.
- Project everything to an equal-area / UTM CRS in meters (e.g., EPSG:5070
  CONUS Albers, or the local UTM zone). Store the CRS in the YAML.
- Buffer the AOI slightly for data downloads to avoid edge effects.

### 3b. Grid
- Start structured: `DIS` with `xorigin`/`yorigin`/`angrot` set so the FloPy
  `modelgrid` is georeferenced; `idomain = 0` outside the AOI.
- Cell size chosen from AOI size and stream density (e.g., 100–500 m).
- Later: `DISV` with refinement along streams and around wells.

### 3c. Elevation → model top and layering
- Download DEM with `py3dep` (10 m or 30 m 3DEP), reproject, then compute
  **cell-mean (or min) elevation** for the model top.
- Bottom elevations: start with uniform thickness(es); refine with
  depth-to-bedrock datasets, well logs, or published USGS hydrogeologic
  frameworks for the region.
- Hydraulic properties: start from literature values per layer; optionally map
  from surficial geology / soils (`pygeohydro` SSURGO/gNATSGO) later.

### 3d. Surface water
- Download NHDPlus flowlines/waterbodies with `pynhd`; clip to AOI.
- Intersect with the grid (`flopy.utils.GridIntersect`) to get reach lengths.
- First pass: `DRN` or `RIV` (stage ≈ DEM-derived stream elevation minus a
  depth; conductance = K_bed·width·length/thickness).
- Second pass: `SFR` (routing, stream depletion, flow observations) — `sfrmaker`
  automates building SFR from NHDPlus.
- Lakes/reservoirs: `CHD`/`RIV` initially, `LAK` later if needed.

### 3e. Lateral boundaries
- Watershed divides → no-flow (default, nothing to add).
- Where the AOI cuts across an aquifer → `GHB` or `CHD` using heads interpolated
  from USGS groundwater levels (3f).
- Coastal or large-river boundaries → `CHD`/`GHB` at known stage.

### 3f. USGS observation data (`dataretrieval`)
- **Site discovery**: find streamgages and groundwater wells inside the AOI
  bounding box; save site metadata to `data/processed/sites.gpkg`.
- **Streamflow** (parameter 00060, daily values):
  - Upstream gages → `SFR` inflow time series.
  - Interior/outlet gages → baseflow separation (e.g., Lyne–Hollick or
    Eckhardt filter in `process/baseflow.py`) → **groundwater discharge targets**.
- **Groundwater levels** (field measurements + continuous sites):
  - Long-term median per well → steady-state head targets and initial heads.
  - Time series → transient calibration targets (via `OBS` package).
  - Interpolated heads near the edge → `GHB`/`CHD` boundary heads.
- **Pumping**: USGS / state water-use data → `WEL` stresses (aggregate by
  county/HUC if well-level data are unavailable).
- Note: USGS has been migrating from the legacy NWIS web services to the new
  Water Data APIs; `dataretrieval` supports both. Wrap calls in `data/nwis.py`
  so the endpoint can be swapped in one place.

### 3g. Recharge and ET from gridMET (`pygridmet`)
- Download daily `pr` (precip), `etr`/`pet` (reference ET), `tmmn`/`tmmx` for
  the AOI and model period; cache as NetCDF.
- Recharge method, in increasing complexity:
  1. **Fraction of precipitation**: R = c · P (c calibrated, maybe by land cover).
  2. **Soil-water balance bucket** (Thornthwaite–Mather style) in
     `process/recharge.py`: P − AET − runoff − Δstorage, using soil
     available water capacity (SSURGO) and a runoff coefficient.
  3. **USGS SWB2** run externally with gridMET, then imported.
- Aggregate daily recharge to stress periods (monthly) and regrid onto model
  cells (area-weighted from the ~4 km gridMET grid) → `RCH` array input.
- Optional: `EVT` with gridMET PET and an extinction depth for shallow water
  tables; `UZF` later for unsaturated-zone lag.

### 3h. Time discretization
- Stress period 1: steady state using long-term average recharge, pumping,
  and median heads (calibration target set #1).
- Then monthly transient periods covering the data record (target set #2).

### 3i. Run, evaluate, calibrate
- Run, check convergence and budget; map heads, depth to water (top − head),
  and stream gains/losses.
- Compare simulated vs observed heads and baseflow: residual maps, 1:1 plots,
  RMSE / mean error (`post/compare.py`).
- Manual calibration first, then automated with **PEST++ via `pyemu`**
  (pilot points for K, multipliers for recharge and streambed conductance).

**Done when:** `scripts/build_aoi.py config/aoi_<name>.yaml` downloads (or uses
cached) data, builds, runs, and writes a summary report of fit statistics.

---

## Phase 4 — Optional extensions

- Scenario tools: pumping changes, climate (future gridMET-like projections, e.g.
  MACA), land-use change → recharge.
- Particle tracking (`PRT` model in MF6) for capture zones and travel times.
- Transport (`GWT`) or heat (`GWE`) models.
- Pipeline automation (Makefile or Snakemake) and CI running the tests.
- Export results to GeoTIFF/shapefile for GIS (`flopy` export utilities).

---

## Milestone checklist

- [ ] Phase 0: env + mf6 runs from Python
- [ ] Phase 1: TWRI release example run, loaded, rebuilt, and verified
- [ ] Phase 2a: synthetic steady-state model from YAML
- [ ] Phase 2b: synthetic transient model with OBS output
- [ ] Phase 2c: Theis / analytical tests pass
- [ ] Phase 3a–b: AOI + georeferenced grid
- [ ] Phase 3c: DEM-based top and layer bottoms
- [ ] Phase 3d–e: streams (DRN/RIV → SFR) and lateral boundaries
- [ ] Phase 3f: NWIS streamflow + groundwater levels downloaded and processed
- [ ] Phase 3g: gridMET recharge (and ET) per stress period
- [ ] Phase 3h–i: steady + transient AOI model runs; fit statistics reported
- [ ] Phase 4: calibration / scenarios / extensions
