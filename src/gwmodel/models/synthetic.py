"""Phase 2 synthetic model, driven by ``config/synthetic.yaml``.

Steady state::

    cfg = load_yaml("synthetic.yaml")
    sim = build_synthetic(cfg, ws, exe)

Transient (steady spin-up + monthly periods, seasonal recharge and pumping)::

    sim = build_synthetic(cfg, ws, exe, transient=True)
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from gwmodel.build import grid, packages
from gwmodel.build.simulation import (
    TimeDiscretization,
    make_simulation,
    monthly_periods,
    steady_state_periods,
)


def time_discretization(cfg: dict, transient: bool) -> TimeDiscretization:
    if not transient:
        return steady_state_periods()
    t = cfg["time"]
    return monthly_periods(t["start"], t["n_months"], spinup=True, nstp=t["nstp"], tsmult=t["tsmult"])


def recharge_series(cfg: dict, tdis: TimeDiscretization) -> dict[int, float]:
    """Recharge per stress period: mean * (1 + A cos(2 pi (month - peak) / 12)).

    Steady periods get the long-term mean. Values are clipped at zero.
    """
    r = cfg["recharge"]
    mean, amp, peak = r["mean"], r.get("seasonal_amplitude", 0.0), r.get("peak_month", 1)
    out = {}
    for kper, (start, steady) in enumerate(zip(tdis.period_start, tdis.steady)):
        if steady:
            out[kper] = mean
        else:
            out[kper] = max(0.0, mean * (1 + amp * np.cos(2 * np.pi * (start.month - peak) / 12)))
    return out


def well_series(cfg: dict, tdis: TimeDiscretization) -> dict[int, list]:
    """Well stress periods. Seasonal wells (``months``) pump only in those months;
    in steady periods every well pumps its annual-average rate."""
    out = {}
    for kper, (start, steady) in enumerate(zip(tdis.period_start, tdis.steady)):
        recs = []
        for w in cfg.get("wells", []):
            months = w.get("months")
            if steady:
                q = w["rate"] * (len(months) / 12 if months else 1.0)
            elif months is None or start.month in months:
                q = w["rate"]
            else:
                continue
            recs.append([tuple(w["cell"]), q])
        out[kper] = recs
    return out


def river_records(cfg: dict) -> dict:
    """River cells, stage, bottom and conductance along one column."""
    rv = cfg["river"]
    g = cfg["grid"]
    r0, r1 = rv["rows"]
    rows = np.arange(r0, r1 + 1)
    stage = np.linspace(rv["stage"][0], rv["stage"][1], len(rows))
    cond = packages.streambed_conductance(rv["k_bed"], rv["width"], g["delc"], rv["thickness"])
    return {
        "cells": [(0, int(r), rv["col"]) for r in rows],
        "stage": stage,
        "rbot": stage - rv["depth"],
        "cond": np.full(len(rows), float(cond)),
    }


def model_top(cfg: dict) -> np.ndarray:
    g = cfg["grid"]
    t = g["top"]
    if isinstance(t, (int, float)):
        return np.full((g["nrow"], g["ncol"]), float(t))
    return grid.planar_surface(g["nrow"], g["ncol"], g["delr"], g["delc"],
                               t["z0"], t.get("sx", 0.0), t.get("sy", 0.0))


def build_synthetic(
    cfg: dict, ws: str | Path, exe: str | Path = "mf6", transient: bool = False,
    name: str | None = None,
):
    """Build (but do not run) the synthetic model described by ``cfg``."""
    cfg = copy.deepcopy(cfg)
    name = name or cfg["name"] + ("_tr" if transient else "_ss")
    tdis = time_discretization(cfg, transient)
    sim, gwf = make_simulation(name, ws, exe, tdis)

    g, p = cfg["grid"], cfg["properties"]
    grid.add_dis(gwf, g["nlay"], g["nrow"], g["ncol"], g["delr"], g["delc"],
                 model_top(cfg), g["botm"])
    packages.add_npf(gwf, k=p["k"], k33=p.get("k33"), icelltype=p["icelltype"])
    packages.add_ic(gwf, strt=p["strt"])
    if transient:
        packages.add_sto(gwf, ss=p["ss"], sy=p["sy"], iconvert=p["icelltype"], steady=tdis.steady)

    lake = cfg["lake"]
    packages.add_chd(gwf, packages.edge_cells(g["nrow"], g["ncol"], lake["edge"], lake["layers"]),
                     lake["stage"])
    packages.add_riv(gwf, **river_records(cfg), obs_file=f"{name}.riv.obs.csv")
    packages.add_rch(gwf, recharge_series(cfg, tdis))
    if cfg.get("wells"):
        packages.add_wel(gwf, well_series(cfg, tdis))
    if cfg.get("observations"):
        pts = {k: tuple(v) for k, v in cfg["observations"].items()}
        packages.add_head_obs(gwf, pts, f"{name}.head.obs.csv")
    packages.add_oc(gwf, name, every_step=not transient)

    sim.tdis_info = tdis  # handy for converting output times to dates
    return sim
