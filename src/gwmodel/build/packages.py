"""Helpers for adding flow packages to a GWF model.

Cells are zero-based ``(layer, row, col)`` tuples. Time-varying inputs are
given as ``{stress_period: value}`` dicts; MF6 reuses the last value given
until a new period is specified.
"""

from __future__ import annotations

import flopy
import numpy as np

# --- properties --------------------------------------------------------------

def add_npf(gwf, k, k33=None, icelltype=1, save_specific_discharge: bool = True):
    """Node property flow. ``icelltype`` 1 = convertible (unconfined), 0 = confined."""
    return flopy.mf6.ModflowGwfnpf(
        gwf,
        icelltype=icelltype,
        k=k,
        k33=k if k33 is None else k33,
        save_specific_discharge=save_specific_discharge,
        save_saturation=True,
    )


def add_sto(gwf, ss, sy, iconvert, steady: list[bool]):
    """Storage. ``steady`` gives one flag per stress period."""
    flags = {}
    for kper, is_steady in enumerate(steady):
        if kper == 0 or is_steady != steady[kper - 1]:
            flags[kper] = is_steady
    return flopy.mf6.ModflowGwfsto(
        gwf,
        ss=ss,
        sy=sy,
        iconvert=iconvert,
        steady_state={k: True for k, v in flags.items() if v},
        transient={k: True for k, v in flags.items() if not v},
    )


def add_ic(gwf, strt):
    return flopy.mf6.ModflowGwfic(gwf, strt=strt)


# --- boundary conditions -----------------------------------------------------

def edge_cells(nrow: int, ncol: int, edge: str, layers) -> list[tuple[int, int, int]]:
    """All cells along one grid edge ('west', 'east', 'north', 'south') in ``layers``."""
    if edge == "west":
        rc = [(r, 0) for r in range(nrow)]
    elif edge == "east":
        rc = [(r, ncol - 1) for r in range(nrow)]
    elif edge == "north":
        rc = [(0, c) for c in range(ncol)]
    elif edge == "south":
        rc = [(nrow - 1, c) for c in range(ncol)]
    else:
        raise ValueError(f"unknown edge '{edge}'")
    return [(lay, r, c) for lay in layers for r, c in rc]


def add_chd(gwf, cells, head, pname: str = "chd"):
    """Constant heads. ``head`` is a scalar or one value per cell (steady)."""
    heads = np.broadcast_to(np.asarray(head, dtype=float), (len(cells),))
    spd = [[c, h] for c, h in zip(cells, heads)]
    return flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: spd}, pname=pname)


def streambed_conductance(k_bed, width, length, thickness):
    """RIV/DRN/SFR conductance: K_bed * width * length / thickness."""
    return np.asarray(k_bed) * np.asarray(width) * np.asarray(length) / np.asarray(thickness)


def add_riv(gwf, cells, stage, rbot, cond, boundname: str = "river", pname: str = "riv",
            obs_file: str | None = None):
    """River cells (steady geometry). Arrays must be one value per cell.

    If ``obs_file`` is given, the total river flux (negative = groundwater
    discharge to the river) is written there every time step.
    """
    # MF6 RIV record order: cellid, stage, cond, rbot, boundname
    spd = [[c, s, k, b, boundname] for c, s, k, b in zip(cells, stage, cond, rbot)]
    riv = flopy.mf6.ModflowGwfriv(
        gwf, stress_period_data={0: spd}, boundnames=True, pname=pname, save_flows=True
    )
    if obs_file:
        riv.obs.initialize(continuous={obs_file: [(f"{boundname}_q", "RIV", boundname)]})
    return riv


def add_rch(gwf, recharge: dict, pname: str = "rch"):
    """Array recharge (RCHA). ``recharge`` maps stress period -> scalar or 2-D array."""
    return flopy.mf6.ModflowGwfrcha(gwf, recharge=recharge, pname=pname, save_flows=True)


def add_wel(gwf, spd: dict, pname: str = "wel"):
    """Wells. ``spd`` maps stress period -> list of ``[cell, q]`` (q < 0 is pumping).

    An empty list for a period switches all wells off from that period on.
    """
    return flopy.mf6.ModflowGwfwel(gwf, stress_period_data=spd, pname=pname, save_flows=True)


# --- observations and output -------------------------------------------------

def add_head_obs(gwf, points: dict, filename: str):
    """Head observations. ``points`` maps an observation name -> cell."""
    obs = [(name, "HEAD", cell) for name, cell in points.items()]
    return flopy.mf6.ModflowUtlobs(gwf, continuous={filename: obs}, pname="head_obs")


def add_oc(gwf, name: str, every_step: bool = True):
    """Save heads and budgets (every step, or the last step of each period)."""
    when = "ALL" if every_step else "LAST"
    return flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{name}.hds",
        budget_filerecord=f"{name}.cbc",
        saverecord=[("HEAD", when), ("BUDGET", when)],
        printrecord=[("BUDGET", "LAST")],
    )
