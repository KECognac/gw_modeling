"""TWRI example (MODFLOW 6 release ``ex-gwf-twri01``) built from scratch in FloPy.

The problem comes from the original MODFLOW documentation (McDonald and Harbaugh,
1988): a 15x15 grid, 5000 ft cells, three aquifers separated by two confining
units (explicit layers 2 and 4 in MF6), constant heads on the west edge of
aquifers 1 and 3, a drain in layer 1, 15 wells and uniform recharge. Steady
state, time in seconds, length in feet.

All cell indices below are zero-based (layer, row, column); the MF6 input files
are one-based.
"""

from __future__ import annotations

from pathlib import Path

import flopy

NAME = "ex-gwf-twri01"

# Grid
NLAY, NROW, NCOL = 5, 15, 15
DELR = DELC = 5000.0          # ft
TOP = 200.0                   # ft
BOTM = [-150.0, -200.0, -300.0, -350.0, -450.0]

# Hydraulic properties (ft/s), per layer
ICELLTYPE = [1, 0, 0, 0, 0]   # layer 1 unconfined (convertible), rest confined
K = [1.0e-3, 1.0e-8, 1.0e-4, 5.0e-7, 2.0e-4]

# Stresses
RECHARGE = 3.0e-8             # ft/s
WELL_Q = -5.0                 # ft^3/s per well
WELLS = [
    (4, 4, 10), (2, 3, 5), (2, 5, 11),
    (0, 8, 7), (0, 8, 9), (0, 8, 11), (0, 8, 13),
    (0, 10, 7), (0, 10, 9), (0, 10, 11), (0, 10, 13),
    (0, 12, 7), (0, 12, 9), (0, 12, 11), (0, 12, 13),
]
# Drain along row 8 (index 7), columns 2-10, elevation rising eastward
DRAIN_ELEV = [0.0, 0.0, 10.0, 20.0, 30.0, 50.0, 70.0, 90.0, 100.0]
DRAIN_COND = 1.0              # ft^2/s


def build_twri(ws: str | Path, exe: str | Path = "mf6", name: str = NAME) -> flopy.mf6.MFSimulation:
    """Build (but do not run) the TWRI simulation in folder ``ws``."""
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=str(ws), exe_name=str(exe))

    # One steady-state stress period of 1 day (86400 s), one time step
    flopy.mf6.ModflowTdis(sim, time_units="seconds", nper=1, perioddata=[(86400.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-9,
        outer_maximum=50,
        inner_maximum=100,
        inner_dvclose=1e-9,
        rcloserecord=[1e-6, "strict"],
    )

    gwf = flopy.mf6.ModflowGwf(sim, modelname=name, save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf, length_units="feet", nlay=NLAY, nrow=NROW, ncol=NCOL,
        delr=DELR, delc=DELC, top=TOP, botm=BOTM,
    )
    flopy.mf6.ModflowGwfnpf(
        gwf,
        cvoptions=[("dewatered",)],   # VARIABLECV DEWATERED
        perched=True,
        icelltype=ICELLTYPE,
        k=K,
        k33=K,
        save_specific_discharge=True,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=0.0)

    # Constant head of 0 ft along the west edge (column 1) of aquifers 1 and 3
    chd = [[(lay, r, 0), 0.0] for lay in (0, 2) for r in range(NROW)]
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=chd)

    drn = [[(0, 7, c + 1), elev, DRAIN_COND] for c, elev in enumerate(DRAIN_ELEV)]
    flopy.mf6.ModflowGwfdrn(gwf, stress_period_data=drn)

    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[cell, WELL_Q] for cell in WELLS])
    flopy.mf6.ModflowGwfrcha(gwf, recharge=RECHARGE)

    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{name}.hds",
        budget_filerecord=f"{name}.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        printrecord=[("BUDGET", "ALL")],
    )
    return sim
