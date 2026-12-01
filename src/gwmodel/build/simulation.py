"""Simulation skeleton (TDIS, IMS, GWF) and time discretization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import flopy
import numpy as np
import pandas as pd


@dataclass
class TimeDiscretization:
    """Stress-period layout plus the calendar dates it represents.

    ``perioddata`` is the TDIS ``(perlen, nstp, tsmult)`` list. ``steady`` flags
    each period as steady state. ``period_start`` gives each period's calendar
    start date (a steady spin-up period is labelled with the first date).
    """

    perioddata: list[tuple[float, int, float]]
    steady: list[bool]
    period_start: list[pd.Timestamp]
    spinup_length: float = 0.0

    @property
    def nper(self) -> int:
        return len(self.perioddata)

    def to_dates(self, totim) -> pd.DatetimeIndex:
        """Convert MF6 simulation times (days) to calendar dates."""
        t = np.asarray(totim, dtype=float) - self.spinup_length
        return pd.to_datetime(self.period_start[0]) + pd.to_timedelta(t, unit="D")


def steady_state_periods() -> TimeDiscretization:
    """One steady-state stress period (length 1 day; length doesn't matter)."""
    return TimeDiscretization([(1.0, 1, 1.0)], [True], [pd.Timestamp("2000-01-01")])


def monthly_periods(
    start: str, n_months: int, spinup: bool = True, nstp: int = 1, tsmult: float = 1.0
) -> TimeDiscretization:
    """Calendar-month stress periods, optionally preceded by a steady spin-up.

    Period lengths are true month lengths in days (28-31). The spin-up period
    is 1 day long and steady state; it sets initial heads for the transient run.
    """
    edges = pd.date_range(start, periods=n_months + 1, freq="MS")
    lengths = (edges[1:] - edges[:-1]).days.astype(float)
    perioddata = [(L, nstp, tsmult) for L in lengths]
    steady = [False] * n_months
    starts = list(edges[:-1])
    spin = 0.0
    if spinup:
        perioddata.insert(0, (1.0, 1, 1.0))
        steady.insert(0, True)
        starts.insert(0, edges[0])
        spin = 1.0
    return TimeDiscretization(perioddata, steady, starts, spinup_length=spin)


def make_simulation(
    name: str,
    ws: str | Path,
    exe: str | Path,
    tdis: TimeDiscretization,
    time_units: str = "days",
    newton: bool = True,
    complexity: str = "moderate",
    **ims_kwargs,
) -> tuple[flopy.mf6.MFSimulation, flopy.mf6.ModflowGwf]:
    """Create the simulation, TDIS, IMS and an empty GWF model.

    With ``newton=True`` the model uses the Newton-Raphson formulation with
    under-relaxation, which is the robust choice for unconfined layers that may
    go dry; IMS then needs the BICGSTAB linear accelerator.
    """
    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=str(ws), exe_name=str(exe))
    flopy.mf6.ModflowTdis(sim, time_units=time_units, nper=tdis.nper, perioddata=tdis.perioddata)
    ims_kwargs.setdefault("linear_acceleration", "bicgstab" if newton else "cg")
    # Tighter than the "moderate" defaults so budget discrepancies stay well under 1%
    ims_kwargs.setdefault("outer_dvclose", 1e-5)
    ims_kwargs.setdefault("inner_dvclose", 1e-6)
    ims_kwargs.setdefault("rcloserecord", [1e-3, "strict"])
    ims_kwargs.setdefault("outer_maximum", 200)
    ims_kwargs.setdefault("inner_maximum", 300)
    flopy.mf6.ModflowIms(sim, complexity=complexity, **ims_kwargs)
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=name,
        save_flows=True,
        newtonoptions="under_relaxation" if newton else None,
    )
    return sim, gwf
