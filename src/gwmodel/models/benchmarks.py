"""Small models with analytical solutions (see ``gwmodel.analytical``).

Both are built with the same helpers as the synthetic and AOI models, so a
passing benchmark also checks those helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gwmodel.build import grid, packages
from gwmodel.build.simulation import TimeDiscretization, make_simulation, steady_state_periods

# --- Theis: transient pumping in a confined aquifer --------------------------

@dataclass
class TheisSetup:
    Q: float = 1000.0          # pumping rate (m^3/d, positive)
    K: float = 10.0            # m/d
    b: float = 20.0            # aquifer thickness (m)
    ss: float = 5e-5           # specific storage (1/m) -> S = ss * b
    n_half: int = 40           # cells on each side of the well
    d_min: float = 10.0        # width of the well cell (m)
    factor: float = 1.1        # cell-width growth factor away from the well
    t_end: float = 1.0         # days
    nstp: int = 40
    tsmult: float = 1.15
    obs_r: list = field(default_factory=lambda: [50.0, 100.0, 200.0, 400.0])

    @property
    def T(self) -> float:
        return self.K * self.b

    @property
    def S(self) -> float:
        return self.ss * self.b


def build_theis(ws: str | Path, exe, setup: TheisSetup | None = None, name: str = "theis"):
    """One confined layer, a well at the center of a telescoping grid.

    The far boundaries are no-flow, ~5 km away: beyond the cone of depression
    for the default 1-day test, so the aquifer behaves as if infinite.
    Drawdown = 0 - head (starting head is 0).
    """
    p = setup or TheisSetup()
    tdis = TimeDiscretization([(p.t_end, p.nstp, p.tsmult)], [False], [None])
    sim, gwf = make_simulation(name, ws, exe, tdis, newton=False)
    d = grid.geometric_spacing(p.n_half, p.d_min, p.factor)
    n = len(d)
    grid.add_dis(gwf, 1, n, n, d, d, top=0.0, botm=[-p.b])
    packages.add_npf(gwf, k=p.K, icelltype=0)
    packages.add_sto(gwf, ss=p.ss, sy=0.0, iconvert=0, steady=tdis.steady)
    packages.add_ic(gwf, strt=0.0)
    c = p.n_half
    packages.add_wel(gwf, {0: [[(0, c, c), -p.Q]]})

    # Observation cells east of the well at (approximately) the requested radii
    x, _ = grid.cell_centers(n, n, d, d)
    r_cells = x[c] - x[c, c]
    obs = {}
    for r in p.obs_r:
        j = int(np.argmin(np.abs(r_cells - r)))
        obs[f"r{r_cells[j]:.0f}"] = (0, c, j)
    packages.add_head_obs(gwf, obs, f"{name}.head.obs.csv")
    packages.add_oc(gwf, name)
    sim.obs_radius = {k: float(k[1:]) for k in obs}  # name -> exact radius (m)
    sim.cell_centers_x = r_cells                      # distance east of the well, row c
    return sim


# --- Dupuit: steady unconfined flow with recharge ---------------------------

@dataclass
class DupuitSetup:
    L: float = 1000.0          # distance between the two fixed heads (m)
    ncol: int = 101
    h1: float = 20.0           # head at x = 0 (m above the base)
    h2: float = 15.0           # head at x = L
    K: float = 5.0             # m/d
    W: float = 1e-3            # recharge (m/d)
    top: float = 50.0

    @property
    def delr(self) -> float:
        return self.L / (self.ncol - 1)


def build_dupuit(ws: str | Path, exe, setup: DupuitSetup | None = None, name: str = "dupuit"):
    """A single-row unconfined strip with fixed heads at each end and recharge.

    Fixed-head cell centers sit at x = 0 and x = L.
    """
    p = setup or DupuitSetup()
    sim, gwf = make_simulation(name, ws, exe, steady_state_periods(), newton=True)
    grid.add_dis(gwf, 1, 1, p.ncol, p.delr, 1.0, top=p.top, botm=[0.0])
    packages.add_npf(gwf, k=p.K, icelltype=1)
    packages.add_ic(gwf, strt=p.h1)
    packages.add_chd(gwf, [(0, 0, 0), (0, 0, p.ncol - 1)], [p.h1, p.h2])
    packages.add_rch(gwf, {0: p.W})
    packages.add_oc(gwf, name)
    return sim
