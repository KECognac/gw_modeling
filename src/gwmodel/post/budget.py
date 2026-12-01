"""Water-budget summaries from an MF6 model listing file.

Pass the *model* listing file (``<model>.lst``), not ``mfsim.lst``; only the
model file contains the volumetric budget.
"""

from __future__ import annotations

from pathlib import Path

import flopy
import pandas as pd


def budget_table(lst_file: str | Path) -> pd.DataFrame:
    """Volumetric budget (in, out, net) for the last time step, one row per term."""
    mfl = flopy.utils.Mf6ListBudget(str(lst_file))
    inc, _ = mfl.get_dataframes(diff=False)
    last = inc.iloc[-1]
    terms = sorted({c.rsplit("_", 1)[0] for c in last.index if c.endswith(("_IN", "_OUT"))})
    rows = []
    for t in terms:
        if t in ("TOTAL", "IN-OUT", "PERCENT_DISCREPANCY"):
            continue
        q_in = float(last.get(f"{t}_IN", 0.0))
        q_out = float(last.get(f"{t}_OUT", 0.0))
        rows.append({"term": t, "in": q_in, "out": q_out, "net": q_in - q_out})
    return pd.DataFrame(rows).set_index("term")


def percent_discrepancy(lst_file: str | Path) -> float:
    """Budget percent discrepancy for the last time step."""
    mfl = flopy.utils.Mf6ListBudget(str(lst_file))
    inc, _ = mfl.get_dataframes(diff=False)
    return float(inc.iloc[-1]["PERCENT_DISCREPANCY"])
