"""Download data for, build, run and summarize an AOI model.

    python scripts/build_aoi.py config/aoi_lower_poudre.yaml             # steady state
    python scripts/build_aoi.py config/aoi_lower_poudre.yaml --transient # + monthly run
    python scripts/build_aoi.py config/aoi_lower_poudre.yaml --refresh   # re-download data

Model files go to models/<name>/steady and models/<name>/transient.
"""

from __future__ import annotations

import argparse
import warnings

from gwmodel import load_settings
from gwmodel.config import load_yaml
from gwmodel.data.fetch import fetch_aoi_data
from gwmodel.models.aoi import (
    build_aoi,
    discharge_to_river,
    prepare_inputs,
    residual_stats,
    simulated_heads_at,
)
from gwmodel.post.budget import budget_table, percent_discrepancy


def run(sim):
    sim.write_simulation(silent=True)
    ok, buff = sim.run_simulation(silent=True)
    if not ok:
        raise SystemExit("MODFLOW failed:\n" + "\n".join(buff[-30:]))
    return sim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--transient", action="store_true", help="also run the monthly model")
    ap.add_argument("--refresh", action="store_true", help="re-download all data")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", message="The inplace keyword")

    s = load_settings()
    cfg = load_yaml(args.config)
    data = fetch_aoi_data(cfg, refresh=args.refresh)
    inp = prepare_inputs(cfg, data)
    print("\nInputs:", *(f"  {k}: {v:,.1f}" if isinstance(v, float) else f"  {k}: {v}"
                         for k, v in inp.info.items()), sep="\n")

    ws = s.model_ws(f"{cfg['name']}/steady")
    sim = run(build_aoi(cfg, inp, ws, s.mf6))
    name = sim.model_names[0]
    lst = ws / f"{name}.lst"
    print(f"\nSteady state ({ws}) — budget discrepancy {percent_discrepancy(lst):.3f}%")
    print(budget_table(lst).round(0).to_string())
    h = sim.get_model().output.head().get_data()
    lt = inp.heads_longterm
    print("\nLong-term head targets:", residual_stats(lt.head_median, simulated_heads_at(h, lt)))
    q = discharge_to_river(ws, name).iloc[-1]
    print(f"Groundwater discharge to the gaged Poudre reach: {q:,.0f} m³/d (river cells + valley "
          f"seeps; observed median winter gain {inp.info['winter_gain_m3d']:,.0f} m³/d)")

    if args.transient:
        ws_t = s.model_ws(f"{cfg['name']}/transient")
        sim_t = run(build_aoi(cfg, inp, ws_t, s.mf6, transient=True, strt=h))
        lst_t = ws_t / f"{sim_t.model_names[0]}.lst"
        print(f"\nTransient ({ws_t}) — budget discrepancy {percent_discrepancy(lst_t):.3f}%")


if __name__ == "__main__":
    main()
