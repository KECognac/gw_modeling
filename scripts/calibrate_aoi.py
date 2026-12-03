"""Calibrate the AOI model with PEST++ (pestpp-ies) and rerun it.

    python scripts/calibrate_aoi.py config/aoi_lower_poudre.yaml              # steady: setup + IES + evaluate
    python scripts/calibrate_aoi.py config/aoi_lower_poudre.yaml --transient  # + calibrated monthly run
    python scripts/calibrate_aoi.py config/aoi_lower_poudre.yaml --skip-ies   # re-evaluate the last IES run
    python scripts/calibrate_aoi.py config/aoi_lower_poudre.yaml --calibrate transient   # monthly model

Needs the Phase 3 data cache (run scripts/build_aoi.py first). PEST++ files go to
models/<name>/calib/{base,template,master,best} (calib_tr/ for the transient
calibration); the calibrated values are saved to <calib dir>/calibrated/ and the
calibrated models to models/<name>/calibrated_* (calibrated_tr_* for transient).
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from gwmodel import calibration as cal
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
from gwmodel.post.budget import percent_discrepancy


def run(sim):
    sim.write_simulation(silent=True)
    ok, buff = sim.run_simulation(silent=True)
    if not ok:
        raise SystemExit("MODFLOW failed:\n" + "\n".join(buff[-30:]))
    return sim


def evaluate(cfg, inp, ws, exe, label):
    sim = run(build_aoi(cfg, inp, ws, exe))
    name = sim.model_names[0]
    h = sim.get_model().output.head().get_data()
    lt = inp.heads_longterm
    stats = residual_stats(lt.head_median, simulated_heads_at(h, lt))
    q = discharge_to_river(ws, name).iloc[-1]
    gain = inp.info["winter_gain_m3d"]
    print(f"{label:>12}: RMSE {stats['RMSE']:.2f} m, ME {stats['ME']:+.2f} m, "
          f"scaled RMSE {stats['scaled_RMSE_%']:.2f}%, discharge {q:,.0f} m³/d "
          f"({100 * q / gain:.0f}% of the winter gain), "
          f"budget discrepancy {percent_discrepancy(ws / f'{name}.lst'):.3f}%")
    res = ws / f"{name}.res.obs.csv"
    if res.exists() and len(inp.reservoirs):
        seep = pd.read_csv(res)["RESERVOIRS_Q"].iloc[-1]
        rate = seep / inp.reservoirs.area.sum() * 365.25
        print(f"{'':>12}  reservoir seepage {seep:,.0f} m³/d ({rate:.1f} m/yr over the reservoir area)")
    return h


def evaluate_transient(cfg, inp, ws, name, label):
    """Fit of a transient run to the transient calibration targets."""
    f = cal.transient_fit(cfg, inp, ws, name)
    st, d, q = f["spinup"], f["hdiff"], f["discharge"]
    rmse_d = float(np.sqrt(((d.sim - d.value) ** 2).mean()))
    print(f"{label:>12}: spin-up RMSE {st['RMSE']:.2f} m (ME {st['ME']:+.2f}); monthly head change "
          f"RMSE {rmse_d:.2f} m ({len(d)} months, {d.obsname.nunique()} wells); winter discharge "
          f"median {q.sim.median():,.0f} m³/d = {100 * (q.sim / q.gain).median():.0f}% of the monthly gain")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--transient", action="store_true", help="also run the calibrated monthly model")
    ap.add_argument("--skip-ies", action="store_true", help="reuse the existing IES results")
    ap.add_argument("--workers", type=int, default=None, help="parallel model runs")
    ap.add_argument("--calibrate", choices=["steady", "transient"], default="steady",
                    help="which model to history-match")
    args = ap.parse_args()
    tr = args.calibrate == "transient"
    warnings.filterwarnings("ignore")

    s = load_settings()
    cfg = load_yaml(args.config)
    inp = prepare_inputs(cfg, fetch_aoi_data(cfg, verbose=False))
    ws = s.model_ws(f"{cfg['name']}/calib" + ("_tr" if tr else ""))
    out = "calibrated_tr" if tr else "calibrated"

    if not args.skip_ies:
        pst = cal.setup_pest(cfg, inp, ws, s.mf6, transient=tr)
        print(f"PEST++ template: {pst.npar_adj} parameters, {pst.nnz_obs} observations -> {ws}/template")
        cal.test_forward_run(ws)
        n = args.workers or cfg["calibration"]["ies"]["num_workers"]
        print(f"Running pestpp-ies with {n} workers ...")
        cal.run_ies(ws, num_workers=n)
    print(cal.phi_history(ws).round(1).to_string())

    c = cal.export_calibrated(ws)
    c.save(ws / "calibrated")
    print("\nCalibrated multipliers:", {k: round(v, 3) for k, v in c.multipliers.items()})
    inp_cal = cal.apply_calibration(inp, c)

    print()
    evaluate(cfg, inp, s.model_ws(f"{cfg['name']}/steady"), s.mf6, "uncalibrated")
    h = evaluate(cfg, inp_cal, s.model_ws(f"{cfg['name']}/{out}_steady"), s.mf6, "calibrated")

    if tr:
        for label, i_, sub in (("uncalibrated", inp, "transient"), ("calibrated", inp_cal, f"{out}_transient")):
            ws_t = s.model_ws(f"{cfg['name']}/{sub}")
            sim_t = run(build_aoi(cfg, i_, ws_t, s.mf6, transient=True))
            evaluate_transient(cfg, i_, ws_t, sim_t.model_names[0], label)
    elif args.transient:
        ws_t = s.model_ws(f"{cfg['name']}/calibrated_transient")
        sim_t = run(build_aoi(cfg, inp_cal, ws_t, s.mf6, transient=True, strt=h))
        lst = ws_t / f"{sim_t.model_names[0]}.lst"
        print(f"\nCalibrated transient ({ws_t}) — budget discrepancy {percent_discrepancy(lst):.3f}%")


if __name__ == "__main__":
    main()
