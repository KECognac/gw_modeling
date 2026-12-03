"""Phase 4: history-match the steady-state AOI model with PEST++ (pestpp-ies) via pyemu.

Workflow::

    pst = setup_pest(cfg, inp, ws, exe)         # base model + PEST template in ws/
    test_forward_run(ws)                        # one model run through PEST++
    run_ies(ws, num_workers=10)                 # iterative ensemble smoother
    cal = export_calibrated(ws)                 # run the best ("base") realization
    inp_cal = apply_calibration(inp, cal)       # calibrated inputs for build_aoi

Every parameter is a multiplier on the Phase 3 inputs, so the uncalibrated model is
the prior mean. Layer-1 K gets zone multipliers (alluvium / upland) times pilot-point
multipliers, which let the fit vary spatially (the Phase 3 residuals had a clear
east-west pattern). Observations are the long-term median heads and an inequality on
groundwater discharge to the gaged Poudre reach.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from gwmodel.models.aoi import AOIInputs, build_aoi, discharge_to_river, residual_stats

CASE = "calib"  # PEST control file is <ws>/template/calib.pst


def pest_postprocess():
    """Write discharge.csv: flow targets (m^3/d).

    ``q_lower`` / ``q_upper``: groundwater discharge to the gaged reach (the same
    value twice, for the two bounds of its inequality target). ``res_seep``: net
    seepage from reservoirs into the aquifer.
    Runs inside forward_run.py after MODFLOW, so it must be self-contained.
    """
    import glob

    import pandas as pd

    sfr = glob.glob("*_ss.sfr.obs.csv")
    riv = pd.read_csv(sfr[0] if sfr else glob.glob("*_ss.riv.obs.csv")[0])  # + = river to aquifer
    drn = pd.read_csv(glob.glob("*_ss.drn.obs.csv")[0])
    q = -riv["GAGED_REACH_Q"].iloc[-1]
    if "SURFACE_VALLEY_Q" in drn:
        q -= drn["SURFACE_VALLEY_Q"].iloc[-1]
    res = glob.glob("*_ss.res.obs.csv")
    seep = pd.read_csv(res[0])["RESERVOIRS_Q"].iloc[-1] if res else 0.0
    pd.DataFrame({"target": ["q_lower", "q_upper", "res_seep"],
                  "value": [q, q, seep]}).to_csv("discharge.csv", index=False)


def apply_sfr_rhk():
    """Write the SFR package data with streambed K times the multiplier in sfr_rhk.csv.

    Runs inside forward_run.py before MODFLOW (after pyemu has applied the
    multipliers to sfr_rhk.csv), so it must be self-contained. The package data
    mixes reaches with cellids and an unconnected (NONE) reach, which pyemu's list
    parameters can't parse, so the column is edited here instead.
    """
    import glob

    import pandas as pd

    m = float(pd.read_csv("sfr_rhk.csv")["value"].iloc[0])
    orig = glob.glob("*.sfr_packagedata.orig.txt")[0]
    out = []
    with open(orig) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            i = 7 if t[1].upper() == "NONE" else 9   # rhk column
            t[i] = f"{float(t[i]) * m:.8g}"
            out.append("  ".join(t))
    with open(orig.replace(".orig.txt", ".txt"), "w") as f:
        f.write("\n".join(out) + "\n")


def apply_scalars():
    """Scale inputs by the multipliers in scalar_<key>.csv, as listed in scalars.json.

    Runs inside forward_run.py before MODFLOW, so it must be self-contained. Kinds:
    ``factor`` multiplies the FACTOR of OPEN/CLOSE lines (matching ``match``) in a
    package file, which scales an array without rewriting it (transient recharge has
    one binary array per month); ``list`` multiplies column ``col`` of list files.
    Every edit starts from the ``.orig`` copy.
    """
    import json
    import re

    import pandas as pd

    with open("scalars.json") as f:
        spec = json.load(f)
    for key, sp in spec.items():
        m = float(pd.read_csv(f"scalar_{key}.csv")["value"].iloc[0])
        if sp["kind"] == "factor":
            with open(sp["file"] + ".orig") as f:
                lines = f.readlines()
            for i, line in enumerate(lines):
                if "OPEN/CLOSE" in line.upper() and sp["match"] in line:
                    lines[i] = re.sub(r"(FACTOR\s+)(\S+)",
                                      lambda g, m=m: f"{g.group(1)}{float(g.group(2)) * m:.8g}", line,
                                      flags=re.IGNORECASE)
            with open(sp["file"], "w") as f:
                f.writelines(lines)
        else:
            for fn in sp["files"]:
                out = []
                with open(fn + ".orig") as f:
                    for line in f:
                        t = line.split()
                        if t:
                            t[sp["col"]] = f"{float(t[sp['col']]) * m:.8g}"
                            out.append("  ".join(t))
                with open(fn, "w") as f:
                    f.write("\n".join(out) + ("\n" if out else ""))


def pest_postprocess_tr():
    """Write targets.csv for the transient calibration (spec in tr_targets.json).

    ``h_*``: heads at the end of the steady spin-up (long-term and permit targets);
    ``d_*``: monthly-mean head minus the well's mean over its observed months
    (seasonal and year-to-year change, insensitive to the datum offset already
    covered by the long-term targets); ``ql_*`` / ``qu_*``: monthly-mean groundwater
    discharge to the gaged reach (the two bounds of a winter-month inequality);
    ``res_seep``: mean reservoir seepage over the monthly periods.
    Runs inside forward_run.py after MODFLOW, so it must be self-contained.
    """
    import glob
    import json

    import numpy as np
    import pandas as pd

    with open("tr_targets.json") as f:
        spec = json.load(f)
    hd = pd.read_csv(glob.glob("*.head.obs.csv")[0])
    hd.columns = [c.upper() for c in hd.columns]
    times = hd["TIME"].to_numpy()

    def at(ts):
        return [int(np.argmin(np.abs(times - t))) for t in ts]

    out = {}
    i0 = at([spec["spinup_time"]])[0]
    for tgt, col in spec["static"].items():
        out[tgt] = hd[col].iloc[i0]
    for col, months in spec["anomaly"].items():
        sim = {tgt: hd[col].iloc[at(ts)].mean() for tgt, ts in months.items()}
        mean = np.mean(list(sim.values()))
        out.update({tgt: v - mean for tgt, v in sim.items()})
    sfr = glob.glob("*.sfr.obs.csv")
    riv = pd.read_csv(sfr[0] if sfr else glob.glob("*.riv.obs.csv")[0])  # + = river to aquifer
    drn = pd.read_csv(glob.glob("*.drn.obs.csv")[0])
    q = -riv["GAGED_REACH_Q"].to_numpy()
    if "SURFACE_VALLEY_Q" in drn:
        q = q - drn["SURFACE_VALLEY_Q"].to_numpy()
    qt = riv["time"].to_numpy()
    for month, ts in spec["discharge"].items():
        v = float(np.mean([q[int(np.argmin(np.abs(qt - t)))] for t in ts]))
        out[f"ql_{month}"] = out[f"qu_{month}"] = v
    res = glob.glob("*.res.obs.csv")
    if res:
        r = pd.read_csv(res[0])
        out["res_seep"] = float(r.loc[r["time"] > spec["spinup_time"] + 1e-6, "RESERVOIRS_Q"].mean())
    else:
        out["res_seep"] = 0.0
    pd.DataFrame({"target": list(out), "value": list(out.values())}).to_csv("targets.csv", index=False)


def _in_dir(path, fn):
    cwd = os.getcwd()
    os.chdir(path)
    try:
        return fn()
    finally:
        os.chdir(cwd)


# pyemu 1.4 writes floats into object columns of list files, which pandas >= 3
# rejects when strings get the new "str" dtype. Turn that inference off while
# pyemu runs (here and in forward_run.py).
_PANDAS_COMPAT = """import warnings
import pandas as pd
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pd.set_option("future.infer_string", False)  # pyemu 1.4 + pandas 3
"""


def _object_strings(on: bool = True):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pd.set_option("future.infer_string", not on)


def setup_pest(cfg: dict, inp: AOIInputs, ws: str | Path, exe: str | Path, transient: bool = False):
    """Build the base model and a PEST++ template in ``ws/base`` and ``ws/template``.

    ``transient=True`` calibrates the monthly model (steady spin-up + every month):
    the long-term head targets are compared with the spin-up, plus monthly head
    changes at the recent wells and winter-month groundwater discharge; specific
    yield and specific storage become parameters. Returns the ``pyemu.Pst``
    control file object (also written to disk).
    """
    _object_strings(True)
    try:
        return _setup_pest(cfg, inp, ws, exe, transient)
    finally:
        _object_strings(False)


def _setup_pest(cfg, inp, ws, exe, transient=False):
    import pyemu

    c = cfg["calibration"]
    ws = Path(ws)
    base, tmpl = ws / "base", ws / "template"
    if base.exists():
        shutil.rmtree(base)

    # Base model with every array and list in its own text file, so PEST can multiply
    # them. Transient: recharge stays binary (one array per month) and is scaled
    # through the FACTOR on its OPEN/CLOSE lines instead (apply_scalars)
    sim = build_aoi(cfg, inp, base, exe, binary=transient, transient=transient,
                    monthly_heads=False)
    sim.set_all_data_external(check_data=False)
    sim.write_simulation(silent=True)
    name = sim.model_names[0]
    gwf = sim.get_model()
    f = lambda s: f"{name}.{s}"
    scalars = {}
    if transient:
        scalars["rch"] = {"kind": "factor", "file": f("rcha"), "match": "rch_"}
        scalars["ss"] = {"kind": "factor", "file": f("sto"), "match": "sto_ss"}
        wel_u = sorted(p.name for p in base.glob(f("wel_u_stress_period_data_*.txt")))
        if wel_u:
            scalars["welu"] = {"kind": "list", "files": wel_u, "col": 3}
        _write_scalars(base, scalars)
        _write_tr_targets(cfg, inp, base)
    else:
        # FloPy wraps text arrays at 20 values per line; PEST helpers want one line per row
        np.savetxt(base / "rch_000.txt", inp.recharge[0] * inp.idomain[0], fmt="%.6e")
    ok, buff = sim.run_simulation(silent=True)
    if not ok:
        raise RuntimeError("base model failed:\n" + "\n".join(buff[-20:]))
    _in_dir(base, pest_postprocess_tr if transient else pest_postprocess)

    pf = pyemu.utils.PstFrom(base, tmpl, remove_existing=True, longnames=True,
                             spatial_reference=gwf.modelgrid, zero_based=False,
                             start_datetime=None, echo=False)
    p, ub = c["parameters"], c["ult_bounds"]
    bounds = lambda key: {"lower_bound": p[key]["lower"], "upper_bound": p[key]["upper"]}

    # Layer-1 K: the same multipliers go on kh and kv, so anisotropy is set by "vani" alone
    k1 = [f("npf_k_layer1.txt"), f("npf_k33_layer1.txt")]
    act = inp.idomain[0]
    zone = np.where(act == 1, np.where(inp.alluvium, 1, 2), 0).astype(int)
    pf.add_parameters(k1, "zone", zone_array=zone, par_name_base="k1zn", pargp="k1zn",
                      ult_lbound=ub["k1"][0], ult_ubound=ub["k1"][1], **bounds("k1_zone"))
    pp = p["k1_pp"]
    gs = pyemu.geostats.GeoStruct(
        variograms=pyemu.geostats.ExpVario(contribution=1.0, a=pp["variogram_range_m"]),
        transform="log")
    pf.add_parameters(k1, "pilotpoints", zone_array=act.astype(int), par_name_base="k1pp",
                      pargp="k1pp", geostruct=gs, pp_options={"pp_space": int(pp["spacing_cells"]), "try_use_ppu": True},
                      ult_lbound=ub["k1"][0], ult_ubound=ub["k1"][1], **bounds("k1_pp"))
    pf.add_parameters([f("npf_k_layer2.txt"), f("npf_k33_layer2.txt")], "constant",
                      par_name_base="k2", pargp="k2",
                      ult_lbound=ub["k2"][0], ult_ubound=ub["k2"][1], **bounds("k2"))
    pf.add_parameters([f("npf_k33_layer1.txt"), f("npf_k33_layer2.txt")], "constant",
                      par_name_base="vani", pargp="vani", **bounds("vani"))
    scalar = lambda key, pname, bkey: pf.add_parameters(
        f"scalar_{key}.csv", "constant", index_cols=["name"], use_cols=["value"],
        par_name_base=pname, pargp=pname, **bounds(bkey))
    if transient:
        scalar("rch", "rch", "recharge")
        # Specific yield (layer 1, one multiplier per zone) and specific storage
        pf.add_parameters(f("sto_sy_layer1.txt"), "zone", zone_array=zone, par_name_base="sy",
                          pargp="sy", ult_lbound=ub["sy"][0], ult_ubound=ub["sy"][1], **bounds("sy"))
        scalar("ss", "ss", "ss")
    else:
        pf.add_parameters("rch_000.txt", "constant", par_name_base="rch", pargp="rch",
                          **bounds("recharge"))
    sfr_pkg = base / f("sfr_packagedata.txt")
    if sfr_pkg.exists():
        # SFR streambed K: a multiplier in sfr_rhk.csv, applied by apply_sfr_rhk()
        shutil.copy(sfr_pkg, base / f("sfr_packagedata.orig.txt"))
        for d in (base, tmpl):
            shutil.copy(sfr_pkg, d / f("sfr_packagedata.orig.txt"))
            pd.DataFrame({"name": ["rhk_mult"], "value": [1.0]}).to_csv(d / "sfr_rhk.csv", index=False)
        pf.add_parameters("sfr_rhk.csv", "constant", index_cols=["name"], use_cols=["value"],
                          par_name_base="rivc", pargp="rivc", **bounds("riv_cond"))
        pf.add_py_function(apply_sfr_rhk, "apply_sfr_rhk()", is_pre_cmd=True)
    else:
        # List files: lay row col stage cond rbot boundname -> conductance is column 4
        pf.add_parameters(f("riv_stress_period_data_1.txt"), "constant", index_cols=[0, 1, 2],
                          use_cols=[4], par_name_base="rivc", pargp="rivc", **bounds("riv_cond"))
    if len(inp.reservoirs):
        pf.add_parameters(f("res.riv_stress_period_data_1.txt"), "constant", index_cols=[0, 1, 2],
                          use_cols=[4], par_name_base="resc", pargp="resc", **bounds("res_cond"))
    if len(inp.ghb):
        # lay row col bhead cond boundname: conductance multiplier, head offset (additive, m)
        ghb_file = f("ghb_stress_period_data_1.txt")
        pf.add_parameters(ghb_file, "constant", index_cols=[0, 1, 2], use_cols=[4],
                          par_name_base="ghbc", pargp="ghbc", **bounds("ghb_cond"))
        pf.add_parameters(ghb_file, "constant", index_cols=[0, 1, 2], use_cols=[3],
                          par_name_base="ghbh", pargp="ghbh", par_style="a", transform="none",
                          initial_value=0.0, **bounds("ghb_head"))

    if "welu" in scalars:
        scalar("welu", "welu", "pumping_unmetered")
    elif (inp.wells.kind == "unmetered").any():
        # lay row col q boundname: estimated pumping multiplier (metered pumping is fixed)
        pf.add_parameters(f("wel_u_stress_period_data_1.txt"), "constant", index_cols=[0, 1, 2],
                          use_cols=[3], par_name_base="welu", pargp="welu",
                          **bounds("pumping_unmetered"))

    if scalars:
        for d in (base, tmpl):
            _write_scalars(d, scalars)
        pf.add_py_function(apply_scalars, "apply_scalars()", is_pre_cmd=True)

    # Observations
    lt, pm = inp.heads_longterm, inp.heads_permits
    o = c["observations"]
    if transient:
        shutil.copy(base / "tr_targets.json", tmpl / "tr_targets.json")
        pf.add_observations("targets.csv", index_cols="target", use_cols="value", obsgp="tr", prefix="t")
        pf.add_py_function(pest_postprocess_tr, "pest_postprocess_tr()", is_pre_cmd=False)
    else:
        cols = [o_.upper() for o_ in list(lt.obsname) + list(pm.obsname)]
        pf.add_observations(f("head.obs.csv"), index_cols="time", use_cols=cols, obsgp="head", prefix="hd")
        pf.add_observations("discharge.csv", index_cols="target", use_cols="value", obsgp="q", prefix="q")
        pf.add_py_function(pest_postprocess, "pest_postprocess()", is_pre_cmd=False)
    pf.mod_sys_cmds.append(str(exe))
    pst = pf.build_pst()
    fr = tmpl / "forward_run.py"
    fr.write_text(_PANDAS_COMPAT + fr.read_text())

    # Targets and weights
    obs = pst.observation_data
    if transient:
        _tr_weights(cfg, inp, obs)
        _finish(pst, pf, c, tmpl)
        return pst
    for prefix, df, grp, sigma in (("lt", lt, "head", o["head_sigma_m"]),
                                   ("pm", pm, "head_permit", o.get("permit_head_sigma_m", 6.0))):
        hd = obs.usecol.str.startswith(prefix)
        obs.loc[hd, "obgnme"] = grp
        target = dict(zip(df.obsname.str.lower(), df.head_median))
        obs.loc[hd, "obsval"] = obs.loc[hd, "usecol"].map(target)
        obs.loc[hd, "weight"] = 1.0 / sigma
    gain = inp.info["winter_gain_m3d"]
    lo, hi = o["discharge_fraction"]
    for target, frac, grp in (("q_lower", lo, "greater_q"), ("q_upper", hi, "less_q")):
        i = obs.obsnme.str.contains(f"target:{target}")
        obs.loc[i, ["obsval", "obgnme"]] = [frac * gain, grp]
        obs.loc[i, "weight"] = 1.0 / (o["discharge_sigma_fraction"] * gain)
    # Reservoir seepage: inequality, no more than a plausible long-term rate over the
    # reservoir area (the steady model holds every reservoir full all year)
    i = obs.obsnme.str.contains("target:res_seep")
    rmax = o.get("reservoir_seepage_max_m_per_yr")
    if rmax and len(inp.reservoirs):
        limit = rmax * float(inp.reservoirs.area.sum()) / 365.25
        obs.loc[i, ["obsval", "obgnme"]] = [limit, "less_res"]
        obs.loc[i, "weight"] = 1.0 / (o.get("reservoir_seepage_sigma_fraction", 0.1) * limit)
    else:
        obs.loc[i, ["obgnme", "weight"]] = ["res", 0.0]

    _finish(pst, pf, c, tmpl)
    return pst


def _finish(pst, pf, c, tmpl):
    """Prior ensemble (pilot points spatially correlated), PEST++ options, write."""
    ies = c["ies"]
    pe = pf.draw(ies["num_reals"], use_specsim=False)
    pe.enforce()
    pe.to_binary(tmpl / "prior.jcb")
    pst.pestpp_options.update({
        "ies_par_en": "prior.jcb",
        "ies_num_reals": ies["num_reals"],
        "random_seed": ies.get("seed", 4242),
        "ies_bad_phi_sigma": 2.0,       # drop realizations that blow up
        "overdue_giveup_fac": 3.0,      # kill runs that take 3x the mean
        "ies_save_rescov": False,
    })
    pst.control_data.noptmax = ies["noptmax"]
    pst.write(str(tmpl / f"{CASE}.pst"), version=2)


def _write_scalars(d: Path, scalars: dict):
    for key, sp in scalars.items():
        files = [sp["file"]] if sp["kind"] == "factor" else sp["files"]
        for fn in files:
            if not (d / (fn + ".orig")).exists():
                shutil.copy(d / fn, d / (fn + ".orig"))
        pd.DataFrame({"name": [f"{key}_mult"], "value": [1.0]}).to_csv(d / f"scalar_{key}.csv", index=False)
    (d / "scalars.json").write_text(json.dumps(scalars, indent=1))


def _step_times(inp: AOIInputs) -> list[list[float]]:
    """MF6 simulation times at the end of each time step, per stress period."""
    t, out = 0.0, []
    for perlen, nstp, _ in inp.tdis.perioddata:
        dt = perlen / nstp
        out.append([t + dt * (i + 1) for i in range(nstp)])
        t += perlen
    return out


def transient_targets(cfg: dict, inp: AOIInputs) -> dict:
    """Observed values of the transient calibration targets.

    Returns ``{"head": Series, "head_permit": Series, "hdiff": DataFrame(well, month,
    value), "discharge": Series(month -> winter-month gain, m^3/d)}``.
    """
    tc = cfg["calibration"].get("transient", {})
    months = tc.get("discharge_months", [11, 12, 1, 2])
    min_days = tc.get("discharge_min_days", 20)
    starts = pd.DatetimeIndex(inp.tdis.period_start[1:])
    g = inp.flows["gain"].dropna()
    g = g[(g.index >= starts[0]) & (g.index < starts[-1] + pd.offsets.MonthBegin(1))]
    mon = g.groupby(g.index.to_period("M")).agg(["median", "size"])
    mon = mon[(mon["size"] >= min_days) & mon.index.month.isin(months)]["median"]
    mon.index = mon.index.strftime("%Y%m")

    o = inp.head_obs_recent.copy()
    o["month"] = pd.to_datetime(o.time).dt.strftime("%Y%m")
    m = o.groupby(["site_id", "month"]).head_m.mean().rename("value").reset_index()
    m = m[m.month.isin(starts.strftime("%Y%m"))]
    m["value"] -= m.groupby("site_id").value.transform("mean")
    m = m.merge(inp.heads_recent[["site_id", "obsname"]], on="site_id")
    return {"head": inp.heads_longterm.set_index("obsname").head_median,
            "head_permit": inp.heads_permits.set_index("obsname").head_median,
            "hdiff": m, "discharge": mon}


def transient_fit(cfg: dict, inp: AOIInputs, ws: str | Path, name: str) -> dict:
    """Fit of a monthly model run to the transient calibration targets.

    Returns ``{"spinup": residual stats of the spin-up heads at the long-term targets,
    "hdiff": DataFrame(site_id, month, obsname, value, sim) of monthly head changes,
    "discharge": DataFrame(gain, sim) of winter-month discharge, indexed by yyyymm}``.
    """
    ws = Path(ws)
    tg = transient_targets(cfg, inp)
    hd = pd.read_csv(ws / f"{name}.head.obs.csv")
    hd.columns = [c.upper() for c in hd.columns]
    steps = _step_times(inp)
    rows = lambda ts: [int(np.argmin(np.abs(hd.TIME.to_numpy() - t))) for t in ts]
    lt = inp.heads_longterm
    i0 = rows([steps[0][-1]])[0]
    spin = residual_stats(lt.head_median, hd.loc[i0, [o.upper() for o in lt.obsname]].to_numpy(float))
    months = dict(zip(pd.DatetimeIndex(inp.tdis.period_start[1:]).strftime("%Y%m"), steps[1:]))
    d = tg["hdiff"].copy()
    d["sim"] = [hd.loc[rows(months[m]), o.upper()].mean() for o, m in zip(d.obsname, d.month)]
    d["sim"] -= d.groupby("obsname").sim.transform("mean")
    q = discharge_to_river(ws, name)
    qm = pd.Series({m: q.iloc[rows(ts)].mean() for m, ts in months.items() if m in tg["discharge"].index})
    return {"spinup": spin, "hdiff": d, "discharge": pd.DataFrame({"gain": tg["discharge"], "sim": qm})}


def _write_tr_targets(cfg: dict, inp: AOIInputs, d: Path):
    tg = transient_targets(cfg, inp)
    steps = _step_times(inp)
    month_steps = dict(zip(pd.DatetimeIndex(inp.tdis.period_start[1:]).strftime("%Y%m"), steps[1:]))
    static = {f"h_{n}": n.upper() for n in list(tg["head"].index) + list(tg["head_permit"].index)}
    anomaly = {}
    for r in tg["hdiff"].itertuples():
        anomaly.setdefault(r.obsname.upper(), {})[f"d_{r.obsname}_{r.month}"] = month_steps[r.month]
    spec = {"spinup_time": steps[0][-1], "static": static, "anomaly": anomaly,
            "discharge": {mth: month_steps[mth] for mth in tg["discharge"].index}}
    (d / "tr_targets.json").write_text(json.dumps(spec))


def _tr_weights(cfg: dict, inp: AOIInputs, obs: pd.DataFrame):
    c = cfg["calibration"]
    o, tc = c["observations"], c.get("transient", {})
    tg = transient_targets(cfg, inp)
    tgt = obs.obsnme.str.extract(r"target:(.+)$")[0]
    obs["weight"] = 0.0
    sel = lambda prefix: tgt.str.startswith(prefix).fillna(False).to_numpy()
    for key, sigma in (("head", o["head_sigma_m"]), ("head_permit", o.get("permit_head_sigma_m", 6.0))):
        names = {f"h_{n}": v for n, v in tg[key].items()}
        i = tgt.isin(names).to_numpy()
        obs.loc[i, "obsval"] = tgt[i].map(names).to_numpy()
        obs.loc[i, ["obgnme", "weight"]] = [key, 1.0 / sigma]
    dv = {f"d_{r.obsname}_{r.month}": r.value for r in tg["hdiff"].itertuples()}
    i = tgt.isin(dv).to_numpy()
    obs.loc[i, "obsval"] = tgt[i].map(dv).to_numpy()
    obs.loc[i, ["obgnme", "weight"]] = ["hdiff", 1.0 / tc.get("head_change_sigma_m", 0.2)]
    lo, hi = o["discharge_fraction"]
    sig = tc.get("discharge_sigma_fraction", 0.1) * inp.info["winter_gain_m3d"]
    for prefix, frac, grp in (("ql_", lo, "greater_qm"), ("qu_", hi, "less_qm")):
        i = sel(prefix)
        obs.loc[i, "obsval"] = frac * tgt[i].str[3:].map(tg["discharge"]).to_numpy()
        obs.loc[i, ["obgnme", "weight"]] = [grp, 1.0 / sig]
    i = (tgt == "res_seep").to_numpy()
    rmax = o.get("reservoir_seepage_max_m_per_yr")
    if rmax and len(inp.reservoirs):
        limit = rmax * float(inp.reservoirs.area.sum()) / 365.25
        obs.loc[i, ["obsval", "obgnme"]] = [limit, "less_res"]
        obs.loc[i, "weight"] = 1.0 / (o.get("reservoir_seepage_sigma_fraction", 0.1) * limit)
    else:
        obs.loc[i, ["obgnme", "weight"]] = ["res", 0.0]


def test_forward_run(ws: str | Path) -> pd.DataFrame:
    """Run the prior-mean model once through PEST++ (noptmax=0) and return residuals."""
    import pyemu

    tmpl = Path(ws) / "template"
    pst = pyemu.Pst(str(tmpl / f"{CASE}.pst"))
    pst.control_data.noptmax = 0
    pst.write(str(tmpl / "test.pst"), version=2)
    pyemu.os_utils.run("pestpp-ies test.pst", cwd=str(tmpl))
    return pyemu.Pst(str(tmpl / "test.pst")).res


def run_ies(ws: str | Path, num_workers: int = 10, port: int = 4269):
    """Run pestpp-ies with local parallel workers; results go to ``ws/master``."""
    import pyemu

    ws = Path(ws)
    master = ws / "master"
    pyemu.os_utils.start_workers(str(ws / "template"), "pestpp-ies", f"{CASE}.pst",
                                 num_workers=num_workers, master_dir=str(master),
                                 worker_root=str(ws), port=port)
    return master


def ies_iterations(ws: str | Path) -> list[int]:
    master = Path(ws) / "master"
    its = [int(p.name.split(".")[1]) for p in master.glob(f"{CASE}.*.par.csv")
           if p.name.split(".")[1].isdigit()]
    return sorted(its)


def read_ensembles(ws: str | Path, iteration: int | None = None):
    """Parameter and simulated-observation ensembles (prior = iteration 0)."""
    master = Path(ws) / "master"
    it = ies_iterations(ws)[-1] if iteration is None else iteration
    par = pd.read_csv(master / f"{CASE}.{it}.par.csv", index_col=0)
    obs = pd.read_csv(master / f"{CASE}.{it}.obs.csv", index_col=0)
    return par, obs


def phi_history(ws: str | Path) -> pd.DataFrame:
    """Measurement objective function (phi) per iteration: mean, min, max over realizations."""
    df = pd.read_csv(Path(ws) / "master" / f"{CASE}.phi.actual.csv")
    return df.set_index("iteration")[["total_runs", "mean", "standard_deviation", "min", "max"]]


_LABELS = {"k1zn:zone:1": "layer-1 K, alluvium", "k1zn:zone:2": "layer-1 K, upland",
           "k2": "layer-2 (bedrock) K", "vani": "vertical K (kv)", "rch": "recharge",
           "rivc": "Poudre bed conductance (RIV) / streambed K (SFR)", "resc": "reservoir bed conductance",
           "ghbc": "east GHB conductance", "ghbh": "east GHB head offset (m, additive)",
           "welu": "unmetered pumping", "sy:zone:1": "specific yield, alluvium",
           "sy:zone:2": "specific yield, upland", "ss": "specific storage"}


def parameter_summary(ws: str | Path, iteration: int | None = None) -> pd.DataFrame:
    """Prior vs posterior multipliers for the scalar parameters (pilot points summarized).

    ``at_bound`` flags a posterior that piles up against a bound, which usually
    means the parameter is compensating for a structural error elsewhere.
    """
    import pyemu

    ws = Path(ws)
    pst = pyemu.Pst(str(ws / "template" / f"{CASE}.pst"))
    pdat = pst.parameter_data
    prior, _ = read_ensembles(ws, 0)
    post, _ = read_ensembles(ws, iteration)
    rows = []
    for name, p in pdat.iterrows():
        key = p.pargp + (f":zone:{name.split('zone:')[1].split('_')[0]}" if "zone:" in name else "")
        if p.pargp == "k1pp":
            continue
        rows.append({"parameter": _LABELS.get(key, key), "lower": p.parlbnd, "upper": p.parubnd,
                     "prior_p10": prior[name].quantile(0.1), "prior_p90": prior[name].quantile(0.9),
                     "post_p10": post[name].quantile(0.1), "post_p90": post[name].quantile(0.9),
                     "base": post.loc["base", name]})
    pp = pdat.index[pdat.pargp == "k1pp"]
    b = post.loc["base", pp]
    rows.append({"parameter": f"layer-1 K pilot points ({len(pp)}), base range",
                 "lower": pdat.loc[pp, "parlbnd"].min(), "upper": pdat.loc[pp, "parubnd"].max(),
                 "post_p10": b.min(), "post_p90": b.max(), "base": float(np.exp(np.log(b).mean()))})
    df = pd.DataFrame(rows).set_index("parameter")
    # within 2% of the bound range (in log space for multipliers, linear for addends)
    pos = (df.lower > 0).to_numpy()
    t = lambda v: np.where(pos, np.log10(np.where(pos, v, 1.0)), v)
    lo, hi, b = t(df.lower), t(df.upper), t(df.base)
    tol = 0.02 * (hi - lo)
    df["at_bound"] = (np.abs(b - lo) < tol) | (np.abs(b - hi) < tol)
    return df


@dataclass
class Calibration:
    """Calibrated values that carry over to other model runs (e.g. transient)."""
    k: np.ndarray          # (nlay, nrow, ncol)
    k33: np.ndarray
    multipliers: dict      # rch, rivc, resc, ghbc, welu, ss (multipliers); ghbh (m, added to GHB head)
    parameters: pd.Series  # all PEST parameter values
    sy: np.ndarray | None = None  # (nlay, nrow, ncol), transient calibration only

    def save(self, path: str | Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "calibrated_k.npz", k=self.k, k33=self.k33,
                            **({"sy": self.sy} if self.sy is not None else {}))
        (path / "multipliers.json").write_text(json.dumps(self.multipliers, indent=2))
        self.parameters.to_csv(path / "parameters.csv")

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        path = Path(path)
        a = np.load(path / "calibrated_k.npz")
        mult = json.loads((path / "multipliers.json").read_text())
        pars = pd.read_csv(path / "parameters.csv", index_col=0).iloc[:, 0]
        return cls(a["k"], a["k33"], mult, pars, a.get("sy"))


def export_calibrated(ws: str | Path, realization: str = "base",
                      iteration: int | None = None) -> Calibration:
    """Run one posterior realization in ``ws/best`` and collect its calibrated values.

    The "base" realization starts at the prior mean and is updated like the others;
    it is the usual single "calibrated model".
    """
    import flopy
    import pyemu

    ws = Path(ws)
    tmpl, best = ws / "template", ws / "best"
    par, _ = read_ensembles(ws, iteration)
    vals = par.loc[realization]
    if best.exists():
        shutil.rmtree(best)
    shutil.copytree(tmpl, best)
    pst = pyemu.Pst(str(best / f"{CASE}.pst"))
    pst.parameter_data.loc[vals.index, "parval1"] = vals.to_numpy()
    pst.control_data.noptmax = 0
    pst.pestpp_options.pop("ies_par_en", None)
    pst.write(str(best / "best.pst"), version=2)
    pyemu.os_utils.run("pestpp-ies best.pst", cwd=str(best))

    transient = (best / "tr_targets.json").exists()
    sim = flopy.mf6.MFSimulation.load(sim_ws=str(best), verbosity_level=0,
                                      load_only=["npf", "sto"] if transient else ["npf"])
    gwf = sim.get_model()
    pdat = pst.parameter_data
    mult = {}
    for g in ("rch", "rivc", "resc", "ghbc", "ghbh", "welu", "ss"):
        sel = pdat.loc[pdat.pargp == g, "parval1"]
        mult[g] = float(sel.iloc[0]) if len(sel) else (0.0 if g == "ghbh" else 1.0)
    # The sto file in ws/best holds the original Sy times the multipliers; Ss is
    # applied through its FACTOR, so it is a multiplier here
    sy = np.asarray(gwf.sto.sy.array) if transient else None
    return Calibration(np.asarray(gwf.npf.k.array), np.asarray(gwf.npf.k33.array), mult,
                       pdat.parval1.rename("value"), sy)


def apply_calibration(inp: AOIInputs, cal: Calibration) -> AOIInputs:
    """Inputs with calibrated K, recharge and conductances (stresses keep their timing)."""
    m = cal.multipliers
    return replace(
        inp, k=cal.k, k33=cal.k33, recharge=inp.recharge * m["rch"],
        sy=cal.sy if cal.sy is not None else inp.sy, ss=inp.ss * m.get("ss", 1.0),
        recharge_precip=inp.recharge_precip * m["rch"],
        river=inp.river.assign(cond=inp.river.cond * m["rivc"], rhk=inp.river.rhk * m["rivc"]),
        reservoirs=inp.reservoirs.assign(cond=inp.reservoirs.cond * m.get("resc", 1.0)),
        ghb=inp.ghb.assign(cond=inp.ghb.cond * m.get("ghbc", 1.0),
                           bhead=inp.ghb.bhead + m.get("ghbh", 0.0)),
        pumping=inp.pumping * np.where(inp.wells.kind.to_numpy() == "unmetered", m.get("welu", 1.0), 1.0),
    )


__all__ = [
    "Calibration",
    "apply_calibration",
    "export_calibrated",
    "parameter_summary",
    "phi_history",
    "read_ensembles",
    "run_ies",
    "setup_pest",
    "test_forward_run",
    "transient_fit",
    "transient_targets",
]
