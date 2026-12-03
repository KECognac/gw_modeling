"""Render the Lower Poudre model report to a self-contained HTML file.

    python scripts/build_report.py                 # -> reports/lower_poudre_report.html
    python scripts/build_report.py --out-dir somewhere/else

Executes notebooks/20_lower_poudre_report.ipynb in memory (the source notebook is
never written to, so it stays output-free in git) and exports it with the code hidden
and the figures embedded. Needs the data cache and the calibration results
(scripts/build_aoi.py and scripts/calibrate_aoi.py, steady and --calibrate transient).
The report reruns the steady models (seconds) and reuses the monthly runs if present.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "20_lower_poudre_report.ipynb"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out-dir", default=ROOT / "reports", type=Path)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per cell")
    ap.add_argument("--kernel", default="gw_modeling", help="Jupyter kernel (the project's conda env)")
    args = ap.parse_args()

    t0 = time.time()
    nb = nbformat.read(SOURCE, as_version=4)
    ExecutePreprocessor(timeout=args.timeout, kernel_name=args.kernel).preprocess(
        nb, {"metadata": {"path": str(SOURCE.parent)}})
    for cell in nb.cells:  # drop stderr noise (library warnings) from the rendered report
        if cell.cell_type == "code":
            cell.outputs = [o for o in cell.outputs if not (o.output_type == "stream" and o.name == "stderr")]

    exporter = HTMLExporter(exclude_input=True, exclude_input_prompt=True, exclude_output_prompt=True)
    html, _ = exporter.from_notebook_node(nb, resources={"metadata": {"name": "Lower Poudre groundwater model"}})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "lower_poudre_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
