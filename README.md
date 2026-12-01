# gw_modeling

A MODFLOW 6 / FloPy workflow. It starts with the release example models, moves to
synthetic models, and ends with data-driven models of a real area of interest
(USGS streamflow and groundwater levels, 3DEP elevation, NHDPlus streams,
gridMET recharge). See [ROADMAP.md](ROADMAP.md) for the full plan.

## Setup

1. Install MODFLOW 6 (tested with 6.8.2 for macOS arm64). If macOS blocks it, clear
   the quarantine flag:
   ```bash
   xattr -dr com.apple.quarantine /Applications/mf6.8.2_macarm
   ```
2. Point `config/settings.yaml` at your MODFLOW `bin` directory, or set the
   `MF6_BIN_DIR` (or `MF6_EXE`) environment variable.
3. Create and activate the environment:
   ```bash
   conda env create -f environment.yml
   conda activate gw_modeling
   ```
4. Run the smoke tests:
   ```bash
   pytest
   ```

## Usage

```python
from gwmodel import load_settings
s = load_settings()
s.mf6          # path to the mf6 executable
s.model_ws("twri01")  # models/twri01, created if needed
```
