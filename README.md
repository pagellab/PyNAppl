# PyNAppl

PyNAppl is a desktop GUI for nanopore current-trace analysis. It loads Chimera `.log` / ABF recordings (or saved event `.pkl` files), supports baseline quality control, event detection with SSA refinement, interactive KDE centers with automatic calibration, batch processing, and noise analysis.

**Authors:** Michael Götze, Wesley Pietsch  
**Contributor:** Frederic Rupprecht  
**Contact:** m.goetze@fu-berlin.de  
**License:** MIT (see [LICENSE.md](LICENSE.md))  
**Python:** 3.11

---

## Features

- Parallel file loading with early preview in the Data Viewer
- Adaptive resampling / low-pass filtering
- Baseline QC (negative spikes, mean/std stability)
- Event detection with edge refinement and optional SSA polish
- **Event Detection** tab: scatter plot (68%/95% KDE contours) + single-event inspection
- **Event Analysis** tab: interactive KDE centers + automatic blockage/duration calibration ratios
- Batch workflow over Date/Sample folder trees with scatter export
- Noise analysis (PSD, RMS / peak-to-peak)
- Optional event persistence (`.pkl`)

---

## Requirements

| Package     | Version  |
|-------------|----------|
| Python      | 3.11.x   |
| numpy       | 2.2.6    |
| scipy       | 1.16.1   |
| pandas      | 2.3.2    |
| matplotlib  | 3.10.6   |
| PyQt5       | 5.15.11  |
| numba       | 0.61.2   |
| pyabf       | 2.3.8    |

Versions are pinned in `requirements.txt` and `pyproject.toml` to match a known-working environment.

---

## Installation

From the repository root:

### Option A — one command (recommended)

Creates an editable install and pulls all runtime dependencies:

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e .
```

**Linux / macOS:**

```bash
source .venv/bin/activate
pip install -e .
```

### Option B — requirements file only

```bash
python -m venv .venv
# activate the venv (see above)
pip install -r requirements.txt
```

Then run the app from the repo root so local packages resolve:

```bash
python main.py
```

### Optional: development tools

```bash
pip install -e ".[dev]"
```

---

## Running the application

After `pip install -e .`:

```bash
pynappl
```

or:

```bash
python main.py
```

---

## Typical workflow

1. **Load Data** — Chimera `.log` / ABF files, or previously saved events (`.pkl`)
2. **Data Viewer** — inspect raw / resampled traces; set active files
3. **Baseline QC** — flag unstable or spiked files
4. **Event Detection** — find events; click scatter points for single-event traces
5. **Event Analysis** — set / adjust KDE centers; read automatic calibration ratios
6. **Noise Analysis** (optional) — PSD and amplitude metrics
7. **Batch Process** (optional) — process Date/Sample trees and export scatter plots

In-app help is available from the Help dialog.

---

## Project layout

```
PyNAppl/
├── main.py                 # Application entry point
├── gui/                    # PyQt5 UI tabs and controller
├── data_processing/        # Event detection, QC, batch workflow
├── fileimport/             # Chimera / ABF loaders
├── plotting/               # Plot helpers and exports
├── worker/                 # Background QRunnable workers
├── utils/                  # Filters, SSA, helpers
├── assets/                 # App icon
├── requirements.txt
├── pyproject.toml
├── LICENSE.md
└── README.md
```

---

## Notes

- Target platform in development is **Windows**; PyQt5 and numba wheels are required.
- Large recordings may use temporary memmap-backed buffers.
- Event detection quality depends strongly on baseline QC and resampling settings (`decimationFactor`, `f_pass_kHz`, `deviation_sigma`, `min_blockage`).
