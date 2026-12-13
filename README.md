# Pinnal AI (V0)

Pinnal AI is a physics-based simulator that predicts how a knitted fabric drapes and stretches from its specification. It will be calibrated against real swatches from Tiruppur mills.

The project is in Phase 1, the cloth solver. See [docs/V0_BRIEF.md](docs/V0_BRIEF.md) for the full brief and [NOTES.md](NOTES.md) for decisions and parameter sources.

## Setup (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -m "not slow"
```

The full README (method, calibration error and limitations) comes in Phase 6.
