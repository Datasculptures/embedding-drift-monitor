# Embedding Drift Monitor (EDM)

Quantify drift between two embedding spaces over the same corpus.

Part of the [datasculptures](https://datasculptures.com) embedding space toolkit,
alongside the Latent Language Explorer (LLE) and Reduction Quality Bench (RQB).

## Status

Phase 0 — Project scaffolding. No functional metrics yet.

## Installation

Requires Python 3.11 or newer.

```powershell
git clone https://github.com/<username>/embedding-drift-monitor.git
cd embedding-drift-monitor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Verifying Installation

```powershell
edm --version
edm --help
pytest
```

## Usage (Phase 1+)

```powershell
edm compare reference.npy candidate.npy
edm quick reference.npy candidate.npy
```

## License

MIT
