# Stabilized & Tracked Eulerian Video Magnification (EVM)

A mobile-ready web application for amplifying subtle color changes (such as human pulse) and micro-motions (such as breathing or mechanical vibrations) in shaky or handheld videos without ghosting artifacts.

- **Live Mobile / Browser App (GitHub Pages)**: [https://savvyboi.github.io/EVM/](https://savvyboi.github.io/EVM/)
- **Source Repository**: [https://github.com/Savvyboi/EVM](https://github.com/Savvyboi/EVM)

## Dual-Engine Architecture

The app automatically chooses the best engine available:

1. **On-Device Browser Engine (`frontend/src/engine/`)** — Default on GitHub Pages and mobile browsers (iOS Safari & Android Chrome) with **Offline PWA support** (`manifest.webmanifest` + `sw.js`):
   - Runs **100% locally on your phone or browser** inside a persistent Web Worker (`evm.worker.ts`) with stabilization caching across parameter tweaks and zero server upload or `SharedArrayBuffer` dependency.
   - **Stabilizer (`stabilizer.ts`)**: Float32 coarse-to-fine 4-DOF Similarity IC-LK with Huber IRLS weighting, illumination normalization, foreground-weighted ROI object tracking (for independently moving/rotating targets like an arm), **Band-Split Trajectory Smoothing** (cancels macro swing while preserving rigid tremors), arbitrary anchor frame selection, and coarse non-rigid mesh refinement.
   - **EVM (`evm.ts`)**: **Phase-Based Riesz Pyramid** motion magnification + classic linear Laplacian & Gaussian color magnification, detrended Radix-2 FFT & zero-phase Butterworth `filtfilt`, exposure flicker compensation, in-place pyramid filtering, **Signal Waveform / FFT Spectrum & BPM readout**, and **Auto-Detect Hz**.
   - **Mobile Video I/O & Live Viewfinder (`videoDecode.ts`, `videoExport.ts`, `LiveCameraMode.tsx`)**: Camera capture (`capture="environment"`), interactive **6s Clip Trimmer**, **Real-Time Live Camera Mode**, Canvas2D Side-by-Side / Wipe / **Activity Heatmap** playback with live tracking reticle, and WebCodecs (`mp4-muxer`) / `MediaRecorder` MP4 export.

2. **Local Python API Engine (`backend/`)** — Automatically used when running the FastAPI server locally:
   - **FastAPI + OpenCV + NumPy/SciPy + FFmpeg (`libx264`)**: Supports full-resolution float32 processing via Shi-Tomasi + forward-backward LK optical flow (`stabilizer.py`), Moving-Object 4-DOF similarity tracking + Band-Split smoothing + Farneback coarse non-rigid refinement, Phase-Based Riesz & linear pyramids, temporal filters with detrending, Signal Spectrum/BPM analysis, and automatic artifact cleanup (`main.py`).

## Prerequisites (Local Development)

- **Python 3.10+** (verified with Python 3.12.6)
- **Node.js 20+** (verified with Node v24.19.0)
- **FFmpeg** on `PATH` with `libx264` support (for local Python H.264/MP4 output)

## Setup & Running Locally

> **Windows PowerShell note**: If script execution is restricted, use `npm.cmd` / `npx.cmd` instead of `npm` / `npx`, and invoke `backend\.venv\Scripts\python.exe` directly instead of `Activate.ps1`.

### 1. Frontend (Standalone On-Device Mode)

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173` — if no Python backend is running, it automatically uses the On-Device Browser Engine.

### 2. Optional Local Python Backend

```powershell
uv venv backend\.venv
uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

When both are running, the header badge lets you switch between **Local Python API** and **On-Device Browser Engine**.

## Running Tests & Production Builds

```powershell
# Browser EVM engine unit tests + TypeScript + GitHub Pages subpath build
cd frontend
npm.cmd test
npx.cmd tsc --noEmit
$env:VITE_BASE="/EVM/"; npm.cmd run build; Remove-Item Env:VITE_BASE

# Backend unit + API integration tests
cd ..
backend\.venv\Scripts\pytest.exe -v backend\tests
```
