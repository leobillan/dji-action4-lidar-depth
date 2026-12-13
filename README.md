<p align="center">
  <img src="assets/logo.png" width="112" height="112" alt="DJI Action 4 LiDAR" />
</p>

<h1 align="center">DJI Action 4 — LiDAR &amp; Depth Viewer</h1>

<p align="center">
  Turn your DJI Osmo Action 4 USB-C webcam feed into a live monochrome LiDAR scanner, thermal heatmap, and depth overlay on Apple Silicon Macs and Android.
</p>

<p align="center">
  <a href="https://leobillan.github.io/dji-action4-lidar-depth/">Website</a> ·
  <a href="https://github.com/leobillan/dji-action4-lidar-depth/releases/latest">Download macOS (.dmg) &amp; Android (.apk)</a>
</p>

---

## What it does

Plug your **DJI Osmo Action 4** into your Mac over USB-C and switch it to **Webcam** mode. The app picks up the camera from a graphical device selector—no Terminal commands needed—and runs **Depth Anything V2 Small** locally on your Mac's Apple Silicon GPU (Metal / MPS).

On Android, the native APK runs a fast real-time depth & LiDAR shader directly on the live camera feed.

### Visualization modes
- **LiDAR B&W (`1`)** — High-contrast monochrome depth map with iso-depth contour rings and a subtle scan grid.
- **Thermal Heatmap (`2`)** — False-color distance map with `INFERNO` and `TURBO` palettes.
- **Color + Depth (`3`)** — Blends the original camera feed with the live depth map.
- **2×2 Split Grid (`4`, macOS)** — Shows RGB, LiDAR B&W, Heatmap, and Color+Depth side by side.

## Quick start

### macOS (Apple Silicon)
1. Download **`DJI-Action4-LiDAR-v1.0.0-macOS.dmg`** from [Releases](https://github.com/leobillan/dji-action4-lidar-depth/releases/latest) and drag **DJI Action 4 LiDAR.app** into **Applications**.
2. Connect your DJI Osmo Action 4 via USB-C and choose **Webcam** on the camera screen.
3. Open **DJI Action 4 LiDAR**, pick your camera from the dropdown, and click **Démarrer la vue LiDAR**.

### Android
1. Download **`DJI-Action4-LiDAR-v1.0.0.apk`** from [Releases](https://github.com/leobillan/dji-action4-lidar-depth/releases/latest).
2. Install the APK, grant camera permission, and switch modes or cameras directly from the bottom bar.

## Running from source (macOS)

```zsh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python gui_app.py
```

CLI mode is also available via `python app.py`.
