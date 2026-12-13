<p align="center">
  <img src="assets/logo.png" width="112" height="112" alt="DJI Action 4 LiDAR" />
</p>

<h1 align="center">DJI Action 4 — LiDAR, 3D Point Cloud &amp; YOLO</h1>

<p align="center">
  Standalone macOS &amp; Android app that turns your DJI Osmo Action 4 USB-C webcam feed into a real-time monochrome LiDAR scanner, thermal heatmap, 3D robotics point cloud, and YOLOv8n object + distance detector.
</p>

<p align="center">
  <a href="https://leobillan.github.io/dji-action4-lidar-depth/">Website</a> ·
  <a href="https://github.com/leobillan/dji-action4-lidar-depth/releases/latest">Download macOS (.dmg) &amp; Android (.apk)</a>
</p>

---

## What it does

Plug your **DJI Osmo Action 4** into your Mac over USB-C and switch it to **Webcam** mode. The app opens directly with a graphical device selector (no Terminal window, no local Python setup required) and runs **Depth Anything V2 Small** + **YOLOv8n** on Apple Silicon Metal (MPS).

On Android, the native APK runs a fast real-time depth, heatmap, and top-down LiDAR point cloud radar directly on the live camera feed.

### Visualization modes
- **1 · LiDAR B&W** — High-contrast monochrome depth map with iso-depth contour rings and scanline grid.
- **2 · Thermal Heatmap** — False-color distance map with `INFERNO` and `TURBO` palettes.
- **3 · Color + Depth** — Live blend of the original camera feed and depth map.
- **4 · 2×2 Split Grid (macOS)** — RGB+YOLO, LiDAR B&W, Heatmap, and 3D Point Cloud side by side.
- **5 · Robot 3D Point Cloud** — Top-down Bird's-Eye-View LiDAR radar with `1m`–`5m` range rings, closest-obstacle readout, YOLO object markers, and one-click `.PLY` 3D point cloud export.
- **YOLO Object + Distance (macOS)** — Toggleable YOLOv8n detection displaying each object's label and estimated distance in meters.

## Quick start

### macOS (Apple Silicon — Standalone App)
1. Download **`DJI-Action4-LiDAR-v1.1.0-macOS.dmg`** from [Releases](https://github.com/leobillan/dji-action4-lidar-depth/releases/latest) and drag **DJI Action 4 LiDAR.app** into **Applications**.
2. Connect your DJI Osmo Action 4 via USB-C and choose **Webcam** on the camera screen.
3. Open **DJI Action 4 LiDAR**, pick your camera from the dropdown, and click **Start LiDAR View**.

### Android
1. Download **`DJI-Action4-LiDAR-v1.1.0.apk`** from [Releases](https://github.com/leobillan/dji-action4-lidar-depth/releases/latest).
2. Install the APK, grant camera permission, and switch between `LiDAR`, `Heat`, `Color`, and `3D Cloud` from the bottom bar.
