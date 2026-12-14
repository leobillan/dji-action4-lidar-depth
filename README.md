# ActionVision LiDAR — Samsung Galaxy S25 (One UI Edition)

<p align="center">
  <img src="docs/assets/logo.png" width="96" alt="ActionVision LiDAR Logo" />
</p>

**Native Android One UI 3D LiDAR Point Cloud, 360° AI Room Scan, &amp; YOLOv8n Object Distance Tracking — Optimized for Samsung Galaxy S25 (`arm64-v8a`, 120Hz).**

- **Download Latest APK (`v4.0.0`):** https://github.com/leobillan/dji-action4-lidar-depth/releases/tag/v4.0.0
- **Website &amp; Update Banner:** https://leobillan.github.io/dji-action4-lidar-depth/
- **WebGL 3D + Neural AI Viewer:** https://leobillan.github.io/dji-action4-lidar-depth/viewer.html

---

## Galaxy S25 Optimizations (v4.0.0)

- **Samsung One UI Native Design:** True OLED `#000000` canvas, `#17171A` `26dp` rounded cards, `#0381FE` One UI Blue, Galaxy AI gradient pills (`✦`), thumb-reachable bottom controls, and adaptive squircle icon.
- **In-App Update Banner:** Automatically checks GitHub Releases for newer versions and surfaces a One UI update banner at the top of the app.
- **120Hz OpenGL ES 3.0 + 250k Points (3 cm Voxels):** Requests 120Hz Dynamic AMOLED refresh rate, fuses full `3×3` `TYPE_ROTATION_VECTOR` gyro + `CameraX` + `MiDaS Small` TFLite (6-thread XNNPACK) with temporal EMA smoothing and a 360° compass HUD.
- **On-Device YOLOv8n + Center Rangefinder:** Real-time object bounding boxes + metric distance (`m`), external USB-C UVC camera support (DJI Osmo Action 4), 32 LiDAR effects, and `.ply` export to Downloads.
