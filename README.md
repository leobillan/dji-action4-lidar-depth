# ActionVision LiDAR

<p align="center">
  <img src="docs/assets/logo.png" width="96" alt="ActionVision LiDAR Logo" />
</p>

**Native macOS (SwiftUI + SceneKit + CoreML), Native Android One UI (360° AI Room Scan + OpenGL ES 3.0 + TFLite), &amp; WebGL 3D LiDAR Point Cloud + YOLOv8n Object Distance Tracking.**

- **Website &amp; WebGL 3D Viewer:** https://leobillan.github.io/dji-action4-lidar-depth/
- **Direct Web 3D Viewer:** https://leobillan.github.io/dji-action4-lidar-depth/viewer.html
- **Latest Release (`v3.1.0`):** https://github.com/leobillan/dji-action4-lidar-depth/releases/tag/v3.1.0

---

## Features (v3.1.0)

- **Android Native One UI (Portrait + 360° AI Room Scan):**
  - Vertical Samsung One UI cards (`26dp` rounded corners, AMOLED black, One UI blue pills, squircle buttons &amp; adaptive squircle icon).
  - **AI 3D Room Scanning by turning around:** Fuses full `3×3` `SensorManager` (`TYPE_ROTATION_VECTOR`) + `CameraX` + `MiDaS Small` TFLite depth with **5 cm 3D voxel deduplication**, a live **360° Compass Coverage Radar HUD**, mini camera PiP, and a **1m × 1m metric floor grid** in OpenGL ES 3.0.
  - Supports Back / Front / External USB-C (`LENS_FACING_EXTERNAL`) cameras, center rangefinder crosshair (`m`), live FPS/latency telemetry, on-device `yolov8n.tflite` object detection, 32 LiDAR effects, and `.PLY` export.
- **macOS Pure Native App (SwiftUI + SceneKit + CoreML):**
  - Zero Python, zero Terminal. Interactive 60 FPS MSAA 4X SceneKit 3D point cloud (zero-alloc index buffer &amp; shared material), 32 LiDAR effects, `DepthAnythingV2SmallF16P8.mlmodelc` + `yolov8n.mlmodelc`, and `.PLY` export.
  - Auto-selects `OsmoAction4` over USB-C UVC or any connected Mac camera.
- **WebGL 3D Viewer:** Runs directly in Chrome/Safari with live `getUserMedia` camera selection, 12 LiDAR modes, Auto-Orbit, and 1-click `.PLY` export.
