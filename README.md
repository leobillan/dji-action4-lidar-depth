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
  - Vertical Samsung One UI cards (`26dp` rounded corners, AMOLED black, One UI blue pills &amp; squircle buttons).
  - **AI 3D Room Scanning by turning around:** Fuses `SensorManager` (`TYPE_ROTATION_VECTOR`) + `CameraX` + `MiDaS Small` TFLite depth to build an accumulated 360° 3D point cloud of your room in OpenGL ES 3.0.
  - On-device `yolov8n.tflite` object detection with metric distance (`m`) + 32 LiDAR effects + `.PLY` export.
- **macOS Pure Native App (SwiftUI + SceneKit + CoreML):**
  - Zero Python, zero Terminal. Interactive 3D SceneKit point cloud, 32 LiDAR effects, `DepthAnythingV2SmallF16P8.mlmodelc` + `yolov8n.mlmodelc`, and `.PLY` export.
  - Auto-selects `OsmoAction4` over USB-C UVC or any connected Mac camera.
- **WebGL 3D Viewer:** Runs directly in Chrome/Safari with live `getUserMedia` camera selection.
