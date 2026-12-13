# ActionVision LiDAR

<p align="center">
  <img src="docs/assets/logo.png" width="96" alt="ActionVision LiDAR Logo" />
</p>

**Native macOS (SwiftUI + SceneKit + CoreML) &amp; WebGL 3D LiDAR Point Cloud + YOLOv8n Object Distance Tracking for DJI Osmo Action 4 &amp; Mac Cameras.**

- **Website &amp; WebGL 3D Viewer:** https://leobillan.github.io/dji-action4-lidar-depth/
- **Direct Web 3D Viewer:** https://leobillan.github.io/dji-action4-lidar-depth/viewer.html
- **Latest macOS Release (`v3.0.0`):** https://github.com/leobillan/dji-action4-lidar-depth/releases/tag/v3.0.0

---

## Features (v3.0.0 — macOS &amp; Web)

- **Pure Native macOS App:** Built with SwiftUI, SceneKit, AVFoundation, and CoreML (`macOS 14+`, Apple Silicon). Zero Python, zero Terminal, zero embedded webviews.
- **Interactive 3D LiDAR Point Cloud:** Drag to orbit, scroll/pinch to zoom, pan in 3D space, adjust Z-depth &amp; point size, and export frames to `.PLY`.
- **32 LiDAR &amp; Sensor Modes:** Crisp B&amp;W LiDAR, Velodyne 64-Beam, Ouster OS1 Grid, Livox Rosette, Hesai Elevation, Waymo 3D Cloud, Topo Contours, Surface Normals, SLAM Features, and 8 interactive 3D point cloud modes.
- **On-Device CoreML AI:** Runs `DepthAnythingV2SmallF16P8.mlmodelc` + `yolov8n.mlmodelc` in real time to label detected objects with estimated metric distance (`m`).
- **Automatic Camera Detection:** Auto-selects `OsmoAction4` over USB-C UVC or lets you switch between any connected camera.

## Building from Source (macOS)

```bash
swiftc -O -parse-as-library macos/Sources/ActionVisionApp.swift \
  -o ActionVisionLiDAR \
  -framework AppKit -framework AVFoundation -framework CoreImage \
  -framework CoreMedia -framework CoreVideo -framework CoreML \
  -framework SceneKit -framework SwiftUI -framework Vision
```
