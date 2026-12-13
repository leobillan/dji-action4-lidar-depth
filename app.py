#!/usr/bin/env python3
"""Real-time AI LiDAR, 3D Point Cloud & YOLO Distance Viewer for DJI Osmo Action 4 (UVC Webcam) on macOS."""

import argparse
import os
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
MODE_NAMES = {
    1: "1: LiDAR Noir & Blanc",
    2: "2: Heatmap",
    3: "3: Couleur + Profondeur",
    4: "4: Grille 2x2",
    5: "5: Nuage de points Robot (LiDAR)",
}


def select_device() -> torch.device:
    """Select Apple Silicon MPS if available, else CUDA or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def discover_cameras(max_index: int = 6) -> list[int]:
    """Probe available AVFoundation camera indices on macOS."""
    available = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available.append(idx)
            cap.release()
    return available


def load_depth_model(device: torch.device):
    """Load Depth Anything V2 Small processor and model onto target device."""
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model


def load_yolo_model(weights_path: str):
    """Load lightweight YOLOv8n object detector."""
    from ultralytics import YOLO
    return YOLO(weights_path)


@torch.inference_mode()
def estimate_depth(frame_bgr: np.ndarray, processor, model, device: torch.device, infer_size: int) -> np.ndarray:
    """Estimate normalized [0..255] uint8 depth map (255 = closest) matching frame_bgr size."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    inputs = processor(images=pil_img, size={"height": infer_size, "width": infer_size}, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    outputs = model(**inputs)
    predicted_depth = outputs.predicted_depth

    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth = prediction.cpu().numpy()
    d_min, d_max = float(depth.min()), float(depth.max())
    if d_max - d_min < 1e-6:
        return np.zeros((h, w), dtype=np.uint8)
    norm = (depth - d_min) / (d_max - d_min)
    return (norm * 255.0).astype(np.uint8)


def depth_u8_to_meters(depth_u8: np.ndarray) -> np.ndarray:
    """Convert [0..255] inverse-relative depth (255=closest) to approximate meters [0.4m..6.5m]."""
    norm = depth_u8.astype(np.float32) / 255.0
    # Smooth inverse mapping: 255 -> 0.40m, 128 -> ~1.5m, 0 -> 6.5m
    return 0.40 + (1.0 - norm) ** 1.6 * 6.10


def detect_yolo_with_distance(frame_bgr: np.ndarray, depth_m: np.ndarray, yolo_model, conf: float = 0.40):
    """Run YOLOv8n and compute median distance in meters inside each bounding box."""
    results = yolo_model.predict(frame_bgr, conf=conf, imgsz=320, verbose=False)
    detections = []
    if not results:
        return detections
    r = results[0]
    h, w = depth_m.shape[:2]
    for box in r.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cls_id = int(box.cls[0].item())
        label = yolo_model.names.get(cls_id, str(cls_id))
        score = float(box.conf[0].item())
        # Sample central 50% of box for stable distance
        cx1 = x1 + (x2 - x1) // 4
        cx2 = x2 - (x2 - x1) // 4
        cy1 = y1 + (y2 - y1) // 4
        cy2 = y2 - (y2 - y1) // 4
        roi = depth_m[cy1:max(cy1 + 1, cy2), cx1:max(cx1 + 1, cx2)]
        dist_m = float(np.median(roi))
        detections.append((x1, y1, x2, y2, label, score, dist_m))
    return detections


def draw_yolo_overlay(img: np.ndarray, detections: list) -> np.ndarray:
    """Draw YOLO bounding boxes with estimated distance in meters."""
    out = img.copy()
    for x1, y1, x2, y2, label, score, dist_m in detections:
        color = (0, 230, 165) if dist_m > 1.2 else (0, 120, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        txt = f"{label} {dist_m:.2f}m ({int(score * 100)}%)"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(out, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(out, txt, (x1 + 5, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 12, 16), 2, cv2.LINE_AA)
    return out


def render_lidar_bw(depth_u8: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
    """Render monochrome LiDAR-style depth map with iso-depth contour lines and subtle scan grid."""
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(depth_u8)

    quantized = (enhanced // 20) * 20
    contours = cv2.Canny(quantized, 30, 90)
    rgb_edges = cv2.Canny(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), 80, 160)

    lidar = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    lidar[contours > 0] = (255, 255, 255)
    lidar[rgb_edges > 0] = np.clip(lidar[rgb_edges > 0].astype(np.int16) + 55, 0, 255).astype(np.uint8)

    lidar[::24, :] = (lidar[::24, :].astype(np.float32) * 0.82).astype(np.uint8)
    lidar[:, ::24] = (lidar[:, ::24].astype(np.float32) * 0.82).astype(np.uint8)
    return lidar


def render_heatmap(depth_u8: np.ndarray, colormap: int) -> np.ndarray:
    """Render false-color depth heatmap."""
    return cv2.applyColorMap(depth_u8, colormap)


def render_color_depth(frame_bgr: np.ndarray, depth_u8: np.ndarray, colormap: int) -> np.ndarray:
    """Blend original color feed with depth heatmap."""
    heat = cv2.applyColorMap(depth_u8, colormap)
    return cv2.addWeighted(frame_bgr, 0.55, heat, 0.45, 0)


def render_point_cloud_bev(
    depth_m: np.ndarray,
    frame_bgr: np.ndarray,
    detections: list | None = None,
    out_w: int = 1280,
    out_h: int = 720,
) -> np.ndarray:
    """Render robotics Bird's-Eye-View (top-down) LiDAR point cloud with distance rings and obstacle alerts."""
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    canvas[:] = (8, 10, 15)

    h, w = depth_m.shape[:2]
    # Subsample 2D grid for fast real-time 3D projection
    step = 4
    ys = np.arange(h // 4, (h * 4) // 5, step)
    xs = np.arange(0, w, step)
    gx, gy = np.meshgrid(xs, ys)

    z = depth_m[gy, gx]
    # Approximate pinhole intrinsics for Action 4 wide/standard UVC (~90 deg HFOV)
    fx = w * 0.55
    cx = w * 0.5
    x_3d = (gx - cx) * z / fx

    # Map x_3d in [-3.5m, +3.5m] and z in [0.0m, 6.5m] onto canvas
    max_z = 6.5
    max_x = 3.5
    px = ((x_3d / max_x) * (out_w * 0.45) + out_w * 0.5).astype(np.int32)
    py = (out_h - 40 - (z / max_z) * (out_h - 80)).astype(np.int32)

    valid = (px >= 0) & (px < out_w) & (py >= 0) & (py < out_h) & (z > 0.25) & (z < max_z)
    px_v = px[valid]
    py_v = py[valid]
    z_v = z[valid]

    # Draw distance rings (1m, 2m, 3m, 5m)
    origin = (out_w // 2, out_h - 40)
    for r_m in (1, 2, 3, 4, 5):
        rad_y = int((r_m / max_z) * (out_h - 80))
        rad_x = int((r_m / max_x) * (out_w * 0.45))
        cv2.ellipse(canvas, origin, (rad_x, rad_y), 0, 180, 360, (35, 45, 60), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{r_m}m", (origin[0] + 6, origin[1] - rad_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 130, 160), 1)

    # Colorize points by distance (red/orange close -> cyan/green mid -> blue far)
    z_norm = np.clip((1.0 - (z_v - 0.4) / (max_z - 0.4)) * 255.0, 0, 255).astype(np.uint8)
    colors = cv2.applyColorMap(z_norm.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    canvas[py_v, px_v] = colors

    # Robot origin marker
    pts = np.array([[origin[0], origin[1] - 14], [origin[0] - 10, origin[1] + 6], [origin[0] + 10, origin[1] + 6]], np.int32)
    cv2.fillPoly(canvas, [pts], (0, 230, 165))

    # Plot YOLO object markers onto top-down radar
    if detections:
        for x1, y1, x2, y2, label, _, dist_m in detections:
            obj_cx = (x1 + x2) * 0.5
            obj_x3d = (obj_cx - cx) * dist_m / fx
            ox = int((obj_x3d / max_x) * (out_w * 0.45) + out_w * 0.5)
            oy = int(out_h - 40 - (dist_m / max_z) * (out_h - 80))
            if 0 <= ox < out_w and 0 <= oy < out_h:
                cv2.circle(canvas, (ox, oy), 8, (255, 255, 255), 2)
                cv2.putText(canvas, f"{label} {dist_m:.2f}m", (ox + 10, oy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    min_obs = float(np.percentile(z_v, 2)) if len(z_v) > 20 else 0.0
    status_col = (0, 230, 165) if min_obs > 1.0 else (0, 100, 255)
    cv2.putText(canvas, f"Robot LiDAR Top-Down | Obstacle min: {min_obs:.2f}m | Points: {len(px_v)}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2, cv2.LINE_AA)
    return canvas


def export_ply_point_cloud(depth_m: np.ndarray, frame_bgr: np.ndarray, path: str) -> int:
    """Export 3D RGB point cloud to ASCII PLY file for robotics/ROS/MeshLab."""
    h, w = depth_m.shape[:2]
    step = 4
    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    gx, gy = np.meshgrid(xs, ys)
    z = depth_m[gy, gx]
    fx = w * 0.55
    fy = fx
    x_3d = (gx - w * 0.5) * z / fx
    y_3d = -(gy - h * 0.5) * z / fy
    bgr = frame_bgr[gy, gx]

    valid = (z > 0.25) & (z < 6.5)
    pts_x = x_3d[valid]
    pts_y = y_3d[valid]
    pts_z = z[valid]
    cols = bgr[valid]

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts_x)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for x, y, zv, (b, g, r) in zip(pts_x, pts_y, pts_z, cols):
            f.write(f"{x:.4f} {y:.4f} {zv:.4f} {int(r)} {int(g)} {int(b)}\n")
    return int(len(pts_x))


def render_grid(frame_bgr: np.ndarray, depth_u8: np.ndarray, depth_m: np.ndarray, colormap: int, detections: list | None = None) -> np.ndarray:
    """Render 2x2 grid: RGB+YOLO | LiDAR B&W | Heatmap | Point Cloud."""
    h, w = frame_bgr.shape[:2]
    half_w, half_h = max(1, w // 2), max(1, h // 2)

    rgb_view = draw_yolo_overlay(frame_bgr, detections) if detections else frame_bgr
    p1 = cv2.resize(rgb_view, (half_w, half_h))
    p2 = cv2.resize(render_lidar_bw(depth_u8, frame_bgr), (half_w, half_h))
    p3 = cv2.resize(render_heatmap(depth_u8, colormap), (half_w, half_h))
    p4 = render_point_cloud_bev(depth_m, frame_bgr, detections, out_w=half_w, out_h=half_h)

    cv2.putText(p1, "RGB + YOLO", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(p2, "LiDAR N&B", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(p3, "Heatmap", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    return np.vstack([top, bot])


def draw_hud(img: np.ndarray, mode: int, fps: float, cam_idx: int, device: torch.device, heat_name: str) -> np.ndarray:
    """Draw concise status HUD on top-left."""
    label = f"{MODE_NAMES[mode]} ({heat_name}) | {fps:.1f} FPS | Cam {cam_idx} | {device.type.upper()}"
    cv2.rectangle(img, (8, 8), (min(img.shape[1] - 8, 16 + len(label) * 9), 38), (0, 0, 0), -1)
    cv2.putText(img, label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description="DJI Action 4 Real-time AI LiDAR & Depth Viewer")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Initial display mode (1-5)")
    parser.add_argument("--size", type=int, default=336, help="Inference input resolution")
    args = parser.parse_args()

    cameras = discover_cameras()
    if not cameras:
        raise RuntimeError("Aucune camera detectee.")
    cam_pos = cameras.index(args.camera) if (args.camera is not None and args.camera in cameras) else (len(cameras) - 1)

    device = select_device()
    processor, model = load_depth_model(device)

    cap = cv2.VideoCapture(cameras[cam_pos], cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mode = args.mode
    colormaps = [("INFERNO", cv2.COLORMAP_INFERNO), ("TURBO", cv2.COLORMAP_TURBO)]
    cmap_idx = 0
    prev_t = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.03)
                continue
            depth_u8 = estimate_depth(frame, processor, model, device, args.size)
            depth_m = depth_u8_to_meters(depth_u8)
            heat_name, cmap = colormaps[cmap_idx]

            if mode == 1:
                out = render_lidar_bw(depth_u8, frame)
            elif mode == 2:
                out = render_heatmap(depth_u8, cmap)
            elif mode == 3:
                out = render_color_depth(frame, depth_u8, cmap)
            elif mode == 4:
                out = render_grid(frame, depth_u8, depth_m, cmap)
            else:
                out = render_point_cloud_bev(depth_m, frame)

            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt)
            cv2.imshow("DJI Action 4 - AI LiDAR", draw_hud(out, mode, fps, cameras[cam_pos], device, heat_name))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                mode = int(chr(key))
            elif key == ord("h"):
                cmap_idx = (cmap_idx + 1) % len(colormaps)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
