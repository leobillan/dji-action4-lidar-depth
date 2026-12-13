#!/usr/bin/env python3
"""Real-time AI LiDAR & Depth Map Viewer for DJI Osmo Action 4 (UVC Webcam) on macOS."""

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
    print(f"[AI] Loading {MODEL_ID} on {device}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model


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


def render_lidar_bw(depth_u8: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
    """Render monochrome LiDAR-style depth map with iso-depth contour lines and subtle scan grid."""
    # Contrast-enhanced grayscale depth
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(depth_u8)

    # Quantized iso-depth bands to extract crisp LiDAR-like contour rings
    quantized = (enhanced // 20) * 20
    contours = cv2.Canny(quantized, 30, 90)
    rgb_edges = cv2.Canny(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), 80, 160)

    # Combine monochrome depth with bright white contour highlights
    lidar = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    lidar[contours > 0] = (255, 255, 255)
    lidar[rgb_edges > 0] = np.clip(lidar[rgb_edges > 0].astype(np.int16) + 55, 0, 255).astype(np.uint8)

    # Subtle scanline grid every 24px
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


def render_grid(frame_bgr: np.ndarray, depth_u8: np.ndarray, colormap: int) -> np.ndarray:
    """Render 2x2 grid: RGB | LiDAR B&W | Heatmap | Color+Depth."""
    h, w = frame_bgr.shape[:2]
    half_w, half_h = max(1, w // 2), max(1, h // 2)

    p1 = cv2.resize(frame_bgr, (half_w, half_h))
    p2 = cv2.resize(render_lidar_bw(depth_u8, frame_bgr), (half_w, half_h))
    p3 = cv2.resize(render_heatmap(depth_u8, colormap), (half_w, half_h))
    p4 = cv2.resize(render_color_depth(frame_bgr, depth_u8, colormap), (half_w, half_h))

    cv2.putText(p1, "RGB", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(p2, "LiDAR N&B", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(p3, "Heatmap", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(p4, "Couleur + Profondeur", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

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
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: auto-prefer external/USB)")
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2, 3, 4], help="Initial display mode (1-4)")
    parser.add_argument("--size", type=int, default=392, help="Inference input resolution (multiple of 14 recommended)")
    args = parser.parse_args()

    cameras = discover_cameras()
    if not cameras:
        raise RuntimeError(
            "Aucune camera detectee. Branchez la DJI Action 4 en USB-C et selectionnez 'Webcam' sur son ecran."
        )
    print(f"[CAM] Cameras detectees: {cameras}")

    # Prefer highest index (typically external USB webcam like DJI Action 4 over built-in FaceTime cam at 0)
    cam_pos = 0
    if args.camera is not None and args.camera in cameras:
        cam_pos = cameras.index(args.camera)
    elif len(cameras) > 1:
        cam_pos = len(cameras) - 1

    device = select_device()
    processor, model = load_depth_model(device)

    cap = cv2.VideoCapture(cameras[cam_pos], cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mode = args.mode
    colormaps = [("INFERNO", cv2.COLORMAP_INFERNO), ("TURBO", cv2.COLORMAP_TURBO)]
    cmap_idx = 0

    win_name = "DJI Action 4 - AI LiDAR Depth Viewer"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    prev_t = time.time()
    fps = 0.0

    print("[READY] Touches: [1] LiDAR N&B | [2] Heatmap | [3] Couleur+Profondeur | [4] Grille 2x2 | [H] Palette | [C] Camera | [S] Screenshot | [Q] Quitter")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            depth_u8 = estimate_depth(frame, processor, model, device, args.size)
            heat_name, cmap = colormaps[cmap_idx]

            if mode == 1:
                out = render_lidar_bw(depth_u8, frame)
            elif mode == 2:
                out = render_heatmap(depth_u8, cmap)
            elif mode == 3:
                out = render_color_depth(frame, depth_u8, cmap)
            else:
                out = render_grid(frame, depth_u8, cmap)

            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt)

            out = draw_hud(out, mode, fps, cameras[cam_pos], device, heat_name)
            cv2.imshow(win_name, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                mode = int(chr(key))
            elif key == ord("h"):
                cmap_idx = (cmap_idx + 1) % len(colormaps)
            elif key == ord("c") and len(cameras) > 1:
                cap.release()
                cam_pos = (cam_pos + 1) % len(cameras)
                cap = cv2.VideoCapture(cameras[cam_pos], cv2.CAP_AVFOUNDATION)
                print(f"[CAM] Switched to camera {cameras[cam_pos]}")
            elif key == ord("s"):
                os.makedirs("screenshots", exist_ok=True)
                fname = f"screenshots/lidar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(fname, out)
                print(f"[SAVE] {fname}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
