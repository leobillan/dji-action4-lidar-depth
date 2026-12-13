#!/usr/bin/env python3
"""Native macOS GUI for DJI Osmo Action 4 AI LiDAR, 3D Point Cloud & YOLO Distance Viewer."""

import os
import sys
import time
from datetime import datetime

import cv2
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app import (
    depth_u8_to_meters,
    detect_yolo_with_distance,
    draw_yolo_overlay,
    estimate_depth,
    export_ply_point_cloud,
    load_depth_model,
    load_yolo_model,
    render_color_depth,
    render_grid,
    render_heatmap,
    render_lidar_bw,
    render_point_cloud_bev,
    select_device,
)


def resource_path(rel_path: str) -> str:
    """Resolve resource path both in dev and inside PyInstaller .app bundle."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel_path)


def list_video_devices() -> list[tuple[int, str]]:
    """Return list of (opencv_index, human_readable_name) using Qt QMediaDevices."""
    devices = []
    for idx, cam_info in enumerate(QMediaDevices.videoInputs()):
        devices.append((idx, cam_info.description()))
    if not devices:
        for idx in range(5):
            cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    devices.append((idx, f"Camera {idx}"))
    return devices


class DepthWorker(QThread):
    frame_ready = Signal(QImage, float, float)
    status_msg = Signal(str)
    error_msg = Signal(str)

    def __init__(self, cam_idx: int, mode: int, yolo_enabled: bool = True, infer_size: int = 336):
        super().__init__()
        self.cam_idx = cam_idx
        self.mode = mode
        self.yolo_enabled = yolo_enabled
        self.infer_size = infer_size
        self.cmap_idx = 0
        self.colormaps = [("INFERNO", cv2.COLORMAP_INFERNO), ("TURBO", cv2.COLORMAP_TURBO)]
        self.running = True
        self.last_bgr = None
        self.last_raw_bgr = None
        self.last_depth_m = None

    def set_mode(self, mode: int):
        self.mode = mode

    def set_yolo(self, enabled: bool):
        self.yolo_enabled = enabled

    def toggle_colormap(self) -> str:
        self.cmap_idx = (self.cmap_idx + 1) % len(self.colormaps)
        return self.colormaps[self.cmap_idx][0]

    def run(self):
        try:
            self.status_msg.emit("Loading AI Depth & YOLOv8n models...")
            device = select_device()
            processor, model = load_depth_model(device)
            yolo = load_yolo_model(resource_path("assets/yolov8n.pt"))

            self.status_msg.emit(f"Opening camera {self.cam_idx}...")
            cap = cv2.VideoCapture(self.cam_idx, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                self.error_msg.emit(f"Cannot open camera {self.cam_idx}.")
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            prev_t = time.time()
            fps = 0.0

            while self.running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.03)
                    continue

                depth_u8 = estimate_depth(frame, processor, model, device, self.infer_size)
                depth_m = depth_u8_to_meters(depth_u8)
                detections = detect_yolo_with_distance(frame, depth_m, yolo) if self.yolo_enabled else []
                _, cmap = self.colormaps[self.cmap_idx]

                if self.mode == 1:
                    out = render_lidar_bw(depth_u8, frame)
                    if detections:
                        out = draw_yolo_overlay(out, detections)
                elif self.mode == 2:
                    out = render_heatmap(depth_u8, cmap)
                    if detections:
                        out = draw_yolo_overlay(out, detections)
                elif self.mode == 3:
                    out = render_color_depth(frame, depth_u8, cmap)
                    if detections:
                        out = draw_yolo_overlay(out, detections)
                elif self.mode == 4:
                    out = render_grid(frame, depth_u8, depth_m, cmap, detections)
                else:
                    out = render_point_cloud_bev(depth_m, frame, detections)

                self.last_bgr = out
                self.last_raw_bgr = frame
                self.last_depth_m = depth_m

                min_dist = float(depth_m.min())
                rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()

                now = time.time()
                dt = now - prev_t
                prev_t = now
                if dt > 0:
                    fps = 0.85 * fps + 0.15 * (1.0 / dt)

                self.frame_ready.emit(qimg, fps, min_dist)

            cap.release()
        except Exception as exc:
            self.error_msg.emit(str(exc))

    def stop(self):
        self.running = False
        self.wait(3000)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DJI Action 4 — AI LiDAR & YOLO")
        self.resize(1160, 740)
        logo_path = resource_path("assets/logo.png")
        if os.path.exists(logo_path):
            self.setWindowIcon(QIcon(logo_path))

        self.worker: DepthWorker | None = None
        self.devices: list[tuple[int, str]] = []

        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0b0d12; color: #f3f5f8; font-family: -apple-system, BlinkMacSystemFont, sans-serif; }
            QComboBox { background-color: #141822; border: 1px solid #252b3b; border-radius: 8px; padding: 10px 14px; font-size: 14px; min-width: 320px; }
            QPushButton { background-color: #1a2030; border: 1px solid #2a3247; border-radius: 10px; padding: 9px 14px; font-size: 13px; font-weight: 600; }
            QPushButton:hover { background-color: #242c42; }
            QPushButton#primary { background-color: #00e5a3; color: #05130e; border: none; padding: 12px 26px; font-size: 15px; }
            QPushButton#primary:hover { background-color: #1affbd; }
            QPushButton:checked { background-color: #3b82f6; color: #ffffff; border-color: #60a5fa; }
        """)

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.setup_page = self._build_setup_page(logo_path)
        self.viewer_page = self._build_viewer_page()
        self.stack.addWidget(self.setup_page)
        self.stack.addWidget(self.viewer_page)

        self.refresh_devices()

    def _build_setup_page(self, logo_path: str) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(18)

        if os.path.exists(logo_path):
            logo_lbl = QLabel()
            pix = QPixmap(logo_path).scaled(96, 96, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            logo_lbl.setPixmap(pix)
            logo_lbl.setAlignment(Qt.AlignCenter)
            layout.addWidget(logo_lbl)

        title = QLabel("DJI Action 4 — AI LiDAR & YOLO")
        title.setStyleSheet("font-size: 26px; font-weight: 800;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        sub = QLabel("Select your camera (plug DJI Action 4 over USB-C and choose Webcam)")
        sub.setStyleSheet("font-size: 14px; color: #9aa4b8;")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(sub)

        cam_row = QHBoxLayout()
        cam_row.setAlignment(Qt.AlignCenter)
        self.cam_combo = QComboBox()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_devices)
        cam_row.addWidget(self.cam_combo)
        cam_row.addWidget(refresh_btn)
        layout.addLayout(cam_row)

        mode_row = QHBoxLayout()
        mode_row.setAlignment(Qt.AlignCenter)
        mode_lbl = QLabel("Start mode:")
        mode_lbl.setStyleSheet("color: #9aa4b8; font-size: 14px;")
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("1 · LiDAR B&W", 1)
        self.mode_combo.addItem("2 · Thermal Heatmap", 2)
        self.mode_combo.addItem("3 · Color + Depth", 3)
        self.mode_combo.addItem("4 · 2x2 Grid", 4)
        self.mode_combo.addItem("5 · Robot 3D Point Cloud", 5)
        mode_row.addWidget(mode_lbl)
        mode_row.addWidget(self.mode_combo)
        layout.addLayout(mode_row)

        start_btn = QPushButton("Start LiDAR View")
        start_btn.setObjectName("primary")
        start_btn.clicked.connect(self.start_stream)
        layout.addWidget(start_btn, alignment=Qt.AlignCenter)

        self.setup_status = QLabel("")
        self.setup_status.setStyleSheet("color: #00e5a3; font-size: 13px;")
        self.setup_status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.setup_status)

        return page

    def _build_viewer_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.video_label = QLabel("Loading AI models...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: #05070a; border: 1px solid #1f2533; border-radius: 12px;")
        self.video_label.setMinimumSize(640, 420)
        layout.addWidget(self.video_label, stretch=1)

        controls = QHBoxLayout()
        self.mode_btns = {}
        for m, text in [
            (1, "1 · LiDAR N&B"),
            (2, "2 · Heatmap"),
            (3, "3 · Couleur"),
            (4, "4 · Grille 2x2"),
            (5, "5 · Nuage 3D"),
        ]:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _, mode=m: self.switch_mode(mode))
            self.mode_btns[m] = btn
            controls.addWidget(btn)

        self.yolo_btn = QPushButton("YOLO: ON")
        self.yolo_btn.setCheckable(True)
        self.yolo_btn.setChecked(True)
        self.yolo_btn.clicked.connect(self.toggle_yolo)
        controls.addWidget(self.yolo_btn)

        self.cmap_btn = QPushButton("Palette: INFERNO")
        self.cmap_btn.clicked.connect(self.toggle_cmap)
        controls.addWidget(self.cmap_btn)

        ply_btn = QPushButton("Export .PLY")
        ply_btn.clicked.connect(self.export_ply)
        controls.addWidget(ply_btn)

        snap_btn = QPushButton("Screenshot")
        snap_btn.clicked.connect(self.save_snapshot)
        controls.addWidget(snap_btn)

        back_btn = QPushButton("Camera")
        back_btn.clicked.connect(self.stop_stream)
        controls.addWidget(back_btn)

        layout.addLayout(controls)

        self.viewer_status = QLabel("Ready")
        self.viewer_status.setStyleSheet("color: #00e5a3; font-size: 13px;")
        layout.addWidget(self.viewer_status)
        return page

    def refresh_devices(self):
        self.cam_combo.clear()
        self.devices = list_video_devices()
        prefer_idx = 0
        for i, (cam_idx, name) in enumerate(self.devices):
            self.cam_combo.addItem(f"[{cam_idx}] {name}", cam_idx)
            if any(k in name.lower() for k in ("action", "dji", "osmo")):
                prefer_idx = i
        if self.devices:
            self.cam_combo.setCurrentIndex(prefer_idx)
            self.setup_status.setText(f"{len(self.devices)} device(s) detected.")
        else:
            self.setup_status.setText("No camera detected. Plug DJI Action 4 in Webcam mode.")

    def start_stream(self):
        if not self.devices:
            self.refresh_devices()
            if not self.devices:
                return
        cam_idx = self.cam_combo.currentData()
        mode = self.mode_combo.currentData()
        self.stack.setCurrentWidget(self.viewer_page)
        self.switch_mode(mode)
        self.video_label.setText("Loading Depth Anything V2 + YOLOv8n...")

        self.worker = DepthWorker(cam_idx=cam_idx, mode=mode, yolo_enabled=self.yolo_btn.isChecked())
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status_msg.connect(self.viewer_status.setText)
        self.worker.error_msg.connect(self.on_error)
        self.worker.start()

    def switch_mode(self, mode: int):
        for m, btn in self.mode_btns.items():
            btn.setChecked(m == mode)
        if self.worker:
            self.worker.set_mode(mode)

    def toggle_yolo(self):
        enabled = self.yolo_btn.isChecked()
        self.yolo_btn.setText(f"YOLO: {'ON' if enabled else 'OFF'}")
        if self.worker:
            self.worker.set_yolo(enabled)

    def toggle_cmap(self):
        if self.worker:
            name = self.worker.toggle_colormap()
            self.cmap_btn.setText(f"Palette: {name}")

    def save_snapshot(self):
        if self.worker and self.worker.last_bgr is not None:
            out_dir = os.path.expanduser("~/Desktop")
            os.makedirs(out_dir, exist_ok=True)
            fname = os.path.join(out_dir, f"DJI_Action4_LiDAR_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
            cv2.imwrite(fname, self.worker.last_bgr)
            self.viewer_status.setText(f"Saved screenshot: {fname}")

    def export_ply(self):
        if self.worker and self.worker.last_depth_m is not None and self.worker.last_raw_bgr is not None:
            out_dir = os.path.expanduser("~/Desktop")
            os.makedirs(out_dir, exist_ok=True)
            fname = os.path.join(out_dir, f"DJI_Action4_PointCloud_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ply")
            n_pts = export_ply_point_cloud(self.worker.last_depth_m, self.worker.last_raw_bgr, fname)
            self.viewer_status.setText(f"Exported {n_pts} 3D points to {fname}")

    def on_frame(self, qimg: QImage, fps: float, min_dist: float):
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)
        self.viewer_status.setText(f"Live | {fps:.1f} FPS | Closest: {min_dist:.2f}m | {self.cam_combo.currentText()}")

    def on_error(self, msg: str):
        self.viewer_status.setText(f"Error: {msg}")

    def stop_stream(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.stack.setCurrentWidget(self.setup_page)
        self.refresh_devices()

    def closeEvent(self, event):
        if self.worker:
            self.worker.stop()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
