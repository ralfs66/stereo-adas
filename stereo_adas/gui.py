"""Window to pick the two cameras, set the baseline, and preview before ADAS."""

import tkinter as tk
from tkinter import ttk

import cv2

from .capture import StereoCameras, list_cameras
from .config import BASELINE_M, LEFT_CAMERA, RIGHT_CAMERA
from .decide import decide
from .detect import Detector
from .draw import render
from .lane import find_ego_lane
from .stereo_depth import StereoDepth

PREVIEW_W = 480
PREVIEW_H = 270


def _photo(frame):
    small = cv2.resize(frame, (PREVIEW_W, PREVIEW_H))
    ok, buf = cv2.imencode(".ppm", small)
    if not ok:
        return None
    return tk.PhotoImage(data=buf.tobytes())


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stereo ADAS")
        self.resizable(False, False)
        self.cameras = None
        self.depth_model = None
        self.detector = None
        self.running = False
        self.adas = False
        self._photos = []

        devices = list_cameras()
        choices = [str(i) for i in devices] or ["0", "1"]
        self.left_var = tk.StringVar(value=str(LEFT_CAMERA if str(LEFT_CAMERA) in choices else choices[0]))
        right_default = str(RIGHT_CAMERA) if str(RIGHT_CAMERA) in choices else (choices[1] if len(choices) > 1 else choices[0])
        self.right_var = tk.StringVar(value=right_default)
        self.distance_var = tk.StringVar(value=str(int(BASELINE_M * 100)))
        self.status_var = tk.StringVar(value="Choose cameras and the distance between them, then press Preview.")

        bar = ttk.Frame(self, padding=8)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="Left camera").grid(row=0, column=0, padx=(0, 4))
        self.left_box = ttk.Combobox(bar, textvariable=self.left_var, values=choices, width=6)
        self.left_box.grid(row=0, column=1, padx=(0, 12))
        ttk.Label(bar, text="Right camera").grid(row=0, column=2, padx=(0, 4))
        self.right_box = ttk.Combobox(bar, textvariable=self.right_var, values=choices, width=6)
        self.right_box.grid(row=0, column=3, padx=(0, 12))
        ttk.Label(bar, text="Distance (cm)").grid(row=0, column=4, padx=(0, 4))
        ttk.Entry(bar, textvariable=self.distance_var, width=6).grid(row=0, column=5, padx=(0, 12))
        ttk.Button(bar, text="Refresh cameras", command=self.refresh_cameras).grid(row=0, column=6, padx=(0, 8))
        self.preview_btn = ttk.Button(bar, text="Preview", command=self.toggle_preview)
        self.preview_btn.grid(row=0, column=7, padx=(0, 8))
        self.adas_btn = ttk.Button(bar, text="Start ADAS", command=self.toggle_adas)
        self.adas_btn.grid(row=0, column=8)

        ttk.Label(self, textvariable=self.status_var, padding=(8, 0)).grid(row=1, column=0, sticky="w")

        views = ttk.Frame(self, padding=8)
        views.grid(row=2, column=0)
        self.left_panel = ttk.Label(views, text="Left", anchor="center", width=64)
        self.left_panel.grid(row=0, column=0, padx=(0, 8))
        ttk.Label(views, text="Left").grid(row=1, column=0)
        self.right_panel = ttk.Label(views, text="Right", anchor="center", width=64)
        self.right_panel.grid(row=0, column=1)
        ttk.Label(views, text="Right").grid(row=1, column=1)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def refresh_cameras(self):
        devices = list_cameras()
        choices = [str(i) for i in devices] or ["0", "1"]
        self.left_box["values"] = choices
        self.right_box["values"] = choices
        if devices:
            self.status_var.set("Found cameras: " + ", ".join(choices))
        else:
            self.status_var.set("No cameras found. Plug them in and press Refresh cameras.")

    def _baseline_m(self):
        cm = float(self.distance_var.get())
        if cm <= 0:
            raise ValueError
        return cm / 100.0

    def toggle_preview(self):
        if self.running:
            self.stop()
            self.preview_btn["text"] = "Preview"
            self.adas_btn["text"] = "Start ADAS"
            self.status_var.set("Preview stopped.")
            return
        self._open(adas=False)

    def toggle_adas(self):
        if self.running and self.adas:
            self.stop()
            self.preview_btn["text"] = "Preview"
            self.adas_btn["text"] = "Start ADAS"
            self.status_var.set("ADAS stopped.")
            return
        if self.running:
            self.stop()
        self._open(adas=True)

    def _open(self, adas):
        try:
            left = int(self.left_var.get())
            right = int(self.right_var.get())
            baseline = self._baseline_m()
        except ValueError:
            self.status_var.set("Camera numbers and distance must be positive numbers.")
            return
        if left == right:
            self.status_var.set("Left and right must be different cameras.")
            return
        try:
            self.cameras = StereoCameras(left, right)
        except Exception as exc:
            self.status_var.set(str(exc))
            return
        self.depth_model = StereoDepth()
        self.depth_model.set_baseline(baseline)
        self.adas = adas
        self.running = True
        if adas:
            self.detector = Detector()
            note = "ADAS on. " + (self.detector.reason or "Looking for people and vehicles.")
            self.adas_btn["text"] = "Stop ADAS"
            self.preview_btn["text"] = "Stop"
        else:
            self.detector = None
            note = f"Preview. Cameras {left} and {right}, {baseline * 100:.0f} cm apart."
            self.preview_btn["text"] = "Stop"
        if not self.depth_model.calibrated:
            note += " Depth stays approximate until you calibrate."
        self.status_var.set(note)
        self.after(30, self._tick)

    def _tick(self):
        if not self.running or self.cameras is None:
            return
        pair = self.cameras.read()
        if pair is not None:
            left, right = pair
            if self.adas:
                rectified, disparity, depth = self.depth_model.process(left, right)
                detections = self.detector.detect(rectified, depth)
                lane = find_ego_lane(rectified)
                decision = decide(detections, lane, rectified.shape)
                canvas = render(rectified, disparity, detections, lane, decision, self.depth_model.calibrated)
                self._show(self.left_panel, canvas[:, : canvas.shape[1] // 2])
                self._show(self.right_panel, canvas[:, canvas.shape[1] // 2 :])
                self.status_var.set(f"{decision['command']}  {decision['steer']}  {decision['reason']}")
            else:
                self._show(self.left_panel, left)
                self._show(self.right_panel, right)
        self.after(30, self._tick)

    def _show(self, panel, frame):
        photo = _photo(frame)
        if photo is None:
            return
        self._photos.append(photo)
        self._photos = self._photos[-4:]
        panel.configure(image=photo, text="")

    def stop(self):
        self.running = False
        self.adas = False
        if self.cameras is not None:
            self.cameras.close()
            self.cameras = None

    def on_close(self):
        self.stop()
        self.destroy()


def main():
    App().mainloop()
