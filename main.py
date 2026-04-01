#requires: pip install opencv-python
#requires: pip install pillow

import constants
import time
import cv2
import json
import os
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import numpy as np
from PIL import Image, ImageTk

# ─── Camera Settings ────────────────────────────────────────────────────────

CAMERA_SETTINGS = [
    {
        "label": "Brightness",
        "prop": cv2.CAP_PROP_BRIGHTNESS,
        "min": -64,
        "max": 64,
        "default": 0,
    },
    {
        "label": "Contrast",
        "prop": cv2.CAP_PROP_CONTRAST,
        "min": 0,
        "max": 95,
        "default": 32,
    },
    {
        "label": "Saturation",
        "prop": cv2.CAP_PROP_SATURATION,
        "min": 0,
        "max": 100,
        "default": 64,
    },
    {
        "label": "Hue",
        "prop": cv2.CAP_PROP_HUE,
        "min": -180,
        "max": 180,
        "default": 0,
    },
    {
        "label": "Exposure",
        "prop": cv2.CAP_PROP_EXPOSURE,
        "min": 0,
        "max": 700,
        "default": 400,
    },
    {
        "label": "Gain",
        "prop": cv2.CAP_PROP_GAIN,
        "min": 0,
        "max": 100,
        "default": 0,
    },
    {
        "label": "Sharpness",
        "prop": cv2.CAP_PROP_SHARPNESS,
        "min": 0,
        "max": 100,
        "default": 3,
    },
]

# ─── App ────────────────────────────────────────────────────────────────────
class CameraControlApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MROVER USB Camera Settings Tool")

        self.fps = 0
        self._frame_times = []
        self.cap = None
        self.running = False
        self.lock = threading.Lock()
        self.latest_frame = None
        self.slider_vars = {}
        self.auto_exposure = tk.BooleanVar(value=True)
        self.grayscale = tk.BooleanVar(value=False)
        self.resolution_var = tk.StringVar(value="640x480")
        # self.RESOLUTIONS = ["1280x720", "640x480", "320x240"]

        json_file_path = '2026-02-12_19-17-49/2026-02-12_19-17-49_calibration_constants.json'
        with open(json_file_path, 'r') as file:
            json_data = json.load(file)
        self.mtx = np.array(json_data['mtx'])
        self.dst = np.array(json_data['dist'])
        
        # ArUco setup
        self.marker_length = constants.MARKER_LENGTH
        # We don't use ArucoDetector() here; we use the dictionary and params directly
        self.dictionary = cv2.aruco.getPredefinedDictionary(constants.ARUCO_DICT)
        self.params = cv2.aruco.DetectorParameters()

        #resize window
        self._build_ui()

        self.load_settings()

        self.root.update_idletasks()
        self.root.geometry("")

        self.root.configure(bg="#00274C")
        self.root.resizable(True, True)

        self._open_camera(0)

    # ── UI Construction ──────────────────────────────────────────────────
    def _build_ui(self):
        # ── Fonts & styles
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Panel.TFrame", background="#00274C"
        )
        style.configure(
            "Card.TFrame", background="#1a1a1a", relief="flat"
        )
        style.configure(
            "Accent.TScale",
            background="#1a1a1a",
            troughcolor="#2a2a2a",
            sliderlength=18,
            sliderrelief="flat",
        )
        style.configure(
            "TCheckbutton",
            background="#1a1a1a",
            foreground="#c8c8c8",
            font=("Courier New", 9),
        )

        # ── Root grid
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=1, minsize=280)
        self.root.rowconfigure(0, weight=1)

        # ── Left: video canvas
        left = ttk.Frame(self.root, style="Panel.TFrame", padding=12)
        left.grid(row=0, column=0, sticky="nsew")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            left, bg="#050505", highlightthickness=1,
            highlightbackground="#2a2a2a",
            width=800,
            height=500
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # Status bar
        self.status_var = tk.StringVar(value="Connecting…")
        status = tk.Label(
            left, textvariable=self.status_var,
            bg="#00274C", fg="#555555",
            font=("Courier New", 8), anchor="w"
        )
        status.grid(row=1, column=0, sticky="ew", pady=(4, 0))

        # ── Right: controls panel
        right_outer = ttk.Frame(self.root, style="Panel.TFrame")
        right_outer.grid(row=0, column=1, sticky="nsew")
        right_outer.rowconfigure(1, weight=1)
        right_outer.columnconfigure(0, weight=1)

        # Title
        title = tk.Label(
            right_outer, text="⚙  CAMERA CONTROLS",
            bg="#00274C", fg="#e0e0e0",
            font=("Courier New", 11, "bold"), anchor="w", padx=14, pady=10
        )
        title.grid(row=0, column=0, sticky="ew")

        # Scrollable controls
        scroll_canvas = tk.Canvas(
            right_outer, bg="#00274C", highlightthickness=0,
            width=600,
            height=1100,
        )
        scrollbar = tk.Scrollbar(
            right_outer, orient="vertical", command=scroll_canvas.yview
        )
        self.controls_frame = ttk.Frame(scroll_canvas, style="Panel.TFrame")
        self.controls_frame.bind(
            "<Configure>",
            lambda e: scroll_canvas.configure(
                scrollregion=scroll_canvas.bbox("all")
            ),
        )
        scroll_canvas.create_window((0, 0), window=self.controls_frame, anchor="nw")
        scroll_canvas.configure(yscrollcommand=scrollbar.set)

        scroll_canvas.grid(row=1, column=0, sticky="nsew")
        scrollbar.grid(row=1, column=1, sticky="ns")

        self._build_sliders(self.controls_frame)
        self._build_toggles(self.controls_frame)
        self._build_buttons(self.controls_frame)

        # Mouse‑wheel scrolling
        scroll_canvas.bind_all(
            "<MouseWheel>",
            lambda e: scroll_canvas.yview_scroll(-1 * (e.delta // 120), "units"),
        )

    def _build_sliders(self, parent):
        header = tk.Label(
            parent, text="SETTINGS",
            bg="#00274C", fg="#444444",
            font=("Courier New", 7, "bold"), anchor="w", padx=14, pady=8
        )
        header.pack(fill="x", pady=(6, 0))

        for setting in CAMERA_SETTINGS:
            card = tk.Frame(parent, bg="#1a1a1a", padx=12, pady=8)
            card.pack(fill="x", padx=10, pady=3)

            var = tk.IntVar(value=setting["default"])
            self.slider_vars[setting["label"]] = (var, setting)

            top_row = tk.Frame(card, bg="#0e0808")
            top_row.pack(fill="x")

            tk.Label(
                top_row, text=setting["label"].upper(),
                bg="#1a1a1a", fg="#aaaaaa",
                font=("Courier New", 8, "bold"), anchor="w"
            ).pack(side="left")

            val_label = tk.Label(
                top_row, textvariable=var,
                bg="#1a1a1a", fg="#FBEC5D",
                font=("Courier New", 8, "bold"), width=5, anchor="e"
            )
            val_label.pack(side="right")

            slider = tk.Scale(
                card,
                variable=var,
                from_=setting["min"],
                to=setting["max"],
                orient="horizontal",
                bg="#1a1a1a", fg="#555555",
                troughcolor="#252525",
                activebackground="#FBEC5D",
                highlightthickness=0,
                bd=0,
                showvalue=False,
                length=220,
                command=lambda val, s=setting, v=var: self._on_slider(s, v),
            )
            slider.pack(fill="x", pady=(4, 0))

            # Range labels
            rng = tk.Frame(card, bg="#1a1a1a")
            rng.pack(fill="x")
            tk.Label(
                rng, text=str(setting["min"]),
                bg="#1a1a1a", fg="#333333", font=("Courier New", 7)
            ).pack(side="left")
            tk.Label(
                rng, text=str(setting["max"]),
                bg="#1a1a1a", fg="#333333", font=("Courier New", 7)
            ).pack(side="right")

    def _build_toggles(self, parent):
        header = tk.Label(
            parent, text="OPTIONS",
            bg="#00274C", fg="#444444",
            font=("Courier New", 7, "bold"), anchor="w", padx=14, pady=8
        )
        header.pack(fill="x", pady=(6, 0))

        toggle_card = tk.Frame(parent, bg="#1a1a1a", padx=12, pady=8)
        toggle_card.pack(fill="x", padx=10, pady=3)

        res_row = tk.Frame(toggle_card, bg="#1a1a1a")
        res_row.pack(fill="x", pady=(6, 2))

        # tk.Label(
        #     res_row, text="RESOLUTION",
        #     bg="#1a1a1a", fg="#aaaaaa",
        #     font=("Courier New", 8, "bold")
        # ).pack(side="left")

        # res_menu = ttk.OptionMenu(
        #     res_row,
        #     self.resolution_var,
        #     "640x480",
        #     *self.RESOLUTIONS,
        #     command=self._set_resolution,
        # )
        # res_menu.configure(width=10)
        # res_menu.pack(side="right")

        for label, var, cmd in [
            ("Auto Exposure", self.auto_exposure, self._toggle_auto_exposure),
            ("Grayscale", self.grayscale, None),
        ]:
            row = tk.Frame(toggle_card, bg="#1a1a1a")
            row.pack(fill="x", pady=2)
            cb = tk.Checkbutton(
                row, text=label, variable=var,
                bg="#1a1a1a", fg="#aaaaaa", selectcolor="#252525",
                activebackground="#1a1a1a", activeforeground="#FBEC5D",
                font=("Courier New", 9),
                command=cmd,
            )
            cb.pack(side="left")
        

    def _build_buttons(self, parent):
        btn_frame = tk.Frame(parent, bg="#00274C")
        btn_frame.pack(fill="x", padx=10, pady=14)

        def btn(text, cmd, accent=False):
            bg = "#FBEC5D" if accent else "#222222"
            fg = "#000000" if accent else "#aaaaaa"
            b = tk.Button(
                btn_frame, text=text, command=cmd,
                bg=bg, fg=fg, activebackground="#FBEC5D",
                font=("Courier New", 9, "bold"),
                relief="flat", padx=10, pady=6, cursor="hand2",
            )
            b.pack(fill="x", pady=2)
            return b

        btn("↺  RESET DEFAULTS", self._reset_defaults)
        btn("📷  SNAPSHOT", self._snapshot, accent=True)
        btn("⏻  RECONNECT", lambda: self._open_camera(0))

    # ── Camera ───────────────────────────────────────────────────────────
    def _open_camera(self, index):
        self._stop_camera()
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.status_var.set(f"⚠  Camera {index} not found")
            messagebox.showerror(
                "Camera Error",
                f"Could not open camera index {index}.\n"
                "Check that a USB camera is connected and try again."
            )
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._apply_all_settings()
        self.running = True
        t = threading.Thread(target=self._capture_loop, daemon=True)
        t.start()
        self.root.after(30, self._update_canvas)
        self.status_var.set(f"● Camera {index}  |  {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

    def _stop_camera(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None

    def _capture_loop(self):
        # 1. Initialize the detector exactly like pose.py
        detector = cv2.aruco.ArucoDetector(self.dictionary, self.params)
        
        while self.running:
            # print(self.cap.get(cv2.CAP_PROP_EXPOSURE))
            # print(self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    #fps counter
                    now = time.monotonic()
                    self._frame_times.append(now)
                    self._frame_times = [t for t in self._frame_times if now - t <= 1.0]
                    self.fps = len(self._frame_times)

                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    # 2. Use the detector object to find markers
                    corners, ids, rejected = detector.detectMarkers(gray)

                    # 3. Sub-corner refining (identical to your pose.py)
                    if ids is not None and len(ids) > 0:
                        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                        for i in range(len(corners)):
                            cv2.cornerSubPix(gray, corners[i], (5, 5), (-1, -1), criteria)

                        # 4. Use the pose estimation method from pose.py
                        # This should now be accessible because the detector was initialized
                        try:
                            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                                corners, self.marker_length, self.mtx, self.dst
                            )

                            for i in range(len(ids)):
                                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                                cv2.drawFrameAxes(frame, self.mtx, self.dst, rvecs[i], tvecs[i], self.marker_length * 0.5)
                        except AttributeError:
                            # If 4.13 still hides the legacy function, this fallback handles it
                            for i in range(len(ids)):
                                # This is the manual way to get rvec/tvec in modern OpenCV
                                obj_points = np.array([[-self.marker_length/2,  self.marker_length/2, 0],
                                                      [ self.marker_length/2,  self.marker_length/2, 0],
                                                      [ self.marker_length/2, -self.marker_length/2, 0],
                                                      [-self.marker_length/2, -self.marker_length/2, 0]], dtype=np.float32)
                                _, rv, tv = cv2.solvePnP(obj_points, corners[i], self.mtx, self.dst)
                                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                                cv2.drawFrameAxes(frame, self.mtx, self.dst, rv, tv, self.marker_length * 0.5)

                    if self.grayscale.get():
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    
                    with self.lock:
                        self.latest_frame = frame

    def _update_canvas(self):
        if not self.running:
            return
        with self.lock:
            frame = self.latest_frame
        if frame is not None:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw > 1 and ch > 1:
                h, w = frame.shape[:2]
                scale = min(cw / w, ch / h)
                nw, nh = int(w * scale), int(h * scale)
                resized = cv2.resize(frame, (nw, nh))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                img = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.canvas.delete("all")
                self.canvas.create_image(cw // 2, ch // 2, image=img, anchor="center")
                self.canvas._img = img  # prevent GC
                self.status_var.set(
                    f"● Camera 0  |  {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
                    f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}  |  {self.fps} fps"
                )
        self.root.after(30, self._update_canvas)

    # ── Settings ─────────────────────────────────────────────────────────

    def _on_slider(self, setting, var):
        if self.cap and self.cap.isOpened():
            # Skip hardware exposure if auto is on
            if setting["prop"] == cv2.CAP_PROP_EXPOSURE and self.auto_exposure.get():
                return
            self.cap.set(setting["prop"], var.get())
            # print(self.cap.set(setting["prop"], var.get()))

    def _apply_all_settings(self):
        for label, (var, setting) in self.slider_vars.items():
            if setting["prop"] == cv2.CAP_PROP_EXPOSURE and self.auto_exposure.get():
                continue
            self.cap.set(setting["prop"], var.get())
    
    def save_settings(self):
        """Saves current UI values to a local JSON file."""
        data = {label: var.get() for label, (var, setting) in self.slider_vars.items()}
        data["auto_exposure"] = self.auto_exposure.get()
        data["grayscale"] = self.grayscale.get()
        
        with open("camera_settings.json", "w") as f:
            json.dump(data, f)

        file_path = os.path.join("/home/james/camtest/", "camera_settings.json")
        with open(file_path, "w") as f:
            json.dump(data,f) 

    def load_settings(self):
        """Loads values from JSON and updates the UI variables."""
        if os.path.exists("camera_settings.json"):
            try:
                with open("camera_settings.json", "r") as f:
                    data = json.load(f)
                for label, value in data.items():
                    if label in self.slider_vars:
                        self.slider_vars[label][0].set(value)
                    elif label == "auto_exposure":
                        self.auto_exposure.set(value)
                    elif label == "grayscale":
                        self.grayscale.set(value)
            except Exception as e:
                print(f"Failed to load settings: {e}")

    def _toggle_auto_exposure(self):
        if self.cap and self.cap.isOpened():
            if self.auto_exposure.get():
                # 3 = aperture priority (auto), 1 = manual
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
            else:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)

    def _reset_defaults(self):
        # Reset all sliders
        for label, (var, setting) in self.slider_vars.items():
            var.set(setting["default"])

        # Reset auto-exposure toggle to default (True) and apply it
        self.auto_exposure.set(True)
        self._toggle_auto_exposure()

        # Now apply all settings (exposure will be skipped since auto is back on)
        self._apply_all_settings()

    def _snapshot(self):
        with self.lock:
            frame = self.latest_frame
        if frame is None:
            messagebox.showwarning("Snapshot", "No frame available yet.")
            return
        import datetime, os
        filename = f"snapshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(filename, frame)
        self.status_var.set(f"✔  Saved {filename}")
        messagebox.showinfo("Snapshot", f"Saved: {os.path.abspath(filename)}")
    
    # def _set_resolution(self, choice):
    #     w, h = map(int, choice.split("x"))
    #     if self.cap and self.cap.isOpened():
    #         self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    #         self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    #         actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #         actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    #         self.resolution_var.set(f"{actual_w}x{actual_h}")

    def on_close(self):
        try:
            self.save_settings()
        except:
            pass
        self._stop_camera()
        self.root.destroy()


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1100x680")
    app = CameraControlApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()