import os
import math
import csv
import cv2
import numpy as np

try:
    import tkinter as tk
    from tkinter import filedialog, simpledialog
except Exception:
    tk = None
    filedialog = None
    simpledialog = None


# -----------------------------
# Unicode-safe imread/imwrite (Windows)
# -----------------------------
def imread_unicode(path, flags=cv2.IMREAD_UNCHANGED):
    path = str(path)
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(path, img, params=None):
    path = str(path)
    ext = os.path.splitext(path)[1]
    if not ext:
        raise ValueError("Output path must have an extension, e.g., .png or .jpg")

    if params is None:
        params = []

    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False

    try:
        buf.tofile(path)
        return True
    except Exception:
        return False


# -----------------------------
# Utility functions
# -----------------------------
def _ensure_bgr_for_display(img: np.ndarray) -> np.ndarray:
    """Convert image to 8-bit BGR for robust display/annotation."""
    if img is None:
        raise ValueError("Image is None (failed to read).")

    if img.dtype == np.uint16:
        img8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    elif img.dtype in (np.float32, np.float64):
        img8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    else:
        img8 = img.copy()

    if len(img8.shape) == 2:
        return cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    if len(img8.shape) == 3 and img8.shape[2] == 3:
        return img8
    if len(img8.shape) == 3 and img8.shape[2] == 4:
        return cv2.cvtColor(img8, cv2.COLOR_BGRA2BGR)

    raise ValueError(f"Unsupported image shape: {img.shape}")


def _ask_open_file() -> str:
    """File picker (tkinter). Returns '' if cancelled."""
    if tk is not None and filedialog is not None:
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select SEM Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All Files", "*.*")]
        )
        root.destroy()
        return file_path or ""
    return input("Enter full path to SEM image (blank to cancel): ").strip()


def _ask_float(prompt: str) -> float:
    """Float input dialog (tkinter)."""
    if tk is not None and simpledialog is not None:
        root = tk.Tk()
        root.withdraw()
        val = simpledialog.askfloat("Input", prompt)
        root.destroy()
        return val
    return float(input(f"{prompt} ").strip())


def _draw_marker(img: np.ndarray, pt: tuple[int, int], marker_size=9, thickness=1) -> None:
    cv2.drawMarker(
        # red marker
        img, pt, (0, 0, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=marker_size,
        thickness=thickness,
        line_type=cv2.LINE_AA
    )


def _draw_line(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], thickness=2) -> None:
    # Yellow (BGR)
    cv2.line(img, p1, p2, (0, 255, 255), thickness, lineType=cv2.LINE_AA)


def _draw_text(img: np.ndarray, text: str, org: tuple[int, int],
               scale=0.45, thickness=1, color=(255, 255, 0)) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _midpoint(p1: tuple[int, int], p2: tuple[int, int]) -> tuple[int, int]:
    return (int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2))


def _initial_window_size(img_w: int, img_h: int, max_w=1400, max_h=900) -> tuple[int, int]:
    """Reasonable initial size without knowing monitor resolution."""
    scale = min(max_w / img_w, max_h / img_h, 1.0)
    return int(img_w * scale), int(img_h * scale)


# -----------------------------
# Letterbox viewport for aspect-ratio-preserving display
# -----------------------------
class LetterboxViewport:
    """
    Maintains a letterboxed (padded) display to keep aspect ratio when window resizes.
    Provides mapping from canvas coords -> image coords.
    """
    def __init__(self):
        self.scale = 1.0
        self.offx = 0
        self.offy = 0
        self.disp_w = 0
        self.disp_h = 0

    def render(self, img_bgr: np.ndarray, canvas_w: int, canvas_h: int) -> np.ndarray:
        ih, iw = img_bgr.shape[:2]
        canvas_w = max(1, int(canvas_w))
        canvas_h = max(1, int(canvas_h))

        s = min(canvas_w / iw, canvas_h / ih)
        disp_w = max(1, int(round(iw * s)))
        disp_h = max(1, int(round(ih * s)))

        offx = (canvas_w - disp_w) // 2
        offy = (canvas_h - disp_h) // 2

        resized = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[offy:offy + disp_h, offx:offx + disp_w] = resized

        self.scale = s
        self.offx = offx
        self.offy = offy
        self.disp_w = disp_w
        self.disp_h = disp_h

        return canvas

    def canvas_to_image(self, x: int, y: int, img_w: int, img_h: int):
        """Map canvas coords -> image coords; None if click is in padding area."""
        x = int(x)
        y = int(y)
        if not (self.offx <= x < self.offx + self.disp_w and self.offy <= y < self.offy + self.disp_h):
            return None

        ix = (x - self.offx) / self.scale
        iy = (y - self.offy) / self.scale

        ix = int(round(ix))
        iy = int(round(iy))

        if 0 <= ix < img_w and 0 <= iy < img_h:
            return (ix, iy)
        return None


def _get_canvas_size(win_name: str, fallback_w: int, fallback_h: int) -> tuple[int, int]:
    """Get drawable area size for an OpenCV window. Uses getWindowImageRect when available."""
    try:
        _, _, w, h = cv2.getWindowImageRect(win_name)
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return fallback_w, fallback_h


def _window_is_open(win_name: str) -> bool:
    """Detect if user closed the OpenCV window."""
    try:
        return cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) >= 1
    except Exception:
        return True


# -----------------------------
# Main tool class
# -----------------------------
class SEMMeasureTool:
    MODE_FREE = 0
    MODE_VERTICAL = 1
    MODE_HORIZONTAL = 2

    MODE_NAMES = {0: "Free", 1: "Vertical", 2: "Horizontal"}

    GUIDE_SCALE = 0.42
    GUIDE_THICK = 1

    LABEL_SCALE = 0.50
    LABEL_THICK = 1

    def __init__(self, img_path: str):
        self.img_path = img_path
        self.file_dir = os.path.dirname(img_path)
        self.base_name, self.ext = os.path.splitext(os.path.basename(img_path))

        raw = imread_unicode(img_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Failed to read image (Unicode path issue or missing file): {img_path}")

        self.display_img = _ensure_bgr_for_display(raw)
        self.img_h, self.img_w = self.display_img.shape[:2]

        self.mm_per_px = None

        self.annotated = self.display_img.copy()
        self.preview = self.annotated.copy()
        self.active_p1 = None

        self.measurements = []

        self.viewports = {}

        # Measurement mode (buttons/keys update this)
        self.mode = self.MODE_FREE

        # Calibration mode (now selectable by buttons)
        self.calib_mode = self.MODE_VERTICAL

        # Calibration points
        self.calib_p1 = None
        self.calib_p2 = None
        self._calib_done = False

    def _get_viewport(self, win_name: str) -> LetterboxViewport:
        if win_name not in self.viewports:
            self.viewports[win_name] = LetterboxViewport()
        return self.viewports[win_name]

    def _constrain_p2(self, p1: tuple[int, int], p2_raw: tuple[int, int], mode: int) -> tuple[int, int]:
        x1, y1 = p1
        x2, y2 = p2_raw
        if mode == self.MODE_VERTICAL:
            return (x1, y2)
        if mode == self.MODE_HORIZONTAL:
            return (x2, y1)
        return (x2, y2)

    def _axis_px_dist(self, p1: tuple[int, int], p2: tuple[int, int], mode: int) -> float:
        """Pixel distance for calibration: axis-only for V/H, Euclidean for Free."""
        if mode == self.MODE_VERTICAL:
            return float(abs(p2[1] - p1[1]))
        if mode == self.MODE_HORIZONTAL:
            return float(abs(p2[0] - p1[0]))
        # Not used for calibration, but safe:
        return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    def _redraw_all_measurements(self) -> None:
        self.annotated = self.display_img.copy()
        for m in self.measurements:
            p1 = m["p1"]
            p2 = m["p2"]
            dist_mm = m["dist_mm"]
            _draw_marker(self.annotated, p1, marker_size=9, thickness=1)
            _draw_marker(self.annotated, p2, marker_size=9, thickness=1)
            _draw_line(self.annotated, p1, p2, thickness=1)

            mid = _midpoint(p1, p2)
            _draw_text(self.annotated, f"{dist_mm:.3f} mm",
                       (mid[0] + 5, mid[1] - 5),
                       scale=self.LABEL_SCALE, thickness=self.LABEL_THICK)

        self.preview = self.annotated.copy()

    # -----------------------------
    # Buttons
    # -----------------------------
    def _compute_buttons(self, canvas_w: int, canvas_h: int, items, btn_w=120, btn_h=34):
        """
        items: list of (mode:int, label:str)
        Returns list of dicts: {"mode":int, "x1":int,"y1":int,"x2":int,"y2":int,"label":str}
        Positioned top-right.
        """
        padding = 12
        gap = 8
        y1 = padding

        total_w = len(items) * btn_w + (len(items) - 1) * gap
        x_start = max(padding, canvas_w - padding - total_w)

        buttons = []
        x = x_start
        for mode, label in items:
            buttons.append({"mode": mode, "x1": x, "y1": y1, "x2": x + btn_w, "y2": y1 + btn_h, "label": label})
            x += btn_w + gap

        return buttons

    def _draw_buttons(self, canvas: np.ndarray, buttons, selected_mode: int):
        fill_normal = (50, 50, 50)
        fill_selected = (0, 140, 255)
        border = (220, 220, 220)
        text_color = (255, 255, 255)

        for b in buttons:
            selected = (b["mode"] == selected_mode)
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]

            cv2.rectangle(canvas, (x1, y1), (x2, y2), fill_selected if selected else fill_normal, thickness=-1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border, thickness=1)

            label = b["label"]
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            tx = x1 + (x2 - x1 - tw) // 2
            ty = y1 + (y2 - y1 + th) // 2
            cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 1, cv2.LINE_AA)

    def _hit_test_buttons(self, x: int, y: int, buttons):
        for b in buttons:
            if b["x1"] <= x <= b["x2"] and b["y1"] <= y <= b["y2"]:
                return b["mode"]
        return None
    
    # -----------------------------
    # Overlay Magnifier
    # -----------------------------
    def _overlay_magnifier(
        self,
        canvas: np.ndarray,
        src_img: np.ndarray,
        viewport: LetterboxViewport,
        mouse_canvas_xy: tuple[int, int],
        mouse_img_xy: tuple[int, int],
        zoom: float = 5.0,
        radius: int = 90,
    ) -> np.ndarray:
        """
        Draw a circular magnifier on `canvas` showing a zoomed view from `src_img`
        around `mouse_img_xy`. Magnifier is placed near the cursor but clamped
        within the canvas.

        - canvas: letterboxed display buffer (Hc x Wc x 3)
        - src_img: original-coordinate image buffer (Hi x Wi x 3), e.g. self.preview
        - viewport: current LetterboxViewport used for rendering
        - mouse_canvas_xy: (x,y) in canvas coordinates
        - mouse_img_xy: (x,y) in original image coordinates
        """
        if canvas is None or src_img is None:
            return canvas

        Hc, Wc = canvas.shape[:2]
        Hi, Wi = src_img.shape[:2]
        D = 2 * radius

        # If the canvas is too small for the magnifier, skip
        if Hc < D + 10 or Wc < D + 10:
            return canvas

        # Compute patch size in *image pixels* so that on-canvas magnification ≈ zoom factor
        # Full view scale = viewport.scale (canvas px per image px).
        s = max(float(viewport.scale), 1e-6)
        patch_side = int(round(D / (zoom * s)))
        patch_side = max(11, patch_side)
        if patch_side % 2 == 0:
            patch_side += 1

        half = patch_side // 2
        x, y = int(mouse_img_xy[0]), int(mouse_img_xy[1])

        x0, x1 = x - half, x + half + 1
        y0, y1 = y - half, y + half + 1

        # Crop with reflection padding if needed
        left_pad = max(0, -x0)
        top_pad = max(0, -y0)
        right_pad = max(0, x1 - Wi)
        bot_pad = max(0, y1 - Hi)

        cx0 = max(0, x0)
        cx1 = min(Wi, x1)
        cy0 = max(0, y0)
        cy1 = min(Hi, y1)

        patch = src_img[cy0:cy1, cx0:cx1].copy()
        if any(p > 0 for p in (top_pad, bot_pad, left_pad, right_pad)):
            patch = cv2.copyMakeBorder(
                patch, top_pad, bot_pad, left_pad, right_pad,
                borderType=cv2.BORDER_REFLECT_101
            )

        # Resize patch to magnifier diameter
        patch_big = cv2.resize(patch, (D, D), interpolation=cv2.INTER_LINEAR)

        # Draw crosshair at the magnifier center (helps precise pointing)
        cv2.line(patch_big, (radius, 0), (radius, D - 1), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(patch_big, (0, radius), (D - 1, radius), (255, 255, 255), 1, cv2.LINE_AA)

        # Decide magnifier placement near cursor (offset so it doesn't cover the point)
        mx, my = int(mouse_canvas_xy[0]), int(mouse_canvas_xy[1])
        cx = mx + radius + 20
        cy = my - radius - 20

        # Clamp center within canvas
        cx = min(max(radius + 5, cx), Wc - radius - 5)
        cy = min(max(radius + 5, cy), Hc - radius - 5)

        # ROI on canvas
        xA, xB = cx - radius, cx + radius
        yA, yB = cy - radius, cy + radius
        roi = canvas[yA:yB, xA:xB]

        # Circular mask
        mask = np.zeros((D, D), dtype=np.uint8)
        cv2.circle(mask, (radius, radius), radius, 255, -1, cv2.LINE_AA)

        # Composite magnifier into ROI
        roi[:] = np.where(mask[..., None] == 255, patch_big, roi)

        # Border + connector line
        cv2.circle(canvas, (cx, cy), radius, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (mx, my), (cx, cy), (0, 255, 255), 1, cv2.LINE_AA)

        return canvas

    # -----------------------------
    # Calibration (NOW: choose Vertical or Horizontal with buttons)
    # Returns: "ok" | "next" | "exit"
    # -----------------------------
    def calibrate_axis_selectable(self) -> str:
        win = "Calibration"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        init_w, init_h = _initial_window_size(self.img_w, self.img_h, max_w=1200, max_h=850)
        cv2.resizeWindow(win, init_w, init_h)

        viewport = self._get_viewport(win)

        frame_holder = [self.display_img.copy()]
        buttons_holder = [[]]

        zoom_active = [False]
        last_mouse_canvas = [(0, 0)]
        
        last_mouse_img_pt = [None]

        self._calib_done = False
        self.calib_p1 = None
        self.calib_p2 = None

        # default calibration mode
        self.calib_mode = self.MODE_VERTICAL

        instructions = [
            "Calibration:",
            "  Choose Vertical or Horizontal (buttons).",
            "  1) Left-click FIRST point (P1).",
            "  2) Move mouse; left-click SECOND point (P2) (constrained by mode).",
            "  Keys: v=Vertical, h=Horizontal, c=cancel P1, n=next image, ESC=exit program"
        ]

        def redraw_preview(mouse_img_pt=None):
            tmp = self.display_img.copy()

            if self.calib_p1 is not None:
                _draw_marker(tmp, self.calib_p1, marker_size=9, thickness=1)
                x1, y1 = self.calib_p1

                # guide line depending on calib_mode
                if self.calib_mode == self.MODE_VERTICAL:
                    cv2.line(tmp, (x1, 0), (x1, self.img_h - 1), (0, 200, 200), 1, cv2.LINE_AA)
                elif self.calib_mode == self.MODE_HORIZONTAL:
                    cv2.line(tmp, (0, y1), (self.img_w - 1, y1), (0, 200, 200), 1, cv2.LINE_AA)

                if mouse_img_pt is not None and self.calib_p2 is None:
                    p2 = self._constrain_p2(self.calib_p1, mouse_img_pt, self.calib_mode)
                    _draw_marker(tmp, p2, marker_size=9, thickness=1)
                    _draw_line(tmp, self.calib_p1, p2, thickness=1)

            frame_holder[0] = tmp

        def on_mouse(event, x, y, flags, param):
            last_mouse_canvas[0] = (int(x), int(y))
            img_pt_for_zoom = viewport.canvas_to_image(x, y, self.img_w, self.img_h)
            if img_pt_for_zoom is not None:
                last_mouse_img_pt[0] = img_pt_for_zoom

            # Right button hold toggles magnifier
            if event == cv2.EVENT_RBUTTONDOWN:
                zoom_active[0] = True
                return
            if event == cv2.EVENT_RBUTTONUP:
                zoom_active[0] = False
                return
            # First: button clicks (canvas coords)
            if event == cv2.EVENT_LBUTTONDOWN:
                hit = self._hit_test_buttons(x, y, buttons_holder[0])
                if hit is not None:
                    self.calib_mode = hit
                    redraw_preview(last_mouse_img_pt[0])
                    return

            img_pt = viewport.canvas_to_image(x, y, self.img_w, self.img_h)
            if img_pt is None:
                return

            if event == cv2.EVENT_LBUTTONDOWN:
                if self.calib_p1 is None:
                    self.calib_p1 = img_pt
                    redraw_preview(img_pt)
                elif self.calib_p2 is None:
                    self.calib_p2 = self._constrain_p2(self.calib_p1, img_pt, self.calib_mode)

                    px_dist = self._axis_px_dist(self.calib_p1, self.calib_p2, self.calib_mode)
                    if px_dist <= 0:
                        self.calib_p2 = None
                        return

                    real_mm = _ask_float("Enter real-world length of this segment (mm):")
                    if real_mm is None or not np.isfinite(real_mm) or real_mm <= 0:
                        self.calib_p1 = None
                        self.calib_p2 = None
                        redraw_preview()
                        return

                    self.mm_per_px = float(real_mm) / float(px_dist)

                    tmp = self.display_img.copy()
                    _draw_marker(tmp, self.calib_p1, marker_size=9, thickness=1)
                    _draw_marker(tmp, self.calib_p2, marker_size=9, thickness=1)
                    _draw_line(tmp, self.calib_p1, self.calib_p2, thickness=1)

                    msg = f"Scale: {self.mm_per_px:.6f} mm/px   (px={px_dist:.1f}, mm={real_mm:.3f})"
                    _draw_text(tmp, msg, (20, 30), scale=self.GUIDE_SCALE, thickness=self.GUIDE_THICK)

                    frame_holder[0] = tmp
                    self._calib_done = True

            elif event == cv2.EVENT_MOUSEMOVE:
                last_mouse_img_pt[0] = img_pt
                if self.calib_p1 is not None and self.calib_p2 is None:
                    redraw_preview(img_pt)

        cv2.setMouseCallback(win, on_mouse)

        while True:
            if not _window_is_open(win):
                cv2.destroyWindow(win)
                return "exit"

            cw, ch = _get_canvas_size(win, fallback_w=init_w, fallback_h=init_h)
            canvas = viewport.render(frame_holder[0], cw, ch)

            if zoom_active[0] and last_mouse_img_pt[0] is not None:
                canvas = self._overlay_magnifier(
                    canvas=canvas,
                    src_img=frame_holder[0],   # current calibration preview in image coords
                    viewport=viewport,
                    mouse_canvas_xy=last_mouse_canvas[0],
                    mouse_img_xy=last_mouse_img_pt[0],
                    zoom=5.0,
                    radius=90,
                )

            # draw buttons (Vertical/Horizontal)
            btn_items = [(self.MODE_VERTICAL, "Vertical"), (self.MODE_HORIZONTAL, "Horizontal")]
            buttons = self._compute_buttons(cw, ch, btn_items, btn_w=140, btn_h=34)
            buttons_holder[0] = buttons
            self._draw_buttons(canvas, buttons, self.calib_mode)

            # instructions
            y0 = 70
            for i, line in enumerate(instructions):
                _draw_text(canvas, line, (20, y0 + 20 * i),
                           scale=self.GUIDE_SCALE, thickness=self.GUIDE_THICK)

            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF

            if key == 27:  # ESC
                cv2.destroyWindow(win)
                return "exit"

            if key == ord('n'):
                cv2.destroyWindow(win)
                return "next"

            if key == ord('c') and not self._calib_done:
                self.calib_p1 = None
                self.calib_p2 = None
                frame_holder[0] = self.display_img.copy()

            if key == ord('v'):
                self.calib_mode = self.MODE_VERTICAL
                redraw_preview(last_mouse_img_pt[0])

            if key == ord('h'):
                self.calib_mode = self.MODE_HORIZONTAL
                redraw_preview(last_mouse_img_pt[0])

            if self._calib_done:
                cv2.destroyWindow(win)
                return "ok"

    # -----------------------------
    # Measurement loop
    # Returns: "next" | "exit"
    # -----------------------------
    def run_measurement_loop(self) -> str:
        if self.mm_per_px is None:
            return "next"

        win = "SEM Measure Tool"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        init_w, init_h = _initial_window_size(self.img_w, self.img_h, max_w=1600, max_h=950)
        cv2.resizeWindow(win, init_w, init_h)

        viewport = self._get_viewport(win)

        buttons_holder = [[]]
        zoom_active = [False]
        last_mouse_canvas = [(0, 0)]
        last_mouse_img_pt = [None]

        instructions = [
            "Controls:",
            "  Click buttons (top-right) or press keys: f=Free, v=Vertical, h=Horizontal",
            "  Left click: pick 2 points per measurement",
            "  c = cancel current first point (P1)",
            "  u = undo last completed measurement",
            "  Enter or q = SAVE and load NEW image",
            "  n = load NEW image without saving",
            "  ESC = exit program"
        ]

        def update_preview_with_mouse(img_pt):
            if self.active_p1 is None or img_pt is None:
                return

            p2 = self._constrain_p2(self.active_p1, img_pt, self.mode)
            dx = p2[0] - self.active_p1[0]
            dy = p2[1] - self.active_p1[1]
            dist_px = math.hypot(dx, dy)
            dist_mm = dist_px * self.mm_per_px

            tmp = self.annotated.copy()
            _draw_marker(tmp, self.active_p1, marker_size=9, thickness=1)
            _draw_marker(tmp, p2, marker_size=9, thickness=1)
            _draw_line(tmp, self.active_p1, p2, thickness=1)

            mid = _midpoint(self.active_p1, p2)
            _draw_text(tmp, f"{dist_mm:.3f} mm",
                       (mid[0] + 5, mid[1] - 5),
                       scale=self.LABEL_SCALE, thickness=self.LABEL_THICK)
            self.preview = tmp

        def on_mouse(event, x, y, flags, param):
            # Track mouse for magnifier
            last_mouse_canvas[0] = (int(x), int(y))
            img_pt_for_zoom = viewport.canvas_to_image(x, y, self.img_w, self.img_h)
            if img_pt_for_zoom is not None:
                last_mouse_img_pt[0] = img_pt_for_zoom

            # Right button hold toggles magnifier
            if event == cv2.EVENT_RBUTTONDOWN:
                zoom_active[0] = True
                return
            if event == cv2.EVENT_RBUTTONUP:
                zoom_active[0] = False
                return

            # Button click (canvas coords)
            if event == cv2.EVENT_LBUTTONDOWN:
                hit_mode = self._hit_test_buttons(x, y, buttons_holder[0])
                if hit_mode is not None:
                    self.mode = hit_mode
                    img_pt_now = viewport.canvas_to_image(x, y, self.img_w, self.img_h)
                    update_preview_with_mouse(img_pt_now)
                    return

            img_pt = viewport.canvas_to_image(x, y, self.img_w, self.img_h)
            if img_pt is None:
                return

            if event == cv2.EVENT_LBUTTONDOWN:
                if self.active_p1 is None:
                    self.active_p1 = img_pt
                    self.preview = self.annotated.copy()
                    _draw_marker(self.preview, self.active_p1, marker_size=9, thickness=1)
                else:
                    p2 = self._constrain_p2(self.active_p1, img_pt, self.mode)
                    dx = p2[0] - self.active_p1[0]
                    dy = p2[1] - self.active_p1[1]
                    dist_px = math.hypot(dx, dy)
                    dist_mm = dist_px * self.mm_per_px

                    self.measurements.append({
                        "p1": self.active_p1,
                        "p2": p2,
                        "dist_px": dist_px,
                        "dist_mm": dist_mm,
                        "mode": self.MODE_NAMES.get(self.mode, str(self.mode))
                    })

                    _draw_marker(self.annotated, self.active_p1, marker_size=9, thickness=1)
                    _draw_marker(self.annotated, p2, marker_size=9, thickness=1)
                    _draw_line(self.annotated, self.active_p1, p2, thickness=1)

                    mid = _midpoint(self.active_p1, p2)
                    _draw_text(self.annotated, f"{dist_mm:.3f} mm",
                               (mid[0] + 5, mid[1] - 5),
                               scale=self.LABEL_SCALE, thickness=self.LABEL_THICK)

                    self.active_p1 = None
                    self.preview = self.annotated.copy()

            elif event == cv2.EVENT_MOUSEMOVE:
                if self.active_p1 is not None:
                    update_preview_with_mouse(img_pt)

        cv2.setMouseCallback(win, on_mouse)

        while True:
            if not _window_is_open(win):
                cv2.destroyWindow(win)
                return "exit"

            cw, ch = _get_canvas_size(win, fallback_w=init_w, fallback_h=init_h)
            canvas = viewport.render(self.preview, cw, ch)

            if zoom_active[0] and last_mouse_img_pt[0] is not None:
                canvas = self._overlay_magnifier(
                    canvas=canvas,
                    src_img=self.preview,      # current preview in image coords
                    viewport=viewport,
                    mouse_canvas_xy=last_mouse_canvas[0],
                    mouse_img_xy=last_mouse_img_pt[0],
                    zoom=5.0,
                    radius=90,
                )

            # Mode buttons (Free/Vertical/Horizontal)
            btn_items = [(self.MODE_FREE, "Free"), (self.MODE_VERTICAL, "Vertical"), (self.MODE_HORIZONTAL, "Horizontal")]
            buttons = self._compute_buttons(cw, ch, btn_items, btn_w=120, btn_h=34)
            buttons_holder[0] = buttons
            self._draw_buttons(canvas, buttons, self.mode)

            hud = (f"Mode: {self.MODE_NAMES.get(self.mode)} | "
                   f"Scale: {self.mm_per_px:.6f} mm/px | "
                   f"Measurements: {len(self.measurements)}")
            _draw_text(canvas, hud, (20, 30), scale=self.GUIDE_SCALE, thickness=self.GUIDE_THICK)

            y0 = 70
            for i, line in enumerate(instructions):
                _draw_text(canvas, line, (20, y0 + 20 * i),
                           scale=self.GUIDE_SCALE, thickness=self.GUIDE_THICK)

            cv2.imshow(win, canvas)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('f'):
                self.mode = self.MODE_FREE
            elif key == ord('v'):
                self.mode = self.MODE_VERTICAL
            elif key == ord('h'):
                self.mode = self.MODE_HORIZONTAL

            if key == ord('c'):
                if self.active_p1 is not None:
                    self.active_p1 = None
                    self.preview = self.annotated.copy()

            if key == ord('u'):
                if self.active_p1 is not None:
                    self.active_p1 = None
                    self.preview = self.annotated.copy()
                else:
                    if len(self.measurements) > 0:
                        self.measurements.pop()
                        self._redraw_all_measurements()

            if key in (13, 10, ord('q')):
                self._save_outputs()
                cv2.destroyWindow(win)
                return "next"

            if key == ord('n'):
                cv2.destroyWindow(win)
                return "next"

            if key == 27:
                cv2.destroyWindow(win)
                return "exit"

    # -----------------------------
    # Saving outputs
    # -----------------------------
    def _save_outputs(self) -> None:
        out_img = os.path.join(self.file_dir, f"{self.base_name}_measured{self.ext}")
        ok = imwrite_unicode(out_img, self.annotated)
        if not ok:
            raise RuntimeError(f"Failed to save annotated image to: {out_img}")
        print(f"Annotated image saved: {out_img}")

        out_csv = os.path.join(self.file_dir, f"{self.base_name}_measurements_mm.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["index", "mode", "p1_x", "p1_y", "p2_x", "p2_y", "dist_px", "dist_mm"])
            for i, m in enumerate(self.measurements, start=1):
                p1 = m["p1"]
                p2 = m["p2"]
                w.writerow([i, m["mode"], p1[0], p1[1], p2[0], p2[1],
                            f"{m['dist_px']:.6f}", f"{m['dist_mm']:.6f}"])

        print(f"Measurements CSV saved: {out_csv}")
        print(f"Total measurements: {len(self.measurements)}")


def main():
    while True:
        img_path = _ask_open_file()
        if not img_path:
            break

        try:
            tool = SEMMeasureTool(img_path)
        except Exception as e:
            print(f"Failed to open image: {e}")
            continue

        status = tool.calibrate_axis_selectable()
        if status == "exit":
            break
        if status == "next":
            continue

        status2 = tool.run_measurement_loop()
        if status2 == "exit":
            break

    cv2.destroyAllWindows()
    print("Program ended.")


if __name__ == "__main__":
    main()
