#!/usr/bin/env python3
"""
Segmentation & tracking demo (OpenCV + USB webcam)
==================================================

Shows three classic segmentation approaches on a live camera feed and lets you
click any segment to track it from frame to frame.

  1  Contour segmentation  Canny edges -> morphological closing -> external contours
  2  K-Means clustering    pixels clustered in Lab colour (+ optional x/y) space;
                           each connected blob of a cluster becomes a segment
  3  Watershed             Otsu threshold -> distance transform -> markers -> cv2.watershed

Tracking ("tracking by segmentation")
-------------------------------------
Click a segment to lock onto it. Every new frame is segmented again and the
target is re-associated with whichever new segment best matches it on:
  * distance from the predicted position (constant-velocity model)
  * overlap (IoU) with the previous frame's mask
  * mean colour (Lab)
  * size
These features don't depend on the method, so you can switch methods while
tracking and the tracker will try to re-acquire the same object. If no segment
matches, the tracker coasts on its velocity and widens its search window.

Keys
----
  1 / 2 / 3      choose method              m or TAB      cycle methods
  left click     track the segment          right click / c   stop tracking
  d              toggle debug panel         o             toggle filled overlay
  f              mirror image               space         pause / resume
  s              save screenshot            h             toggle help
  q / ESC        quit

Parameters (Canny thresholds, K, minimum area, watershed settings) are live
sliders in the "Controls" window.

Install:  pip install opencv-python numpy
Run:      python segmentation_tracker.py                 # first webcam
          python segmentation_tracker.py --source 1      # second webcam
          python segmentation_tracker.py --backend dshow # faster open on Windows
          python segmentation_tracker.py --source clip.mp4
"""

import argparse
import collections
import time
from dataclasses import dataclass

import cv2
import numpy as np

WIN_MAIN = "Segmentation demo"
WIN_CTRL = "Controls"
MAX_REGIONS = 60          # cap on segments per frame (keeps things fast and readable)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TARGET_COLOR = (0, 255, 255)   # yellow (BGR)

METHOD_NAMES = [
    "Contours (Canny edges)",
    "K-Means clustering",
    "Watershed",
]


def make_palette(n=64):
    """Distinct, stable colours using golden-ratio hue spacing."""
    cols = []
    for i in range(n):
        hue = int(((i * 0.618033988749895) % 1.0) * 180)
        hsv = np.uint8([[[hue, 200, 255]]])
        cols.append(tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]))
    return cols


PALETTE = make_palette()


# --------------------------------------------------------------------------- #
# Segments
# --------------------------------------------------------------------------- #
@dataclass
class Region:
    mask: np.ndarray        # uint8 0/255, processing resolution
    contour: np.ndarray     # outer contour, processing resolution
    area: float
    centroid: np.ndarray    # (x, y) float
    bbox: tuple             # x, y, w, h
    color: np.ndarray       # mean Lab colour
    label: int = -1         # cluster id (K-Means) for stable colouring


def find_contours(binary):
    # [-2] keeps this working on both OpenCV 3.x and 4.x
    return cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]


def region_from_mask(mask, lab, label=-1, contour=None):
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 0:
        return None
    if contour is None:
        cnts = find_contours(mask)
        if not cnts:
            return None
        contour = max(cnts, key=cv2.contourArea)
    centroid = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    color = np.array(cv2.mean(lab, mask=mask)[:3])
    return Region(mask, contour, float(m["m00"]), centroid,
                  cv2.boundingRect(contour), color, label)


# --------------------------------------------------------------------------- #
# Parameters / sliders
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    canny_lo: int = 50
    canny_hi: int = 150
    k: int = 5
    spatial: int = 0        # K-Means x/y weight (0 = colour only)
    min_area: int = 150     # pixels at processing resolution
    ws_fg: int = 40         # watershed: sure-foreground threshold, % of max distance
    ws_polarity: int = 0    # watershed: 0 auto, 1 bright objects, 2 dark objects


TRACKBARS = [  # label, attribute, max value
    ("Canny low", "canny_lo", 255),
    ("Canny high", "canny_hi", 255),
    ("K clusters", "k", 12),
    ("KM xy weight", "spatial", 20),
    ("Min area", "min_area", 3000),
    ("WS fg %", "ws_fg", 90),
    ("WS 0auto 1lt 2dk", "ws_polarity", 2),
]


def create_controls(p):
    cv2.namedWindow(WIN_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_CTRL, 460, 300)
    for name, attr, mx in TRACKBARS:
        cv2.createTrackbar(name, WIN_CTRL, getattr(p, attr), mx, lambda v: None)


def read_controls(p):
    for name, attr, _ in TRACKBARS:
        try:
            v = cv2.getTrackbarPos(name, WIN_CTRL)
        except cv2.error:       # Controls window was closed: keep last values
            return
        if v >= 0:
            setattr(p, attr, v)
    p.k = max(2, p.k)
    p.ws_fg = max(1, p.ws_fg)
    p.min_area = max(10, p.min_area)


# --------------------------------------------------------------------------- #
# Method 1: contour segmentation from edges
# --------------------------------------------------------------------------- #
class ContourSegmenter:
    debug_title = "Canny edges (grey = gaps closed by morphology)"

    def __call__(self, bgr, lab, p):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        lo, hi = sorted((p.canny_lo, p.canny_hi))
        edges = cv2.Canny(gray, lo, hi)

        # Edges are rarely closed loops, so bridge small gaps before finding contours.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        h, w = gray.shape
        max_area = 0.9 * h * w
        cnts = [c for c in find_contours(closed)
                if p.min_area <= cv2.contourArea(c) <= max_area]
        cnts.sort(key=cv2.contourArea, reverse=True)

        regions = []
        for c in cnts[:MAX_REGIONS]:
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [c], -1, 255, cv2.FILLED)
            r = region_from_mask(mask, lab, contour=c)
            if r is not None:
                regions.append(r)

        debug = np.zeros((h, w, 3), np.uint8)
        debug[closed > 0] = (90, 90, 90)
        debug[edges > 0] = (255, 255, 255)
        return regions, debug


# --------------------------------------------------------------------------- #
# Method 2: K-Means colour clustering
# --------------------------------------------------------------------------- #
class KMeansSegmenter:
    debug_title = "K-Means: pixels painted with their cluster centre"

    def __init__(self):
        self.centers = None
        self._grid = {}

    def _features(self, lab, spatial):
        h, w = lab.shape[:2]
        f = lab.reshape(-1, 3).astype(np.float32)
        if spatial <= 0:
            return f
        if (h, w) not in self._grid:
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            self._grid[(h, w)] = np.stack(
                [xs.ravel() / max(w - 1, 1), ys.ravel() / max(h - 1, 1)], 1) * 255.0
        return np.hstack([f, self._grid[(h, w)] * (spatial / 10.0)]).astype(np.float32)

    @staticmethod
    def _assign(f, centers):
        d = ((f * f).sum(1, keepdims=True) - 2.0 * f @ centers.T
             + (centers * centers).sum(1)[None, :])
        return d.argmin(1).astype(np.int32)

    def __call__(self, bgr, lab, p):
        h, w = lab.shape[:2]
        # Fit on a half-size image for speed, then label every pixel.
        small = cv2.resize(lab, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        fs = self._features(small, p.spatial)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

        if self.centers is not None and self.centers.shape == (p.k, fs.shape[1]):
            # Warm-start from last frame's centres: faster, and cluster ids stay
            # stable from frame to frame (so colours don't flicker).
            init = self._assign(fs, self.centers).reshape(-1, 1)
            _, _, centers = cv2.kmeans(fs, p.k, init, crit, 1, cv2.KMEANS_USE_INITIAL_LABELS)
        else:
            _, _, centers = cv2.kmeans(fs, p.k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        self.centers = centers

        labels = self._assign(self._features(lab, p.spatial), centers)
        labels = cv2.medianBlur(labels.reshape(h, w).astype(np.uint8), 5)

        # A cluster can be scattered across the image; each connected blob of a
        # cluster becomes its own clickable segment.
        cand = []
        for k in range(p.k):
            n, cc, stats, _ = cv2.connectedComponentsWithStats(
                (labels == k).astype(np.uint8), connectivity=4)
            for j in range(1, n):
                area = stats[j, cv2.CC_STAT_AREA]
                if area >= p.min_area:
                    cand.append((area, k, cc, j))
        cand.sort(key=lambda t: t[0], reverse=True)

        regions = []
        for _, k, cc, j in cand[:MAX_REGIONS]:
            r = region_from_mask((cc == j).astype(np.uint8) * 255, lab, label=k)
            if r is not None:
                regions.append(r)

        lab_c = np.clip(centers[:, :3], 0, 255).astype(np.uint8).reshape(-1, 1, 3)
        bgr_c = cv2.cvtColor(lab_c, cv2.COLOR_LAB2BGR).reshape(-1, 3)
        debug = bgr_c[labels]
        return regions, debug


# --------------------------------------------------------------------------- #
# Method 3: marker-based watershed
# --------------------------------------------------------------------------- #
class WatershedSegmenter:
    debug_title = "Watershed: distance transform + boundaries"

    def __call__(self, bgr, lab, p):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Decide which side of the Otsu threshold is "objects".
        # auto: assume the objects cover less of the frame than the background.
        if p.ws_polarity == 2 or (p.ws_polarity == 0 and cv2.countNonZero(th) > th.size // 2):
            th = cv2.bitwise_not(th)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opening = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)

        dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        h, w = gray.shape
        dmax = float(dist.max())
        if dmax <= 0:
            return [], np.zeros((h, w, 3), np.uint8)

        # Pixels far from any edge are certainly inside an object -> seeds.
        sure_fg = (dist >= (p.ws_fg / 100.0) * dmax).astype(np.uint8) * 255
        unknown = cv2.subtract(sure_bg, sure_fg)

        n, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1            # background = 1, seeds = 2..n
        markers[unknown == 255] = 0      # 0 = let watershed decide
        markers = cv2.watershed(bgr, markers.astype(np.int32))

        areas = np.bincount(markers.ravel().clip(0), minlength=n + 1)
        keep = [l for l in range(2, n + 1) if areas[l] >= p.min_area]
        keep.sort(key=lambda l: areas[l], reverse=True)

        regions = []
        for l in keep[:MAX_REGIONS]:
            r = region_from_mask((markers == l).astype(np.uint8) * 255, lab)
            if r is not None:
                regions.append(r)

        debug = cv2.applyColorMap(np.uint8(255 * dist / dmax), cv2.COLORMAP_JET)
        debug[sure_fg > 0] = (debug[sure_fg > 0] * 0.5 + 127).astype(np.uint8)
        debug[markers == -1] = (255, 255, 255)
        return regions, debug


# --------------------------------------------------------------------------- #
# Tracker: associates the chosen segment across frames
# --------------------------------------------------------------------------- #
def mask_iou(m1, b1, m2, b2):
    x0, y0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x1, y1 = min(b1[0] + b1[2], b2[0] + b2[2]), min(b1[1] + b1[3], b2[1] + b2[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    ux0, uy0 = min(b1[0], b2[0]), min(b1[1], b2[1])
    ux1, uy1 = max(b1[0] + b1[2], b2[0] + b2[2]), max(b1[1] + b1[3], b2[1] + b2[3])
    a = m1[uy0:uy1, ux0:ux1] > 0
    b = m2[uy0:uy1, ux0:ux1] > 0
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


class Tracker:
    MATCH_THRESHOLD = 2.5
    LOST_AFTER = 30   # frames without a match before we call it "lost"

    def __init__(self):
        self.active = False
        self.region = None
        self.trail = collections.deque(maxlen=80)
        self.lost = 0

    def start(self, r):
        self.active = True
        self.region = r
        self.pos = r.centroid.copy()
        self.vel = np.zeros(2)
        self.area = r.area
        self.color = r.color.copy()
        self.mask, self.bbox = r.mask, r.bbox
        self.lost = 0
        self.trail.clear()
        self.trail.append(tuple(self.pos))

    def stop(self):
        self.active = False
        self.region = None
        self.trail.clear()

    def method_changed(self):
        # Masks from another method aren't comparable; rely on position/colour/size.
        if self.active:
            self.mask = None
            self.region = None

    @property
    def status(self):
        if not self.active:
            return "click a segment to track it"
        if self.lost == 0:
            return "TRACKING"
        if self.lost < self.LOST_AFTER:
            return f"searching... ({self.lost})"
        return "LOST - still searching"

    def update(self, regions, frame_shape):
        if not self.active:
            return
        h, w = frame_shape
        diag = float(np.hypot(w, h))
        pred = self.pos + self.vel
        gate = min(0.12 + 0.03 * self.lost, 0.6)   # widen the search while lost

        best, best_cost = None, np.inf
        for r in regions:
            d = np.linalg.norm(r.centroid - pred) / diag
            if d > gate:
                continue
            size = abs(np.log(r.area / self.area))
            col = np.linalg.norm(r.color - self.color) / 60.0
            ov = mask_iou(self.mask, self.bbox, r.mask, r.bbox) if self.mask is not None else 0.5
            cost = 3.0 * d + 0.7 * size + 1.0 * col + 1.0 * (1.0 - ov)
            if cost < best_cost:
                best, best_cost = r, cost

        if best is not None and best_cost < self.MATCH_THRESHOLD:
            self.vel = 0.5 * self.vel + 0.5 * (best.centroid - self.pos)
            self.pos = best.centroid.copy()
            self.area = float(np.exp(0.7 * np.log(self.area) + 0.3 * np.log(best.area)))
            self.color = 0.8 * self.color + 0.2 * best.color
            self.mask, self.bbox = best.mask, best.bbox
            self.region = best
            self.lost = 0
            self.trail.append(tuple(self.pos))
        else:
            self.lost += 1
            self.region = None
            self.pos = np.clip(pred, [0, 0], [w - 1, h - 1])
            self.vel *= 0.7


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def put_label(img, text, org, scale=0.5, color=(255, 255, 255), bg=(0, 0, 0), thick=1):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), bg, -1)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def render(disp, regions, tracker, sxy, fill):
    H, W = disp.shape[:2]
    out = disp.copy()

    if regions and fill:
        ph, pw = regions[0].mask.shape
        ov = np.zeros((ph, pw, 3), np.uint8)
        for i, r in enumerate(regions):   # sorted big -> small, so small ones end on top
            ov[r.mask > 0] = PALETTE[(r.label if r.label >= 0 else i) % len(PALETTE)]
        ov = cv2.resize(ov, (W, H), interpolation=cv2.INTER_NEAREST)
        m = ov.any(axis=2)
        out[m] = cv2.addWeighted(disp, 0.55, ov, 0.45, 0)[m]

    for i, r in enumerate(regions):
        col = PALETTE[(r.label if r.label >= 0 else i) % len(PALETTE)]
        pts = (r.contour.reshape(-1, 2) * sxy).astype(np.int32)
        cv2.polylines(out, [pts], True, col, 1, cv2.LINE_AA)

    if tracker.active:
        pts = [(int(x * sxy[0]), int(y * sxy[1])) for x, y in tracker.trail]
        for i in range(1, len(pts)):
            t = i / len(pts)
            cv2.line(out, pts[i - 1], pts[i], TARGET_COLOR, max(1, int(4 * t)), cv2.LINE_AA)

        cx, cy = int(tracker.pos[0] * sxy[0]), int(tracker.pos[1] * sxy[1])
        if tracker.region is not None:
            r = tracker.region
            cpts = (r.contour.reshape(-1, 2) * sxy).astype(np.int32)
            cv2.polylines(out, [cpts], True, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.polylines(out, [cpts], True, TARGET_COLOR, 3, cv2.LINE_AA)
            x, y, w, h = r.bbox
            p0 = (int(x * sxy[0]), int(y * sxy[1]))
            p1 = (int((x + w) * sxy[0]), int((y + h) * sxy[1]))
            cv2.rectangle(out, p0, p1, TARGET_COLOR, 1)
            put_label(out, f"TARGET  area={int(r.area)}px", (p0[0], max(15, p0[1] - 6)),
                      0.45, (0, 0, 0), TARGET_COLOR)
            cv2.drawMarker(out, (cx, cy), TARGET_COLOR, cv2.MARKER_CROSS, 18, 2)
        else:
            radius = int(0.12 * np.hypot(W, H) * (1 + 0.25 * tracker.lost) / 2)
            cv2.circle(out, (cx, cy), min(radius, max(W, H)), (0, 0, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(out, (cx, cy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
    return out


def draw_hud(img, mode, fps, n_regions, tracker, proc_size, show_help, flash, paused):
    H, W = img.shape[:2]
    bar = img[0:52].copy()
    cv2.rectangle(bar, (0, 0), (W, 52), (0, 0, 0), -1)
    img[0:52] = cv2.addWeighted(img[0:52], 0.4, bar, 0.6, 0)

    cv2.putText(img, f"[{mode + 1}] {METHOD_NAMES[mode]}", (10, 22), FONT, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA)
    info = f"{fps:4.1f} fps | {n_regions} segments | processing {proc_size[0]}x{proc_size[1]}"
    if paused:
        info += " | PAUSED"
    cv2.putText(img, info, (10, 44), FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    col = TARGET_COLOR if tracker.active and tracker.lost == 0 else \
        (0, 0, 255) if tracker.active else (200, 200, 200)
    (tw, _), _ = cv2.getTextSize(tracker.status, FONT, 0.55, 1)
    cv2.putText(img, tracker.status, (W - tw - 10, 22), FONT, 0.55, col, 1, cv2.LINE_AA)

    if show_help:
        lines = ["1/2/3 method   m/TAB cycle   click: track   right-click/c: stop",
                 "d debug   o fill   f mirror   space pause   s save   h help   q quit"]
        for i, line in enumerate(lines):
            put_label(img, line, (10, H - 12 - 20 * (len(lines) - 1 - i)), 0.45,
                      (230, 230, 230), (30, 30, 30))
    if flash:
        (tw, _), _ = cv2.getTextSize(flash, FONT, 0.6, 1)
        put_label(img, flash, ((W - tw) // 2, 80), 0.6, (0, 0, 0), (0, 220, 255))


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
class UIState:
    def __init__(self):
        self.mode = 0
        self.click = None
        self.clear = False
        self.fill = True
        self.debug = False
        self.mirror = True
        self.paused = False
        self.help = True
        self.flash_text = ""
        self.flash_until = 0.0

    def flash(self, text, secs=2.0):
        self.flash_text, self.flash_until = text, time.time() + secs


def on_mouse(event, x, y, flags, state):
    if event == cv2.EVENT_LBUTTONDOWN:
        state.click = (x, y)
    elif event == cv2.EVENT_RBUTTONDOWN:
        state.clear = True


def open_capture(args):
    backends = {
        "auto": cv2.CAP_ANY,
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY),
    }
    is_cam = args.source.isdigit()
    src = int(args.source) if is_cam else args.source
    cap = cv2.VideoCapture(src, backends[args.backend]) if is_cam else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source '{args.source}'. "
                         "Try --source 1 (or 2...) for another camera, or --backend dshow / v4l2.")
    if is_cam:
        if args.mjpg:   # many USB webcams only reach 30 fps at 720p+ in MJPG
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # lower latency where supported
    print(f"Opened '{args.source}' at {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    return cap, is_cam


def parse_args():
    ap = argparse.ArgumentParser(description="OpenCV segmentation + click-to-track demo")
    ap.add_argument("--source", default="0", help="camera index (0, 1, ...) or a video file path")
    ap.add_argument("--width", type=int, default=1280, help="requested camera width")
    ap.add_argument("--height", type=int, default=720, help="requested camera height")
    ap.add_argument("--display-width", type=int, default=800, help="width of the shown video")
    ap.add_argument("--proc-width", type=int, default=320,
                    help="width used for segmentation (smaller = faster)")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "dshow", "msmf", "v4l2", "avfoundation"])
    ap.add_argument("--mjpg", action="store_true", help="ask the camera for MJPG frames")
    ap.add_argument("--no-mirror", action="store_true", help="start un-mirrored")
    return ap.parse_args()


def main():
    args = parse_args()
    cap, is_cam = open_capture(args)

    params = Params()
    segmenters = [ContourSegmenter(), KMeansSegmenter(), WatershedSegmenter()]
    tracker = Tracker()
    state = UIState()
    state.mirror = is_cam and not args.no_mirror

    cv2.namedWindow(WIN_MAIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN_MAIN, on_mouse, state)
    create_controls(params)

    disp = proc = None
    fps, t_prev, fails = 0.0, time.time(), 0

    while True:
        new_frame = False
        if not state.paused or disp is None:
            ok, raw = cap.read()
            if not ok:
                if not is_cam:       # loop video files
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fails += 1
                if fails > 50:
                    print("Camera stopped delivering frames.")
                    break
                cv2.waitKey(10)
                continue
            fails = 0
            if state.mirror:
                raw = cv2.flip(raw, 1)
            h0, w0 = raw.shape[:2]
            W = args.display_width
            H = int(round(W * h0 / w0))
            disp = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
            pw = args.proc_width
            ph = int(round(pw * h0 / w0))
            proc = cv2.resize(raw, (pw, ph), interpolation=cv2.INTER_AREA)
            new_frame = True

        H, W = disp.shape[:2]
        ph, pw = proc.shape[:2]
        sxy = np.array([W / pw, H / ph])

        read_controls(params)
        lab = cv2.cvtColor(cv2.GaussianBlur(proc, (5, 5), 0), cv2.COLOR_BGR2LAB)
        seg = segmenters[state.mode]
        regions, debug = seg(proc, lab, params)

        if new_frame:
            tracker.update(regions, (ph, pw))

        # --- mouse ---
        if state.clear:
            state.clear = False
            if tracker.active:
                tracker.stop()
                state.flash("Tracking stopped")
        if state.click is not None:
            x, y = state.click
            state.click = None
            if x < W and y < H:
                px = int(np.clip(x / sxy[0], 0, pw - 1))
                py = int(np.clip(y / sxy[1], 0, ph - 1))
                hits = [r for r in regions if r.mask[py, px]]
                if hits:
                    tracker.start(min(hits, key=lambda r: r.area))
                    state.flash("Tracking selected segment")
                else:
                    state.flash("No segment there - try elsewhere or lower 'Min area'")

        # --- draw ---
        view = render(disp, regions, tracker, sxy, state.fill)
        now = time.time()
        dt = now - t_prev
        t_prev = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
        flash = state.flash_text if now < state.flash_until else ""
        draw_hud(view, state.mode, fps, len(regions), tracker, (pw, ph),
                 state.help, flash, state.paused)

        if state.debug:
            dbg = cv2.resize(debug, (W, H), interpolation=cv2.INTER_NEAREST)
            put_label(dbg, seg.debug_title, (10, 22), 0.55, (255, 255, 255), (0, 0, 0))
            view = np.hstack([view, dbg])

        cv2.imshow(WIN_MAIN, view)

        # --- keys ---
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("1"), ord("2"), ord("3")) or key in (ord("m"), 9):
            new_mode = (state.mode + 1) % 3 if key in (ord("m"), 9) else key - ord("1")
            if new_mode != state.mode:
                state.mode = new_mode
                tracker.method_changed()
                state.flash(METHOD_NAMES[new_mode])
        elif key == ord("c"):
            tracker.stop()
        elif key == ord("d"):
            state.debug = not state.debug
        elif key == ord("o"):
            state.fill = not state.fill
        elif key == ord("f"):
            state.mirror = not state.mirror
        elif key == ord(" "):
            state.paused = not state.paused
        elif key == ord("h"):
            state.help = not state.help
        elif key == ord("s"):
            fn = time.strftime("segdemo_%Y%m%d_%H%M%S.png")
            cv2.imwrite(fn, view)
            state.flash(f"Saved {fn}")

        try:
            if cv2.getWindowProperty(WIN_MAIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()