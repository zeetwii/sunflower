#!/usr/bin/env python3
"""
Segmentation & tracking demo (OpenCV + USB webcam)
==================================================

Shows four classic segmentation approaches on a live camera feed and lets you
click any segment to track it from frame to frame.

  1  Contour segmentation  Canny edges -> morphological closing -> external contours
  2  K-Means clustering    pixels clustered in Lab colour (+ optional x/y) space;
                           each connected blob of a cluster becomes a segment
  3  Watershed             Otsu threshold -> distance transform -> markers -> cv2.watershed
  4  Multi-Otsu            histogram split into N classes by maximising between-class
                           variance; on lightness only, or per channel (BGR / Lab) with
                           the per-channel classes combined; each connected blob of a
                           class becomes a segment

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

Gimbal (pan/tilt)
-----------------
Press g to switch the pan/tilt gimbal (../panTilt/panTilt.py) on or off. While
it is on and a target is being tracked, the gimbal turns the camera to keep the
target in the centre of the frame. The pixel offset of the target from the
centre is turned into an angle with the camera's field of view (--hfov), and
the gimbal moves towards it at a speed proportional to that angle (--gimbal-gain).
When the target is lost, the gimbal holds still. If the servo hardware can't be
found, the gimbal runs in simulation: the angles are shown on screen only.
If the camera turns the wrong way, use --invert-pan / --invert-tilt.

Keys
----
  1 / 2 / 3 / 4  choose method              m or TAB      cycle methods
  left click     track the segment          right click / c   stop tracking
  g              gimbal on / off            r             re-centre gimbal
  d              toggle debug panel         o             toggle filled overlay
  f              mirror image               space         pause / resume
  s              save screenshot            h             toggle help
  q / ESC        quit

Parameters (Canny thresholds, K, minimum area, watershed and Multi-Otsu
settings) are live sliders in the "Controls" window.

Install:  pip install opencv-python numpy
Run:      python segmentation_tracker.py                 # first webcam
          python segmentation_tracker.py --source 1      # second webcam
          python segmentation_tracker.py --backend dshow # faster open on Windows
          python segmentation_tracker.py --source clip.mp4
          python segmentation_tracker.py --gimbal         # start with the gimbal on
"""

import argparse
import collections
import os
import sys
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
    "Multi-Otsu histogram",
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


def regions_from_labels(labels, n_labels, lab, min_area):
    """Split a per-pixel class map into segments: each connected blob of a class
    that is at least min_area pixels becomes a Region (largest first)."""
    counts = np.bincount(labels.ravel(), minlength=n_labels)
    cand = []
    for k in range(n_labels):
        if counts[k] < min_area:      # the whole class is too small: skip the CC pass
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(
            (labels == k).astype(np.uint8), connectivity=4)
        for j in range(1, n):
            area = stats[j, cv2.CC_STAT_AREA]
            if area >= min_area:
                cand.append((area, k, cc, j))
    cand.sort(key=lambda t: t[0], reverse=True)

    regions = []
    for _, k, cc, j in cand[:MAX_REGIONS]:
        r = region_from_mask((cc == j).astype(np.uint8) * 255, lab, label=k)
        if r is not None:
            regions.append(r)
    return regions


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
    mo_classes: int = 3     # Multi-Otsu: classes per channel
    mo_space: int = 0       # Multi-Otsu: 0 lightness only, 1 per-channel BGR, 2 per-channel Lab


TRACKBARS = [  # label, attribute, max value
    ("Canny low", "canny_lo", 255),
    ("Canny high", "canny_hi", 255),
    ("K clusters", "k", 12),
    ("KM xy weight", "spatial", 20),
    ("Min area", "min_area", 3000),
    ("WS fg %", "ws_fg", 90),
    ("WS 0auto 1lt 2dk", "ws_polarity", 2),
    ("MO classes", "mo_classes", 5),
    ("MO 0L 1BGR 2Lab", "mo_space", 2),
]


def create_controls(p):
    cv2.namedWindow(WIN_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_CTRL, 460, 380)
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
    p.mo_classes = max(2, p.mo_classes)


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
        regions = regions_from_labels(labels, p.k, lab, p.min_area)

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
# Method 4: Multi-Otsu histogram thresholding
# --------------------------------------------------------------------------- #
def multi_otsu(hist, classes):
    """Thresholds that split a histogram into `classes` classes with maximum
    between-class variance (Otsu's criterion generalised to N classes).

    Exhaustive search is O(L^(classes-1)); this uses dynamic programming instead,
    O(classes * L^2). Between-class variance = sum_k S_k^2 / W_k - const, where
    W_k is a class's probability mass and S_k its first moment, so the score is a
    sum of per-class terms and splits into optimal sub-problems.

    Returns the sorted cut points c_1 < ... < c_{classes-1}: a value v belongs to
    class #{c_i <= v}, i.e. np.digitize(v, cuts)."""
    L = len(hist)
    p = hist.astype(np.float64)
    p /= max(p.sum(), 1.0)
    W = np.concatenate([[0.0], np.cumsum(p)])                 # W[j] = mass of bins [0, j)
    S = np.concatenate([[0.0], np.cumsum(p * np.arange(L))])  # S[j] = moment of bins [0, j)

    dW = W[None, :] - W[:, None]   # [a, b] -> class holding bins [a, b)
    dS = S[None, :] - S[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(np.greater(dW, 1e-12), dS * dS / dW, 0.0)
    score[np.tril_indices(L + 1)] = -np.inf    # a class must span at least one bin

    best = score[0].copy()   # best[b]: best score for bins [0, b) using c classes
    back = []
    for _ in range(classes - 1):
        cand = best[:, None] + score           # previous classes end at a, new one is [a, b)
        arg = cand.argmax(0)
        best = cand[arg, np.arange(L + 1)]
        back.append(arg)

    cuts, b = [], L
    for arg in reversed(back):
        b = int(arg[b])
        cuts.append(b)
    return np.array(sorted(cuts), np.float64)


class MultiOtsuSegmenter:
    debug_title = "Multi-Otsu: pixels painted with their class mean + histograms"

    # name, channel draw colours (BGR)
    SPACES = [
        ("L", [(255, 255, 255)]),
        ("BGR", [(255, 80, 80), (80, 255, 80), (80, 80, 255)]),
        ("Lab", [(255, 255, 255), (200, 80, 255), (80, 220, 255)]),
    ]
    SMOOTH = 0.6   # weight of last frame's thresholds (steadier classes -> steadier tracking)

    def __init__(self):
        self.cuts = None
        self.cfg = None

    def __call__(self, bgr, lab, p):
        h, w = lab.shape[:2]
        n_cls = p.mo_classes
        space = min(p.mo_space, len(self.SPACES) - 1)

        if space == 0:
            chans = [lab[:, :, 0]]                      # Lab L* = perceptual lightness
        elif space == 1:
            chans = cv2.split(cv2.GaussianBlur(bgr, (5, 5), 0))
        else:
            chans = cv2.split(lab)

        hists = [np.bincount(c.ravel(), minlength=256).astype(np.float64) for c in chans]
        cuts = [multi_otsu(hst, n_cls) for hst in hists]

        # Thresholds jitter a little from frame to frame; smoothing them keeps the
        # class boundaries (and so the segments) stable while tracking.
        cfg = (space, n_cls)
        if self.cfg == cfg and self.cuts is not None:
            cuts = [self.SMOOTH * o + (1 - self.SMOOTH) * c for o, c in zip(self.cuts, cuts)]
        self.cuts, self.cfg = cuts, cfg

        # Classify each channel with a lookup table, then combine per-channel
        # classes into one label: label = c0 + n*c1 + n^2*c2.
        levels = np.arange(256)
        labels = np.zeros((h, w), np.int32)
        mul = 1
        for c, ct in zip(chans, cuts):
            lut = np.digitize(levels, ct).astype(np.int32)
            labels += lut[c] * mul
            mul *= n_cls
        n_labels = mul                         # <= 5^3 = 125, fits in uint8
        labels = cv2.medianBlur(labels.astype(np.uint8), 5)

        regions = regions_from_labels(labels, n_labels, lab, p.min_area)
        return regions, self._debug(bgr, labels, n_labels, hists, cuts, space)

    def _debug(self, bgr, labels, n_labels, hists, cuts, space):
        h, w = labels.shape
        flat = labels.ravel()
        cnt = np.maximum(np.bincount(flat, minlength=n_labels), 1)
        px = bgr.reshape(-1, 3).astype(np.float64)
        means = np.stack([np.bincount(flat, px[:, i], n_labels) / cnt for i in range(3)], 1)
        debug = means.astype(np.uint8)[labels]

        # Upscale so the histogram strip isn't drawn at 1 px per bin.
        debug = cv2.resize(debug, (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        H, W = debug.shape[:2]
        sh = max(40, H // 4)
        y0 = H - sh
        debug[y0:] = (debug[y0:] * 0.25).astype(np.uint8)
        xs = np.linspace(0, W - 1, 256)
        _, cols = self.SPACES[space]
        for hst, ct, col in zip(hists, cuts, cols):
            v = np.sqrt(hst)                   # sqrt so small peaks stay visible
            v = v / max(v.max(), 1e-9)
            pts = np.stack([xs, H - 2 - v * (sh - 6)], 1).astype(np.int32)
            cv2.polylines(debug, [pts], False, col, 1, cv2.LINE_AA)
            for t in ct:
                x = int(round(t * (W - 1) / 255))
                cv2.line(debug, (x, y0), (x, H - 1), col, 1)
        return debug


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
# Gimbal: keeps the tracked target in the centre of the frame
# --------------------------------------------------------------------------- #
def load_pantilt_class():
    """Import PanTilt from ../panTilt/panTilt.py (only when the gimbal is first used,
    so the demo still runs on machines without the servo libraries)."""
    here = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.normpath(os.path.join(here, "..", "panTilt"))
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from panTilt import PanTilt
    return PanTilt


class Gimbal:
    PAN_CENTER, TILT_CENTER = 135.0, 90.0   # match PanTilt's servo centres
    PAN_MIN, PAN_MAX = 0.0, 270.0
    TILT_MIN, TILT_MAX = 30.0, 140.0        # PanTilt's defaults (camera clearance)
    DEADBAND = 0.03                          # ignore offsets under 3 % of the frame
    MAX_SPEED = 120.0                        # deg/s cap, so the servos don't whip around

    def __init__(self, hfov, gain, invert_pan, invert_tilt):
        self.hfov = hfov
        self.gain = gain                     # 1/s: deg/s commanded per deg of error
        self.pan_sign = -1.0 if invert_pan else 1.0
        self.tilt_sign = -1.0 if invert_tilt else 1.0
        self.enabled = False
        self.hw = None
        self.sim = True
        self.error = ""
        self.pan, self.tilt = self.PAN_CENTER, self.TILT_CENTER
        self.at_limit = False

    def _ensure_hw(self):
        if self.hw is not None or self.error:
            return
        try:
            self.hw = load_pantilt_class()()
            self.sim = bool(getattr(self.hw, "simulationMode", True))
            if not self.sim:   # use the hardware's own tilt limits if it has them
                self.TILT_MIN = float(getattr(self.hw, "minTiltAngle", self.TILT_MIN))
                self.TILT_MAX = float(getattr(self.hw, "maxTiltAngle", self.TILT_MAX))
        except Exception as e:     # missing file, import error, ...
            print(f"Gimbal unavailable ({e}); simulating.")
            self.error = str(e)
            self.hw, self.sim = None, True

    def toggle(self):
        self.enabled = not self.enabled
        if self.enabled:
            self._ensure_hw()
        return self.enabled

    def _send(self):
        # In simulation PanTilt prints every call, so skip it: the HUD shows the angles.
        if self.hw is not None and not self.sim:
            self.hw.panTiltAbsolute(self.pan, self.tilt)

    def recenter(self):
        self.pan, self.tilt = self.PAN_CENTER, self.TILT_CENTER
        self.at_limit = False
        if self.enabled:
            self._send()

    def update(self, tracker, frame_shape, mirrored, dt):
        """Call once per new frame. Moves towards the target if it is currently seen."""
        if not (self.enabled and tracker.active and tracker.region is not None):
            return
        h, w = frame_shape
        # Offset of the target from the centre, as a fraction of the frame (-0.5..0.5).
        ex = tracker.pos[0] / w - 0.5
        ey = tracker.pos[1] / h - 0.5
        if mirrored:          # the displayed image is flipped; the camera isn't
            ex = -ex
        if abs(ex) < self.DEADBAND:
            ex = 0.0
        if abs(ey) < self.DEADBAND:
            ey = 0.0
        if ex == 0.0 and ey == 0.0:
            return

        # Pixel offset -> angle offset, using the field of view (small-angle approx).
        vfov = self.hfov * h / w
        err_pan, err_tilt = ex * self.hfov, ey * vfov

        # Proportional control on angular speed: move a fraction of the error each
        # frame. Scaling by dt keeps the response the same at any frame rate.
        dt = min(max(dt, 1e-3), 0.1)
        step_cap = self.MAX_SPEED * dt
        d_pan = float(np.clip(self.gain * err_pan * dt, -step_cap, step_cap))
        d_tilt = float(np.clip(self.gain * err_tilt * dt, -step_cap, step_cap))

        # Target right of centre -> pan right; target below centre -> tilt down.
        # Which way that is in servo degrees depends on how they're mounted.
        new_pan = self.pan - self.pan_sign * d_pan
        new_tilt = self.tilt + self.tilt_sign * d_tilt
        self.pan = float(np.clip(new_pan, self.PAN_MIN, self.PAN_MAX))
        self.tilt = float(np.clip(new_tilt, self.TILT_MIN, self.TILT_MAX))
        self.at_limit = self.pan != new_pan or self.tilt != new_tilt
        self._send()

    @property
    def status(self):
        if not self.enabled:
            return "gimbal off (g)"
        s = f"GIMBAL pan {self.pan:5.1f}  tilt {self.tilt:5.1f}"
        if self.sim:
            s += "  [SIM]"
        if self.at_limit:
            s += "  LIMIT"
        return s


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


def draw_hud(img, mode, fps, n_regions, tracker, gimbal, proc_size, show_help, flash, paused):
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

    gcol = (120, 255, 120) if gimbal.enabled else (200, 200, 200)
    (tw, _), _ = cv2.getTextSize(gimbal.status, FONT, 0.45, 1)
    cv2.putText(img, gimbal.status, (W - tw - 10, 44), FONT, 0.45, gcol, 1, cv2.LINE_AA)

    if show_help:
        lines = ["1-4 method   m/TAB cycle   click: track   right-click/c: stop",
                 "g gimbal on/off   r re-centre gimbal",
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
    ap.add_argument("--gimbal", action="store_true", help="start with the pan/tilt gimbal on")
    ap.add_argument("--hfov", type=float, default=60.0,
                    help="camera horizontal field of view in degrees (used to aim the gimbal)")
    ap.add_argument("--gimbal-gain", type=float, default=3.0,
                    help="gimbal speed per degree of error, 1/s (higher = snappier, "
                         "too high = oscillation)")
    ap.add_argument("--invert-pan", action="store_true", help="reverse the pan direction")
    ap.add_argument("--invert-tilt", action="store_true", help="reverse the tilt direction")
    return ap.parse_args()


def main():
    args = parse_args()
    cap, is_cam = open_capture(args)

    params = Params()
    segmenters = [ContourSegmenter(), KMeansSegmenter(), WatershedSegmenter(),
                  MultiOtsuSegmenter()]
    tracker = Tracker()
    state = UIState()
    state.mirror = is_cam and not args.no_mirror
    gimbal = Gimbal(args.hfov, args.gimbal_gain, args.invert_pan, args.invert_tilt)
    if args.gimbal:
        gimbal.toggle()

    cv2.namedWindow(WIN_MAIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN_MAIN, on_mouse, state)
    create_controls(params)

    disp = proc = None
    fps, t_prev, fails = 0.0, time.time(), 0
    t_frame = time.time()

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
            t_now = time.time()
            # Only steer from live camera frames (moving the gimbal can't re-aim a video file).
            if is_cam:
                gimbal.update(tracker, (ph, pw), state.mirror, t_now - t_frame)
            t_frame = t_now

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
        draw_hud(view, state.mode, fps, len(regions), tracker, gimbal, (pw, ph),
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
        elif ord("1") <= key < ord("1") + len(segmenters) or key in (ord("m"), 9):
            new_mode = ((state.mode + 1) % len(segmenters) if key in (ord("m"), 9)
                        else key - ord("1"))
            if new_mode != state.mode:
                state.mode = new_mode
                tracker.method_changed()
                state.flash(METHOD_NAMES[new_mode])
        elif key == ord("c"):
            tracker.stop()
        elif key == ord("g"):
            on = gimbal.toggle()
            msg = "Gimbal ON" if on else "Gimbal OFF"
            if on and gimbal.sim:
                msg += " (simulated: no servo hardware found)"
            state.flash(msg)
        elif key == ord("r"):
            gimbal.recenter()
            state.flash("Gimbal re-centred")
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