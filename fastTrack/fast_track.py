#!/usr/bin/env python3
"""
fast_track.py - fast multi-object tracking demo with OpenCV.

Detection modes (press 'm' to cycle):
  edges   Canny -> dilate + close (merges nearby edge fragments into blobs,
          like density clustering but far cheaper) -> contours -> convex hull.
          The hull centroid lands near the true object centre even when the
          outline is broken on one or more sides.
  motion  MOG2 background subtraction -> cleaned mask -> contours.
          Gives filled silhouettes, so centroids are real centres.
  hybrid  edges AND-ed with a dilated motion mask: only edges of things that move.

A centroid tracker on top assigns persistent IDs, smooths positions, and
draws trails/target crosshairs.

Target lock (optionally driving the pan/tilt gimbal with --pantilt):
  left-click an object      lock onto it; the gimbal keeps it centred
  left-click another one    switch the lock to it
  right-click or 'c'        release the lock and return the gimbal to neutral
If the locked track drops out, the lock jumps to the nearest track near its
last position; until then the gimbal holds still.

Keys:  m = cycle mode   d = toggle debug mask view   r = reset background
       c = release lock + centre gimbal   space = pause    q / Esc = quit
Trackbars (in the "controls" window) let you tune live for your webcam.

Usage:
  python fast_track.py                 # webcam 0
  python fast_track.py --source 1      # another camera
  python fast_track.py --source clip.mp4 --mode motion
  python fast_track.py --pantilt       # click objects to have the gimbal follow them

Note: "motion" and "hybrid" modes assume a still camera. While the gimbal is
moving, the whole frame looks like motion, so use "edges" mode with --pantilt.
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

MODES = ["edges", "motion", "hybrid"]

# Gimbal follow settings (--pantilt). Each frame the gimbal moves by GAIN x the
# target's angular offset from frame centre, capped at MAX_STEP. Keep the gain
# well below 0.5: camera + servo lag means a high gain overshoots and wobbles.
FOLLOW_GAIN = 0.1           # fraction of the error corrected per frame
FOLLOW_MAX_STEP_DEG = 5.0   # max gimbal move per frame
FOLLOW_DEADBAND_DEG = 1.0   # errors smaller than this are ignored (servos are 1 deg)
PAN_LIMIT_DEG = 135.0       # +/- pan travel from centre
PAN_SERVO_SIGN = -1.0       # servo angle up = camera turns left on this rig
TILT_SERVO_SIGN = -1.0      # servo angle up = camera tilts down on this rig


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def auto_canny(gray, sigma=0.33):
    """Canny with thresholds picked from the image median - adapts to lighting."""
    v = np.median(gray)
    lo = int(max(0, (1.0 - sigma) * v))
    hi = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lo, hi)


def edge_mask(gray, join_px):
    edges = auto_canny(gray)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_px, join_px))
    # Dilate so fragments within ~join_px of each other touch, then close holes.
    blob = cv2.dilate(edges, k, iterations=1)
    blob = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, k, iterations=2)
    return blob


def motion_mask(frame_small, bg, join_px):
    fg = bg.apply(frame_small)
    _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)  # drop shadows (127)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_px, join_px))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
    return fg


def blobs_from_mask(mask, min_area, scale):
    """Return list of (cx, cy, x, y, w, h, hull) in full-res coordinates."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < min_area:
            continue
        M = cv2.moments(hull)
        if M["m00"] == 0:
            continue
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        x, y, w, h = cv2.boundingRect(hull)
        s = 1.0 / scale
        out.append((cx * s, cy * s, x * s, y * s, w * s, h * s,
                    (hull * s).astype(np.int32)))
    return out


# --------------------------------------------------------------------------- #
# Tracking
# --------------------------------------------------------------------------- #
class Track:
    __slots__ = ("id", "x", "y", "vx", "vy", "box", "hull", "missed", "hits", "trail")

    def __init__(self, tid, det):
        self.id = tid
        self.x, self.y = det[0], det[1]
        self.vx = self.vy = 0.0
        self.box, self.hull = det[2:6], det[6]
        self.missed, self.hits = 0, 1
        self.trail = deque([(int(self.x), int(self.y))], maxlen=32)


class CentroidTracker:
    """Greedy nearest-neighbour matching with constant-velocity prediction
    and exponential smoothing. Cheap and good enough for a live demo."""

    def __init__(self, max_dist=120, max_missed=10, alpha=0.5, min_hits=3):
        self.max_dist, self.max_missed = max_dist, max_missed
        self.alpha, self.min_hits = alpha, min_hits
        self.tracks, self.next_id = [], 1

    def update(self, dets):
        # Predict
        preds = np.array([[t.x + t.vx, t.y + t.vy] for t in self.tracks]) \
            if self.tracks else np.empty((0, 2))
        pts = np.array([[d[0], d[1]] for d in dets]) if dets else np.empty((0, 2))

        matched_t, matched_d = set(), set()
        if len(preds) and len(pts):
            D = np.linalg.norm(preds[:, None, :] - pts[None, :, :], axis=2)
            for ti, di in zip(*np.unravel_index(np.argsort(D, axis=None), D.shape)):
                if ti in matched_t or di in matched_d or D[ti, di] > self.max_dist:
                    continue
                matched_t.add(ti); matched_d.add(di)
                t, d, a = self.tracks[ti], dets[di], self.alpha
                nx, ny = a * d[0] + (1 - a) * (t.x + t.vx), a * d[1] + (1 - a) * (t.y + t.vy)
                t.vx, t.vy = 0.7 * t.vx + 0.3 * (nx - t.x), 0.7 * t.vy + 0.3 * (ny - t.y)
                t.x, t.y = nx, ny
                t.box, t.hull = d[2:6], d[6]
                t.missed = 0; t.hits += 1
                t.trail.append((int(t.x), int(t.y)))

        for ti, t in enumerate(self.tracks):
            if ti not in matched_t:
                t.missed += 1
                t.x += t.vx; t.y += t.vy  # coast on prediction
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        for di, d in enumerate(dets):
            if di not in matched_d:
                self.tracks.append(Track(self.next_id, d)); self.next_id += 1

        return [t for t in self.tracks if t.hits >= self.min_hits]


def pick_track(tracks, x, y, radius):
    """Track under (x, y): smallest hull containing the point, else the
    nearest centroid within `radius` px. Returns None if nothing is close."""
    inside = [t for t in tracks
              if cv2.pointPolygonTest(t.hull, (float(x), float(y)), False) >= 0]
    if inside:
        return min(inside, key=lambda t: cv2.contourArea(t.hull))
    best, best_d = None, radius
    for t in tracks:
        d = np.hypot(t.x - x, t.y - y)
        if d < best_d:
            best, best_d = t, d
    return best


# --------------------------------------------------------------------------- #
# Gimbal
# --------------------------------------------------------------------------- #
class Gimbal:
    """Keeps a target centred using the pan/tilt mount in ../panTilt/panTilt.py.

    Angles are relative to the gimbal's centre: pan + = camera turns right,
    tilt + = camera looks up. Falls back to PanTilt's simulation mode (prints
    angles) if the servo board isn't available.
    """

    def __init__(self, fov_deg, gain, invert_pan=False, invert_tilt=False):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "panTilt"))
        from panTilt import PanTilt  # noqa: E402  (sunflower/panTilt/panTilt.py)

        self.pt = PanTilt()
        self.fov = fov_deg
        self.gain = gain
        self.pan_sign = -PAN_SERVO_SIGN if invert_pan else PAN_SERVO_SIGN
        self.tilt_sign = -TILT_SERVO_SIGN if invert_tilt else TILT_SERVO_SIGN
        # PanTilt clamps tilt to [minTiltAngle, maxTiltAngle]; mirror that here
        # so our internal angle doesn't wind up past what the servo can do.
        c = getattr(self.pt, "tiltServoCenter", 90)
        lo = getattr(self.pt, "minTiltAngle", 30) - c
        hi = getattr(self.pt, "maxTiltAngle", 140) - c
        self.tilt_min, self.tilt_max = sorted((self.tilt_sign * lo, self.tilt_sign * hi))
        self.pan = self.tilt = 0.0
        self._sent = None
        self.center()

    def center(self):
        self.pan = self.tilt = 0.0
        self._send()

    def follow(self, x, y, w, h):
        """Nudge the gimbal toward the target at pixel (x, y) in a w x h frame."""
        err_x = (x / w - 0.5) * self.fov            # deg, + = target right of centre
        err_y = (y / h - 0.5) * self.fov * h / w    # deg, + = target below centre
        self.pan = float(np.clip(self.pan + self._step(err_x), -PAN_LIMIT_DEG, PAN_LIMIT_DEG))
        self.tilt = min(max(self.tilt - self._step(err_y), self.tilt_min), self.tilt_max)
        self._send()

    def _step(self, err):
        if abs(err) < FOLLOW_DEADBAND_DEG:
            return 0.0
        return float(np.clip(self.gain * err, -FOLLOW_MAX_STEP_DEG, FOLLOW_MAX_STEP_DEG))

    def _send(self):
        cmd = (int(round(self.pan_sign * self.pan)), int(round(self.tilt_sign * self.tilt)))
        if cmd != self._sent:   # servos only take whole degrees; skip redundant writes
            self.pt.panTiltRelative(*cmd)
            self._sent = cmd


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def color_for(tid):
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(c) for c in rng.integers(80, 256, 3))


def draw(frame, tracks, locked_id=None):
    for t in tracks:
        col = color_for(t.id)
        if t.id == locked_id:
            x, y, bw, bh = (int(v) for v in t.box)
            cv2.rectangle(frame, (x - 4, y - 4), (x + bw + 4, y + bh + 4), (0, 0, 255), 2)
            cv2.putText(frame, "LOCK", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.polylines(frame, [t.hull], True, col, 1, cv2.LINE_AA)
        pts = list(t.trail)
        for i in range(1, len(pts)):
            cv2.line(frame, pts[i - 1], pts[i], col, max(1, i // 8), cv2.LINE_AA)
        c = (int(t.x), int(t.y))
        cv2.drawMarker(frame, c, col, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        cv2.circle(frame, c, 12, col, 1, cv2.LINE_AA)
        dim = 0.4 if t.missed else 1.0
        cv2.putText(frame, f"#{t.id}", (c[0] + 14, c[1] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * (1 + dim) / 2 + 0.25, col, 1, cv2.LINE_AA)


def hud(frame, text_lines):
    """White text on a solid dark panel, readable over any background."""
    font, scale, thick, line_h = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1, 22
    width = max(cv2.getTextSize(line, font, scale, thick)[0][0] for line in text_lines)
    cv2.rectangle(frame, (0, 0), (width + 20, line_h * len(text_lines) + 8), (0, 0, 0), -1)
    y = 22
    for line in text_lines:
        cv2.putText(frame, line, (10, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
        y += line_h


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--mode", choices=MODES, default="edges")
    ap.add_argument("--proc-width", type=int, default=320,
                    help="width frames are downscaled to for detection (speed!)")
    ap.add_argument("--join", type=int, default=4, help="edge-join kernel px (like DBSCAN eps)")
    ap.add_argument("--min-area", type=int, default=50, help="min hull area at proc res")
    ap.add_argument("--pantilt", action="store_true",
                    help="drive the pan/tilt gimbal to follow the clicked object")
    ap.add_argument("--fov", type=float, default=90.0,
                    help="camera horizontal field of view, degrees (sets pixels -> degrees)")
    ap.add_argument("--gain", type=float, default=FOLLOW_GAIN,
                    help="follow gain: fraction of the error corrected per frame")
    ap.add_argument("--pan-invert", action="store_true", help="reverse pan direction")
    ap.add_argument("--tilt-invert", action="store_true", help="reverse tilt direction")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source!r}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if args.pantilt:
        # Keep latency low: a stale buffered frame makes the gimbal overshoot.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    cv2.namedWindow("tracking", cv2.WINDOW_NORMAL)
    cv2.namedWindow("controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("controls", 400, 160 if args.pantilt else 120)
    cv2.createTrackbar("join px", "controls", args.join, 31, lambda v: None)
    cv2.createTrackbar("min area", "controls", args.min_area, 5000, lambda v: None)
    cv2.createTrackbar("max blobs", "controls", 8, 30, lambda v: None)

    gimbal = None
    if args.pantilt:
        gimbal = Gimbal(args.fov, args.gain, args.pan_invert, args.tilt_invert)
        cv2.createTrackbar("gain %", "controls", int(round(args.gain * 100)), 60, lambda v: None)

    # Mouse events are queued here and handled in the main loop.
    mouse = {"click": None, "release": False}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["click"] = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            mouse["release"] = True

    cv2.setMouseCallback("tracking", on_mouse)

    # Lock state. `last` is the locked object's last known position; it stays
    # set while we search for the object after its track is lost.
    locked_id, locked_last, lock_status = None, None, ""

    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
    tracker = CentroidTracker()
    mode_i, debug, paused = MODES.index(args.mode), False, False
    fps, t_prev = 0.0, time.perf_counter()
    frame = base = None
    tracks, mode, h, w = [], MODES[mode_i], 1, 1

    try:
        while True:
            if not paused or frame is None:
                ok, frame = cap.read()
                if not ok:
                    break

                h, w = frame.shape[:2]
                scale = args.proc_width / w
                small = cv2.resize(frame, (args.proc_width, int(h * scale)), interpolation=cv2.INTER_AREA)
                gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

                join = max(3, cv2.getTrackbarPos("join px", "controls") | 1)  # odd, >=3
                min_area = max(1, cv2.getTrackbarPos("min area", "controls"))
                max_blobs = max(1, cv2.getTrackbarPos("max blobs", "controls"))
                mode = MODES[mode_i]

                mmask = motion_mask(small, bg, join)  # always update bg model
                if mode == "edges":
                    mask = edge_mask(gray, join)
                elif mode == "motion":
                    mask = mmask
                else:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join * 2 + 1,) * 2)
                    mask = cv2.bitwise_and(edge_mask(gray, join), cv2.dilate(mmask, k))

                dets = blobs_from_mask(mask, min_area, scale)
                # Keep the largest N - stops texture/noise flooding the tracker.
                dets = sorted(dets, key=lambda d: d[4] * d[5], reverse=True)[:max_blobs]
                tracks = tracker.update(dets)

                # --- follow the locked target ---------------------------------
                if locked_last is not None:
                    target = next((t for t in tracker.tracks if t.id == locked_id), None)
                    if target is None:
                        # Track lost (or tracker reset): re-acquire the nearest
                        # confirmed track to where the target was last seen.
                        target = pick_track(tracks, *locked_last, radius=tracker.max_dist)
                        if target is not None:
                            locked_id = target.id
                    if target is not None and target.missed == 0:
                        locked_last = (target.x, target.y)
                        lock_status = f"locked #{target.id}"
                        if gimbal:
                            gimbal.gain = cv2.getTrackbarPos("gain %", "controls") / 100.0
                            gimbal.follow(target.x, target.y, w, h)
                    else:
                        # Hold still rather than chase a coasting prediction.
                        lock_status = "target lost - searching (c to release)"

                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now

                base = frame.copy()
                if debug:
                    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                    base[m > 0] = (0.5 * base[m > 0] + (0, 90, 0)).astype(np.uint8)

            # --- mouse: handled even while paused, so you can pick a target ---
            if mouse["release"]:
                mouse["release"] = False
                locked_id, locked_last, lock_status = None, None, ""
                if gimbal:
                    gimbal.center()
            if mouse["click"] is not None:
                t = pick_track(tracks, *mouse["click"], radius=0.05 * w)
                mouse["click"] = None
                if t is not None:
                    locked_id, locked_last, lock_status = t.id, (t.x, t.y), f"locked #{t.id}"

            # --- draw ----------------------------------------------------------
            vis = base.copy()
            draw(vis, tracks, locked_id if locked_last is not None else None)
            if gimbal:
                cv2.drawMarker(vis, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
            lines = [f"mode: {mode}   fps: {fps:5.1f}   tracks: {len(tracks)}"
                     + ("   PAUSED" if paused else "")]
            if gimbal or locked_last is not None:
                status = lock_status or "click an object to lock on"
                if gimbal:
                    status += f"   pan {gimbal.pan:+.0f}  tilt {gimbal.tilt:+.0f} deg"
                lines.append(status)
            lines.append("click=lock  right-click/c=release  m=mode  d=debug  r=reset bg  space=pause  q=quit")
            hud(vis, lines)

            cv2.imshow("tracking", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                mode_i = (mode_i + 1) % len(MODES); tracker = CentroidTracker()
                locked_id = None  # IDs restart with the new tracker; re-find by position
            elif key == ord("d"):
                debug = not debug
            elif key == ord("r"):
                bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
            elif key == ord("c"):
                mouse["release"] = True
            elif key == ord(" "):
                paused = not paused
    finally:
        if gimbal:
            gimbal.center()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
