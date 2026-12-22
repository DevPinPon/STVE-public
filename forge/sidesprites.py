"""Sidesprites"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

FPS = 24
MOVE_START = 238
IDLE_RANGE = (288, 480)
SCALE = 0.5

SEGMENTS = {
    "torso": [(5, 11), (6, 12)],
    "thigh": [(11, 13), (12, 14)],
    "shin": [(13, 15), (14, 16)],
    "upper_arm": [(5, 7), (6, 8)],
    "forearm": [(7, 9), (8, 10)],
}


def load_frames(path, start=0, end=None, scale=SCALE):
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok or (end is not None and i >= end):
            break
        if i >= start:
            if scale != 1:
                bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return np.stack(frames)


def _largest_with_neighbours(mask, keep_frac=0.02, reach=0.15):
    """Drop specks and far-away blobs (e.g. a dart streak); keep the body and parts near it."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + int(np.argmax(areas))
    x, y, w, h = stats[big, :4]
    pad = reach * max(h, w)
    keep = np.zeros(count, bool)
    keep[big] = True
    for k in range(1, count):
        if k == big or stats[k, cv2.CC_STAT_AREA] < keep_frac * areas.max():
            continue
        kx, ky, kw, kh = stats[k, :4]
        if kx < x + w + pad and kx + kw > x - pad and ky < y + h + pad and ky + kh > y - pad:
            keep[k] = True
    return keep[labels]


def _seg_lengths(kp, conf=0.3):
    """Longest confident length per limb segment; None when no side is confident (JSON-safe)."""
    out = {}
    for name, pairs in SEGMENTS.items():
        best = None
        for a, b in pairs:
            if kp[a, 2] > conf and kp[b, 2] > conf:
                d = round(float(np.hypot(*(kp[a, :2] - kp[b, :2]))), 2)
                best = d if best is None else max(best, d)
        out[name] = best
    return out


def _num(v):
    return math.nan if v is None else float(v)


def _smooth(values, sigma):
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return v
    idx = np.arange(len(v))
    v = np.interp(idx, idx[ok], v[ok])
    return ndimage.gaussian_filter1d(v, sigma, mode="nearest") if sigma > 0 else v


def reference_lengths(meta):
    """Median segment lengths and standing height over a clip (the master idle) = scale 1."""
    ref = {}
    for seg in SEGMENTS:
        vals = [_num(r["seg"][seg]) for r in meta["frames"] if r and np.isfinite(_num(r["seg"][seg]))]
        ref[seg] = float(np.median(vals)) if vals else math.nan
    ref["height"] = float(np.median([r["bottom"] - r["top"] for r in meta["frames"] if r]))
    return ref


def body_scale(meta, ref, sigma=6):
    """Per-frame camera zoom relative to the master idle (1 = same size), smoothed."""
    raw = []
    for r in meta["frames"]:
        if r is None:
            raw.append(math.nan)
            continue
        ratios = [
            _num(r["seg"][k]) / ref[k]
            for k in SEGMENTS
            if np.isfinite(_num(r["seg"][k])) and np.isfinite(ref[k]) and ref[k] > 0
        ]

        raw.append(float(np.percentile(ratios, 75)) if len(ratios) >= 3 else math.nan)
    return _smooth(raw, sigma), np.asarray(raw)
