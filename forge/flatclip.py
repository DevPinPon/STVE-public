"""Flatclip"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .common import write_json
from .heroimg import matte_flat
from .sidesprites import SCALE, _largest_with_neighbours, _seg_lengths, load_frames

FPS = 24


def clean_alpha(rgba):
    a = rgba[..., 3]
    keep = _largest_with_neighbours(a > 40, keep_frac=0.01, reach=0.12)
    h, w = a.shape

    count, labels, stats, cents = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    if count > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        big = 1 + int(np.argmax(areas))
        for k in range(1, count):
            if k == big:
                continue
            cx, cy = cents[k]
            if cx > 0.9 * w and cy > 0.8 * h and stats[k, cv2.CC_STAT_AREA] < 0.05 * areas.max():
                keep[labels == k] = False
    soft = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out = rgba.copy()
    out[..., 3] = np.where(soft, a, 0)
    return out


def facing_of(kp, conf=0.3):
    """+1 facing right, -1 left, 0 unknown: nose ahead of the hips/shoulders."""
    nose = kp[0]
    body = [kp[j] for j in (5, 6, 11, 12) if kp[j, 2] > conf]
    if nose[2] < conf or not body:
        return 0
    cx = float(np.mean([b[0] for b in body]))
    d = nose[0] - cx
    h = max(1.0, float(np.ptp([b[1] for b in body] + [nose[1]])))
    return 0 if abs(d) < 0.03 * h else (1 if d > 0 else -1)


def extract_clip(clip, name, out_root, pose, log=print, scale=SCALE):
    """scale: processing resolution (0.5 = half; clips with a small hero use 1.0)."""
    out_root = Path(out_root)
    frames = load_frames(clip, 0, None, scale=scale)
    n, h, w = frames.shape[:3]
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    rgbas = []
    for f in frames:
        rgbas.append(clean_alpha(matte_flat(f, tol=18)))
    alphas = np.stack([r[..., 3] for r in rgbas])
    kps = pose(frames, alphas)
    records = []
    for i in range(n):
        rgba = rgbas[i]
        ys, xs = np.nonzero(rgba[..., 3] > 127)
        if len(xs) == 0:
            records.append(None)
            continue
        x0, x1, y0, y1 = (
            max(0, xs.min() - 3),
            min(w, xs.max() + 4),
            max(0, ys.min() - 3),
            min(h, ys.max() + 4),
        )
        cv2.imwrite(str(folder / f"c{i:04d}.png"), cv2.cvtColor(rgba[y0:y1, x0:x1], cv2.COLOR_RGBA2BGRA))
        kp = kps[i]
        hips = kp[[11, 12]]
        if (hips[:, 2] > 0.3).any():
            pelvis = float(hips[hips[:, 2] > 0.3, 0].mean())
        else:
            band = rgba[int(y0 + 0.4 * (y1 - y0)) : int(y0 + 0.6 * (y1 - y0)), :, 3] > 127
            pelvis = float(np.median(np.nonzero(band)[1])) if band.any() else float((x0 + x1) / 2)
        records.append(
            {
                "i": i,
                "src": i,
                "box": [int(x0), int(y0), int(x1), int(y1)],
                "bottom": int(ys.max()),
                "top": int(ys.min()),
                "pelvis_x": round(pelvis, 2),
                "kp": np.round(kp, 2).tolist(),
                "seg": _seg_lengths(kp),
                "fx": 0.0,
                "good": True,
                "facing": facing_of(kp),
                "width": int(xs.max() - xs.min() + 1),
                "area": int(len(xs)),
            }
        )
    meta = {
        "clip": str(clip),
        "name": name,
        "start": 0,
        "fps": FPS,
        "scale": scale,
        "size": [w, h],
        "frames": records,
    }
    write_json(out_root / f"{name}.json", meta)
    log(name, "frames", n, "kept", sum(r is not None for r in records))
    return meta
