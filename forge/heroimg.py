"""Hero concept images (flat background) -> matte -> identical video start frames.

Image models draw the hero on a flat light-grey background. The matte is the
colour distance to that background, with one rule for grey regions that are not
connected to the image border: large ones are gaps between limbs (transparent),
small ones are part of the costume (kept). Every hero is then placed on the same
1920x1080 studio frame at the same height and feet line, so all the videos made
from these frames share one framing and one scale.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage


def background_color(img):
    border = np.concatenate(
        [
            img[:6].reshape(-1, 3),
            img[-6:].reshape(-1, 3),
            img[:, :6].reshape(-1, 3),
            img[:, -6:].reshape(-1, 3),
        ]
    )
    return np.median(border, 0).astype(np.float32)


def matte_flat(img, tol=16.0, soft=10.0, gap_area=0.0015, band_px=2.5):
    """RGBA uint8 with the flat background removed (img is BGR or RGB uint8)."""
    f = img.astype(np.float32)
    bg = background_color(img)
    dist = np.linalg.norm(f - bg, axis=2)
    near = (dist < tol).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    h, w = near.shape
    clear = np.zeros(count, bool)
    for k in range(1, count):
        x, y, cw, ch, area = stats[k]
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        clear[k] = touches or area > gap_area * h * w

    small = [k for k in range(1, count) if not clear[k] and stats[k][4] >= 4]
    if small:
        idx = np.array(small)
        means = ndimage.mean(dist, labels, idx)
        sq = ndimage.mean(dist * dist, labels, idx)
        stds = np.sqrt(np.maximum(np.asarray(sq) - np.asarray(means) ** 2, 0))
        for k, m, sd in zip(small, means, stds):
            if m < 6.0 and sd < 3.0:
                clear[k] = True
    transparent = clear[labels]
    alpha = np.where(transparent, 0.0, 1.0).astype(np.float32)
    out = f.copy()

    inside = cv2.distanceTransform((~transparent).astype(np.uint8), cv2.DIST_L2, 3)
    band = (~transparent) & (inside <= band_px)
    if band.any():
        fb = f[band]
        lo = np.clip(bg - fb, 0, None) / np.maximum(bg, 1)
        hi = np.clip(fb - bg, 0, None) / np.maximum(255 - bg, 1)
        a = np.clip(np.maximum(lo, hi).max(-1) * 1.08, 0, 1)
        a = np.where(a < 0.06, 0.0, a)
        col = np.clip(bg + (fb - bg) / np.maximum(a, 1e-3)[:, None], 0, 255)
        alpha[band] = a
        out[band] = np.where(a[:, None] > 0, col, fb)
    keep = alpha > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
    if count > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        big = areas.max()
        small = np.r_[False, areas < 0.002 * big]
        alpha[small[labels]] = 0
    return np.dstack([out, alpha * 255]).astype(np.uint8)


def stage_frame(rgba, size=(1920, 1080), height=0.62, feet=0.88, center_x=0.42, bg=(216, 216, 216)):
    """Place a matted hero on a flat studio frame: fixed height and feet line."""
    W, H = size
    a = rgba[..., 3]
    ys, xs = np.nonzero(a > 40)
    top, bottom = ys.min(), ys.max()
    s = height * H / (bottom - top + 1)
    small = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sa = small[..., 3].astype(np.float32) / 255
    ys, xs = np.nonzero(sa > 0.15)
    cx = (xs.min() + xs.max()) / 2
    ox, oy = int(round(center_x * W - cx)), int(round(feet * H - ys.max()))
    frame = np.zeros((H, W, 3), np.float32)
    frame[:] = bg
    y0, x0 = max(0, oy), max(0, ox)
    y1, x1 = min(H, oy + small.shape[0]), min(W, ox + small.shape[1])
    crop = small[y0 - oy : y1 - oy, x0 - ox : x1 - ox].astype(np.float32)
    ca = crop[..., 3:] / 255
    frame[y0:y1, x0:x1] = crop[..., :3] * ca + frame[y0:y1, x0:x1] * (1 - ca)
    return frame.astype(np.uint8), s


def stage_all(heroes_dir, out_dir, **kw):
    heroes_dir, out_dir = Path(heroes_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for p in sorted(heroes_dir.glob("*.png")):
        img = cv2.imread(str(p))
        rgba = matte_flat(img)
        cv2.imwrite(str(out_dir / f"{p.stem}-cutout.png"), rgba)
        frame, s = stage_frame(rgba, **kw)
        cv2.imwrite(str(out_dir / f"{p.stem}-start.png"), frame)
        done.append((p.stem, round(s, 3)))
    return done
