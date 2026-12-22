"""Remove the pale rim left around flat-background mattes of compressed video.

Video codecs subsample chroma, so background pixels next to a coloured edge get
that colour bled into them (a grey pixel next to red hair reads as light pink:
red pushed above the grey, green/blue unchanged), and ringing makes a few
background pixels brighter than the backdrop. The flat matte's unmixing reads
"brighter than the backdrop" as "opaque foreground", which leaves a dotted pale
outline around every hero.

Within the edge band (a few px from transparency) this re-estimates alpha from the
observed pixel I = (1 - a) B + a F (rebuilt from the saved colour and alpha):
darkening against the backdrop always counts (the heroes' outer edge is dark ink),
brightening counts only for clearly saturated pixels (real bright paint such as a
yellow flame tip), never for pale or chroma-bled grey.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage


@lru_cache(maxsize=64)
def clip_bg(video_path: str) -> tuple:
    """Backdrop colour (BGR) of a flat-background clip: median of its first frame's corners."""
    cap = cv2.VideoCapture(str(video_path))
    ok, f = cap.read()
    cap.release()
    if not ok:
        return (216.0, 216.0, 216.0)
    h, w = f.shape[:2]
    k = max(8, min(h, w) // 25)
    corners = np.concatenate([f[:k, :k], f[:k, -k:], f[-k:, :k]]).reshape(-1, 3)
    return tuple(float(v) for v in np.median(corners, 0))


def clear_pockets(
    bgra: np.ndarray, bg, near=24.0, like=12.0, like_sat=10.0, min_frac=0.6, min_area=8
) -> np.ndarray:
    """Make backdrop pockets transparent: grey seen between an arm and the body, inside a"""
    out = bgra.copy()
    a = bgra[..., 3].astype(np.float32) / 255.0
    B = np.asarray(bg, np.float32)
    I = (1.0 - a[..., None]) * B + a[..., None] * bgra[..., :3].astype(np.float32)
    d = np.abs(I - B).max(-1)
    sat = I.max(-1) - I.min(-1)
    cand = (a > 0.05) & (d <= near)
    if not cand.any():
        return out
    bglike = (d <= like) & (sat <= like_sat)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    kill = np.zeros(cand.shape, bool)
    k3 = np.ones((3, 3), np.uint8)
    speck_like = (d <= 16) & (sat <= 14)
    for c in range(1, n):
        area = stats[c, cv2.CC_STAT_AREA]
        x, y, w, h = stats[c, :4]
        m = lab[y : y + h, x : x + w] == c
        if area < min_area:
            if area >= 2 and speck_like[y : y + h, x : x + w][m].mean() >= 0.7:
                kill[y : y + h, x : x + w] |= m
            continue
        core = cv2.erode(np.pad(m, 1).astype(np.uint8), k3)[1:-1, 1:-1].astype(bool)
        if core.sum() < 4:
            continue
        if bglike[y : y + h, x : x + w][core].mean() >= min_frac:
            kill[y : y + h, x : x + w] |= m
    out[..., 3][kill] = 0
    return out


def drop_wisps(bgra: np.ndarray, bg, max_sat=34.0, min_luma=135.0) -> np.ndarray:
    """Drop detached pale, colourless blobs: speed lines, dust kicks, steam puffs the"""
    a = bgra[..., 3]

    vis = a > 40
    n, lab, stats, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
    if n <= 2:
        return bgra
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    af = a.astype(np.float32)[..., None] / 255.0
    I = (1.0 - af) * np.asarray(bg, np.float32) + af * bgra[..., :3].astype(np.float32)
    luma = I.mean(-1)
    sat = I.max(-1) - I.min(-1)
    out = bgra.copy()
    drop = np.zeros(a.shape, bool)
    for c in range(1, n):
        if c == main:
            continue
        x, y, w, h = stats[c, :4]
        m = lab[y : y + h, x : x + w] == c
        solid = m & (a[y : y + h, x : x + w] > 64)
        sel = solid if solid.any() else m
        if (
            sat[y : y + h, x : x + w][sel].mean() < max_sat
            and luma[y : y + h, x : x + w][sel].mean() > min_luma
        ):
            drop[y : y + h, x : x + w] |= m
    if drop.any():
        near = cv2.dilate(drop.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        kept = vis & ~drop
        out[..., 3][drop | (near & ~kept & (a <= 40))] = 0
    return out


def clean_edges(bgra: np.ndarray, bg) -> np.ndarray:
    """Detached wisps and backdrop pockets out, then the pale codec rim off every edge."""
    return defringe(clear_pockets(drop_wisps(bgra, bg), bg), bg)


def defringe(bgra: np.ndarray, bg, band_px=2.5, sat_lo=40.0, sat_hi=100.0) -> np.ndarray:
    """bgra: uint8 BGRA crop (straight alpha). Returns a cleaned copy."""
    out = bgra.copy()
    a = bgra[..., 3].astype(np.float32) / 255.0
    trans = a < 0.012
    if trans.all() or not trans.any():
        return out
    inside = cv2.distanceTransform((~trans).astype(np.uint8), cv2.DIST_L2, 3)
    edge = (~trans) & (inside <= band_px)
    if not edge.any():
        return out
    B = np.asarray(bg, np.float32)
    F = bgra[..., :3].astype(np.float32)[edge]
    ae = a[edge][:, None]
    I = (1.0 - ae) * B + ae * F
    lo = (np.clip(B - I, 0, None) / np.maximum(B, 1.0)).max(-1)
    hi = (np.clip(I - B, 0, None) / np.maximum(255.0 - B, 1.0)).max(-1)
    sat = I.max(-1) - I.min(-1)
    w = np.clip((sat - sat_lo) / (sat_hi - sat_lo), 0.0, 1.0)
    an = np.clip(np.maximum(lo, w * hi) * 1.08, 0.0, 1.0)
    an = np.where(an < 0.06, 0.0, an)

    an = np.minimum(an, a[edge])

    cand = np.zeros_like(trans)
    cand[edge] = an < a[edge] - 0.1
    reach = ndimage.binary_propagation(trans, structure=np.ones((3, 3), bool), mask=trans | cand)
    apply = reach[edge] & cand[edge]
    an = np.where(apply, an, a[edge])
    Fn = np.clip(B + (I - B) / np.maximum(an, 1e-3)[:, None], 0, 255)
    col = out[..., :3].astype(np.float32)
    ce = col[edge]
    col[edge] = np.where((apply & (an > 0))[:, None], Fn, ce)
    out[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out[..., 3][edge] = np.round(an * 255.0).astype(np.uint8)
    return out
