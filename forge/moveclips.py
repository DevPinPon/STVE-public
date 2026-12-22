"""Moveclips"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from .sidesheets import _descriptor


def _load(root, name):
    return json.loads((Path(root) / f"{name}.json").read_text(encoding="utf-8"))


def _runs(mask):
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def standing_height(meta, k=8):
    hs = [r["bottom"] - r["top"] for r in meta["frames"][:k] if r]
    return float(np.median(hs)) if hs else None


def clip_scale(root, name, main):
    """Factor bringing clip `name`'s standing height to the main clip's."""
    a, b = standing_height(_load(root, main)), standing_height(_load(root, name))
    return round(a / b, 4) if a and b else 1.0


def _energy(root, name, meta):
    recs = meta["frames"]
    n = len(recs)
    desc = [_descriptor(root, name, r) if r else None for r in recs]
    e = np.zeros(n)
    for k in range(2, n):
        if desc[k] is not None and desc[k - 2] is not None:
            e[k] = float(np.abs(desc[k] - desc[k - 2]).mean())
    return ndimage.uniform_filter1d(e, 3, mode="nearest")


def _reach(meta):
    """Forward wrist reach (px, facing right) per frame; -inf where unknown."""
    out = []
    for r in meta["frames"]:
        if not r:
            out.append(-np.inf)
            continue
        kp = np.asarray(r["kp"])
        ws = [kp[w, 0] for w in (9, 10) if kp[w, 2] > 0.2]
        out.append(max(ws) - r["pelvis_x"] if ws else -np.inf)
    return np.array(out)


def segment_jump(root, name, main, which=0):
    meta = _load(root, name)
    recs = meta["frames"]
    n = len(recs)
    bottom = np.array([r["bottom"] if r else np.nan for r in recs], float)
    hips = np.array([np.mean([r["kp"][11][1], r["kp"][12][1]]) if r else np.nan for r in recs], float)
    base = float(np.nanmedian(bottom[:8]))
    h = standing_height(meta) or 200.0
    air = np.nan_to_num(bottom, nan=base) < base - 0.05 * h
    jumps = [s for s in _runs(air) if s[1] - s[0] >= 6]
    if not jumps:
        raise ValueError(f"{name}: no jump found")
    k0, k1 = jumps[min(which, len(jumps) - 1)]
    seg = hips[k0 : k1 + 1]
    apex = k0 + int(np.nanargmin(seg))
    rise = [max(0, k0 - 2), apex]
    fall = [apex + 1, k1]
    land = [min(n - 1, k1 + 1), min(n - 1, k1 + 8)]
    return {
        "name": name,
        "jumps": [list(j) for j in jumps],
        "rise": rise,
        "fall": fall,
        "land": land,
        "airborne": [k0, k1],
        "apex": apex,
        "scale": clip_scale(root, name, main),
        "height_px": round(base - float(np.nanmin(bottom[k0 : k1 + 1])), 1),
    }


def segment_leap(root, name, main):
    """A running jump across a locked frame (leap-NN): of the stretches with both feet off
    the ground, the one that is long and carries the body far (a running step is short and
    goes nowhere). rise = push-off .. apex, fall = apex .. touchdown, land = touchdown ..
    settled. `travel_px` is how far the hips went in the air and `problems` says what is
    wrong with the clip, if anything (a jump in place, a hop, a jump to the left)."""
    meta = _load(root, name)
    recs = meta["frames"]
    n = len(recs)
    bottom = np.array([r["bottom"] if r else np.nan for r in recs], float)
    hips = np.array([np.mean([r["kp"][11][1], r["kp"][12][1]]) if r else np.nan for r in recs], float)
    px = np.array([r["pelvis_x"] if r else np.nan for r in recs], float)
    base = float(np.nanmedian(bottom[:8]))
    h = standing_height(meta) or 200.0
    air = np.nan_to_num(bottom, nan=base) < base - 0.05 * h
    runs = [s for s in _runs(air) if s[1] - s[0] >= 3]
    if not runs:
        raise ValueError(f"{name}: no leap found")

    def travel(s):
        a, b = px[s[0] : s[1] + 1][[0, -1]]
        return float(b - a) if np.isfinite(a) and np.isfinite(b) else 0.0

    k0, k1 = max(runs, key=lambda s: (s[1] - s[0] + 1) * max(abs(travel(s)), 0.05 * h))
    seg = hips[k0 : k1 + 1]
    apex = k0 + int(np.nanargmin(seg))
    apex = int(np.clip(apex, k0 + 1, k1 - 1)) if k1 - k0 >= 2 else k0
    rise = [max(0, k0 - 3), apex]
    fall = [apex + 1, k1]
    land = [min(n - 1, k1 + 1), min(n - 1, k1 + 8)]
    far = travel((k0, k1))
    high = base - float(np.nanmin(bottom[k0 : k1 + 1]))
    problems = []
    if k1 - k0 + 1 < 8:
        problems.append(f"in the air for only {k1 - k0 + 1} frames")
    if far < 0:
        problems.append("jumps to the left")
    if abs(far) < 0.8 * h:
        problems.append(f"travels only {abs(far) / h:.1f} body heights")
    if high < 0.15 * h:
        problems.append(f"rises only {high / h:.2f} body heights")
    return {
        "name": name,
        "runs": [list(s) for s in runs],
        "rise": rise,
        "fall": fall,
        "land": land,
        "airborne": [k0, k1],
        "apex": apex,
        "scale": clip_scale(root, name, main),
        "height_px": round(high, 1),
        "travel_px": round(far, 1),
        "problems": problems,
    }


def segment_combo(root, name, main, hits=3):
    meta = _load(root, name)
    n = len(meta["frames"])
    e = _energy(root, name, meta)
    reach = _reach(meta)
    calm = float(np.percentile(e, 20))
    peaks, props = find_peaks(e, distance=7, prominence=max(1e-4, 0.15 * (e.max() - calm)))
    if len(peaks) < hits:
        peaks, props = find_peaks(e, distance=5)
    top = sorted(sorted(range(len(peaks)), key=lambda i: -e[peaks[i]])[:hits])
    pk = [int(peaks[i]) for i in top]
    active = e > calm + 0.25 * (e.max() - calm)
    start = max(0, int(np.argmax(active)) - 3)
    last = n - 1 - int(np.argmax(active[::-1]))
    end = min(n - 1, last + 5)
    cuts = [pk[i] + int(np.argmin(e[pk[i] : pk[i + 1] + 1])) for i in range(len(pk) - 1)]
    bounds = [start] + cuts + [end]
    segs = []
    for i in range(len(pk)):
        a, b = bounds[i] + (1 if i else 0), bounds[i + 1]
        window = range(max(a, pk[i] - 6), min(b, pk[i] + 6) + 1)
        hit = max(window, key=lambda k: reach[k]) if np.isfinite(reach[list(window)]).any() else pk[i]
        segs.append([int(a), int(b), int(hit)])
    return {"name": name, "hits": segs, "peaks": pk, "scale": clip_scale(root, name, main)}


def segment_heavy(root, name, main):
    meta = _load(root, name)
    n = len(meta["frames"])
    e = _energy(root, name, meta)
    reach = _reach(meta)
    calm = float(np.percentile(e, 20))
    active = e > calm + 0.25 * (e.max() - calm)
    start = max(0, int(np.argmax(active)) - 3)
    last = n - 1 - int(np.argmax(active[::-1]))
    end = min(n - 1, last + 4)
    pk = int(np.argmax(e[start : end + 1])) + start
    window = range(max(start, pk - 8), min(end, pk + 8) + 1)
    rel = max(window, key=lambda k: reach[k]) if np.isfinite(reach[list(window)]).any() else pk
    return {
        "name": name,
        "range": [start, end],
        "release": int(rel),
        "peak": pk,
        "scale": clip_scale(root, name, main),
    }


def segment_reach(root, name, main):
    meta = _load(root, name)
    recs = meta["frames"]
    width = np.array([r["width"] if r else np.nan for r in recs], float)
    w0 = float(np.nanmedian(width[:8]))
    full = int(np.nanargmax(width))
    stretched = np.nan_to_num(width, nan=w0) > 1.3 * w0
    first = int(np.argmax(stretched[: full + 1])) if stretched[: full + 1].any() else full
    e = _energy(root, name, meta)
    calm = float(np.percentile(e, 20))
    active = e > calm + 0.25 * (e.max() - calm)
    start = max(0, int(np.argmax(active)) - 3)
    return {
        "name": name,
        "range": [start, min(len(recs) - 1, full + 6)],
        "release": first,
        "full": full,
        "reach_px": round(float(width[full] - w0), 1),
        "scale": clip_scale(root, name, main),
    }
