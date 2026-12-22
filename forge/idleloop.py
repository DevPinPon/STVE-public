"""Idleloop"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .common import write_json


def _load(root, name):
    return json.loads((Path(root) / f"{name}.json").read_text(encoding="utf-8"))


def _union_box(recs):
    boxes = np.array([r["box"] for r in recs if r])
    return int(boxes[:, 0].min()), int(boxes[:, 1].min()), int(boxes[:, 2].max()), int(boxes[:, 3].max())


def _canvas(root, name, rec, ub):
    """Premultiplied float RGBA (BGR order) of one frame on the union-box canvas."""
    ux0, uy0, ux1, uy1 = ub
    out = np.zeros((uy1 - uy0, ux1 - ux0, 4), np.float32)
    img = cv2.imread(str(Path(root) / name / f"c{rec['i']:04d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    x0, y0 = rec["box"][0] - ux0, rec["box"][1] - uy0
    h, w = img.shape[:2]
    a = img[..., 3:4] / 255.0
    out[y0 : y0 + h, x0 : x0 + w] = np.dstack([img[..., :3] * a, img[..., 3:4]])
    return out


def _descriptors(root, name, recs, ub, width=72):
    ux0, uy0, ux1, uy1 = ub
    size = (width, max(8, int(round(width * (uy1 - uy0) / max(1, ux1 - ux0)))))
    out = {}
    for r in recs:
        if not r:
            continue
        c = _canvas(root, name, r, ub)
        a = c[..., 3] / 255.0
        luma = c[..., :3].mean(-1) / 255.0
        out[r["i"]] = cv2.resize(0.5 * a + 0.5 * luma, size, interpolation=cv2.INTER_AREA).ravel()
    return out


def find_loop(root, name, min_len=96, max_len=200, step=2, blend=8, slack=1.15, log=print):
    """(i, j, cost): frames i..j-1 (every `step`) loop; frames before i exist for the blend."""
    meta = _load(root, name)
    recs = meta["frames"]
    ub = _union_box(recs)
    desc = _descriptors(root, name, recs, ub)
    keys = sorted(desc)
    D = np.stack([desc[k] for k in keys])
    pos = {k: n for n, k in enumerate(keys)}

    pair = np.stack([np.abs(D - D[n]).mean(1) for n in range(len(keys))])
    cands = []
    lead = blend * step
    for i in keys:
        if i - lead < 0 or (i - lead) not in pos:
            continue
        for j in keys:
            L = j - i
            if L < min_len or L > max_len or L % step:
                continue
            c = pair[pos[i], pos[j]]
            if (i + step) in pos and (j + step) in pos:
                c += 0.5 * pair[pos[i + step], pos[j + step]]
            else:
                c *= 1.5
            cands.append((float(c), i, j))
    if not cands:
        raise ValueError(f"{name}: no loop candidates")
    best = min(c[0] for c in cands)
    good = [c for c in cands if c[0] <= best * slack + 1e-4]
    c, i, j = max(good, key=lambda t: (t[2] - t[1], -t[0]))
    log(name, "loop", i, "->", j, f"({j - i} frames, cost {c:.4f}, best {best:.4f})")
    return i, j, c


def make_idle_loop(root, src, dst, main=None, min_len=96, max_len=200, step=2, blend=8, log=print, loop=None):
    """Write frame clip `dst` (root/dst/c####.png + root/dst.json) looping idle clip `src`.

    main: the hero's main frame clip; its opening stance sets the standing height."""
    root = Path(root)
    meta = _load(root, src)
    recs = meta["frames"]
    i, j, cost = (
        (loop[0], loop[1], -1.0) if loop else find_loop(root, src, min_len, max_len, step, blend, log=log)
    )
    L = j - i
    n_out = L // step
    ub = _union_box([recs[k] for k in range(i - blend * step, j) if recs[k]])
    ux0, uy0 = ub[0], ub[1]

    r = 1.0
    if main:
        mrecs = [q for q in _load(root, main)["frames"][:6] if q]
        irecs = [q for q in recs[:6] if q]
        if mrecs and irecs:
            r = float(
                np.median([q["bottom"] - q["top"] for q in mrecs])
                / np.median([q["bottom"] - q["top"] for q in irecs])
            )
    span = [recs[k] for k in range(i, j) if recs[k]]
    pelvis = float(np.median([q["pelvis_x"] for q in span]))
    bottom = float(np.median([q["bottom"] for q in span]))
    folder = root / dst
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    out_recs = []
    for t in range(n_out):
        k = i + t * step
        src_rec = recs[k] or recs[min((q for q in range(i, j) if recs[q]), key=lambda q: abs(q - k))]
        c = _canvas(root, src, src_rec, ub)
        u = t - (n_out - blend)
        if u >= 0:
            w = (u + 1) / (blend + 1)
            p = k - L
            prec = recs[p] or src_rec
            c = (1 - w) * c + w * _canvas(root, src, prec, ub)
        if abs(r - 1.0) > 0.004:
            c = cv2.resize(c, None, fx=r, fy=r, interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        a = c[..., 3]
        ys, xs = np.nonzero(a > 2)
        if len(xs) == 0:
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = c[y0:y1, x0:x1]
        ca = np.clip(crop[..., 3:4], 0, 255)
        rgb = np.where(ca > 0.5, crop[..., :3] / np.maximum(ca / 255.0, 1e-4), 0)
        img = np.dstack([np.clip(rgb, 0, 255), ca]).astype(np.uint8)
        cv2.imwrite(str(folder / f"c{t:04d}.png"), img)
        bx0, by0 = int(round(ux0 * r)) + int(x0), int(round(uy0 * r)) + int(y0)
        kp = (np.asarray(src_rec["kp"], np.float64) * [r, r, 1]).round(2).tolist()
        hard = a[y0:y1, x0:x1] > 127
        hy = np.nonzero(hard.any(1))[0]
        out_recs.append(
            {
                "i": t,
                "src": int(k),
                "box": [bx0, by0, bx0 + int(x1 - x0), by0 + int(y1 - y0)],
                "bottom": round(bottom * r, 2),
                "top": by0 + int(hy.min() if len(hy) else 0),
                "pelvis_x": round(pelvis * r, 2),
                "kp": kp,
                "seg": None,
                "fx": 0.0,
                "good": True,
                "facing": 1,
                "width": int(x1 - x0),
                "area": int(hard.sum()),
            }
        )
    fps = meta.get("fps", 24) / step
    out = {
        "clip": meta.get("clip"),
        "name": dst,
        "source": src,
        "loop": [i, j],
        "step": step,
        "blend": blend,
        "neural": bool(meta.get("neural")),
        "cost": round(cost, 5),
        "scale_to_main": round(r, 4),
        "start": 0,
        "fps": fps,
        "size": [int(round(meta["size"][0] * r)), int(round(meta["size"][1] * r))],
        "frames": out_recs,
    }
    write_json(root / f"{dst}.json", out)
    log(
        dst,
        "frames",
        len(out_recs),
        "fps",
        fps,
        "scale",
        round(r, 4),
        "seconds",
        round(len(out_recs) / fps, 2),
    )
    return out
