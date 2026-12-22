"""Sprite sheets for the side-scroller from extracted per-frame crops (sidesprites.py).

An animation spec names a clip, a frame range (move-frame indices, 24 fps), and
options. For every frame:
  scale  = target_height / idle_height / zoom(frame)   (zoom from limb lengths)
  pivot  = (pelvis x, ground) where ground is the lowest body pixel on grounded
           frames and pelvis y + idle pelvis-to-ground on airborne frames, so the
           physics body carries airborne poses by the hips.
Frames are tightly cropped and shelf-packed into sheets; each frame records its
sheet rect and the offset of its top-left corner from the pivot (sprite px, +y
down). Effects (energy) frames get their own rects/offsets. Cycles are trimmed to
the best loop closure, and walk/run ground speed is measured from planted feet.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .common import write_json
from .defringe import clean_edges, clip_bg
from .sidesprites import FPS, body_scale, reference_lengths


@dataclass
class Anim:
    name: str
    clip: str
    start: int
    end: int
    loop: bool = False
    fps: float = FPS
    step: int = 1
    airborne: list = field(default_factory=list)
    events: list = field(default_factory=list)
    find_loop: tuple | None = None
    normalize: bool = False
    speed_from_feet: bool = False
    fx: bool = True
    skip: list = field(default_factory=list)
    pingpong: bool = False
    scale: float = 1.0
    fixed_ground: bool = False
    fixed_x: float | None = None
    zoom: list | None = None


def _load(frames_root, name):
    return json.loads((Path(frames_root) / f"{name}.json").read_text(encoding="utf-8"))


def _descriptor(frames_root, name, rec, size=(48, 64)):
    """Pivot-aligned low-res silhouette+luma descriptor for loop matching."""
    img = cv2.imread(str(Path(frames_root) / name / f"c{rec['i']:04d}.png"), cv2.IMREAD_UNCHANGED)
    x0, y0, x1, y1 = rec["box"]
    h = rec["bottom"] - rec["top"] + 1
    canvas = np.zeros((int(1.3 * h), int(1.3 * h)), np.float32)
    cx, cy = rec["pelvis_x"] - x0, rec["bottom"] - y0
    ox, oy = int(canvas.shape[1] / 2 - cx), int(canvas.shape[0] - 8 - cy)
    a = img[..., 3].astype(np.float32) / 255
    luma = img[..., :3].astype(np.float32).mean(-1) / 255
    v = a * (0.5 + 0.5 * luma)
    ys, xs = (
        slice(max(0, oy), min(canvas.shape[0], oy + v.shape[0])),
        slice(max(0, ox), min(canvas.shape[1], ox + v.shape[1])),
    )
    canvas[ys, xs] = v[ys.start - oy : ys.stop - oy, xs.start - ox : xs.stop - ox]
    return cv2.resize(canvas, size, interpolation=cv2.INTER_AREA)


def best_loop(frames_root, name, meta, a, b, min_len, max_len):
    """(i, j): frames i..j-1 loop best (frame j ~ frame i) within [a, b]."""
    recs = meta["frames"]
    idx = [k for k in range(a, b + 1) if recs[k]]
    desc = {k: _descriptor(frames_root, name, recs[k]) for k in idx}
    best = (math.inf, a, min(b, a + max_len))
    for i in idx:
        for j in idx:
            if min_len <= j - i <= max_len:
                d = float(np.abs(desc[i] - desc[j]).mean())

                if i + 1 in desc and j + 1 in desc:
                    d += 0.5 * float(np.abs(desc[i + 1] - desc[j + 1]).mean())
                if d < best[0]:
                    best = (d, i, j)
    return best[1], best[2], best[0]


def ground_speed(meta, a, b, scale):
    """Ground speed (sprite px/s) for a gait cycle a..b: two steps per cycle, step
    length = peak ankle separation (label-free, so crossing legs cannot swap it)."""
    recs = meta["frames"]
    sep = []
    for k in range(a, b + 1):
        r = recs[k]
        if not r:
            continue
        kp = np.asarray(r["kp"])
        if min(kp[15, 2], kp[16, 2]) < 0.2:
            continue
        sep.append(abs(kp[15, 0] - kp[16, 0]))
    if len(sep) < 6:
        return None
    step = float(np.percentile(sep, 90))
    period = (b - a + 1) / FPS
    return 2 * step / period * scale


class Packer:
    """Shelf packer over fixed-width sheets."""

    def __init__(self, width=4096, max_height=4096, pad=2):
        self.width, self.max_height, self.pad = width, max_height, pad
        self.sheets = []
        self._new()

    def _new(self):
        self.sheets.append(np.zeros((0, self.width, 4), np.uint8))
        self.x, self.y, self.shelf = 0, 0, 0

    def add(self, img):
        h, w = img.shape[:2]
        if w + 2 * self.pad > self.width:
            raise ValueError("frame wider than sheet")
        if self.x + w + self.pad > self.width:
            self.x, self.y, self.shelf = 0, self.y + self.shelf + self.pad, 0
        if self.y + h + self.pad > self.max_height:
            self._new()
        sheet = self.sheets[-1]
        need = self.y + h + self.pad
        if sheet.shape[0] < need:
            sheet = np.concatenate([sheet, np.zeros((need - sheet.shape[0], self.width, 4), np.uint8)])
            self.sheets[-1] = sheet
        x, y = self.x + self.pad, self.y + self.pad
        sheet[y : y + h, x : x + w] = img
        self.x = x + w
        self.shelf = max(self.shelf, h + self.pad)
        return len(self.sheets) - 1, [int(x), int(y), int(w), int(h)]


def resize_rgba(img, s):
    """Scale a 4-channel image in premultiplied alpha, so transparent texels' colours
    (often the old backdrop grey) never bleed into the edges."""
    f = img.astype(np.float32)
    a = f[..., 3:4] / 255.0
    pre = np.dstack([f[..., :3] * a, f[..., 3:4]])
    out = cv2.resize(pre, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    oa = np.clip(out[..., 3:4], 0, 255)
    rgb = np.where(oa > 0.5, out[..., :3] / np.maximum(oa / 255.0, 1e-4), 0)
    return np.dstack([np.clip(rgb, 0, 255), oa]).astype(np.uint8)


def _premultiply_bleed(rgba):
    """Bleed edge colours into transparent texels so bilinear filtering shows no dark/grey fringe."""
    a = rgba[..., 3]
    if a.max() == 0:
        return rgba
    out = rgba.copy()
    mask = a > 8
    if mask.all():
        return out
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    fill = rgba[iy, ix, :3]
    out[..., :3] = np.where(mask[..., None], rgba[..., :3], fill)
    return out


def build(
    frames_root,
    specs,
    out_dir,
    target_height=270,
    sheet_width=2048,
    log=print,
    ref_meta=None,
    prefix="hero",
    sheet_height=4096,
    defringe_edges=False,
    sound=True,
):
    """ref_meta: frames that define scale 1 (standing height, limb lengths); default the master idle clip.
    sound: give every animation the sound filmed with its frames (forge.sound, Dec 2 2026); a dict
    passes options (e.g. {'turn_hints': {clip: [frames]}}); False for packs that are only pictures.
    defringe_edges: clean the pale codec rim off flat-background mattes (forge.defringe), using
    each clip's own backdrop colour."""
    frames_root, out_dir = Path(frames_root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if ref_meta is None:
        ref_meta = _load(frames_root, "master_idle")
    ref = reference_lengths(ref_meta)

    ref_hip = float(
        np.median([r["bottom"] - np.mean([r["kp"][11][1], r["kp"][12][1]]) for r in ref_meta["frames"] if r])
    )
    g = target_height / ref["height"]
    log(
        "reference height",
        round(ref["height"], 1),
        "half-res px; sprite scale",
        round(g, 3),
        "pelvis height",
        round(ref_hip, 1),
    )
    body_pack, fx_pack = Packer(sheet_width, sheet_height), Packer(sheet_width, sheet_height)
    metas, out = (
        {},
        {
            "target_height": target_height,
            "fps": FPS,
            "pelvis_height": round(ref_hip * g, 1),
            "animations": {},
        },
    )
    for spec in specs:
        meta = metas.setdefault(spec.clip, _load(frames_root, spec.clip))
        recs = meta["frames"]
        start, end = spec.start, spec.end
        if spec.find_loop:
            i, j, d = best_loop(frames_root, spec.clip, meta, start, end, *spec.find_loop)
            log(spec.name, "loop", i, "->", j, f"({j - i} frames, err {d:.4f})")
            start, end = i, j - 1
        if spec.zoom is not None and len(spec.zoom) == len(recs):
            zoom = np.asarray(spec.zoom, np.float64)
        else:
            zoom = body_scale(meta, ref)[0] if spec.normalize else np.ones(len(recs))
        skipped = set()
        for a, b in spec.skip:
            skipped.update(range(a, b + 1))
        idx = [k for k in range(start, end + 1, spec.step) if recs[k] and k not in skipped]
        airborne = set()
        for a, b in spec.airborne:
            airborne.update(range(a, b + 1))

        good = [k for k in idx if recs[k].get("good", True)] or idx
        body_of = {
            k: (k if recs[k].get("good", True) else min(good, key=lambda q: (abs(q - k), q > k))) for k in idx
        }
        held = sum(1 for k in idx if body_of[k] != k)
        if held:
            log(spec.name, held, "flooded frames hold a clean body")

        px = ndimage.gaussian_filter1d(
            np.array([recs[body_of[k]]["pelvis_x"] for k in idx], np.float64), 1.2, mode="nearest"
        )
        bottoms = np.array([recs[body_of[k]]["bottom"] for k in idx], np.float64)
        hips_y = np.array(
            [np.mean([recs[body_of[k]]["kp"][11][1], recs[body_of[k]]["kp"][12][1]]) for k in idx], np.float64
        )
        py = np.where(
            [k in airborne for k in idx],
            ndimage.gaussian_filter1d(hips_y, 1.0, mode="nearest") + ref_hip / spec.scale * zoom[idx],
            ndimage.gaussian_filter1d(bottoms, 0.8, mode="nearest"),
        )
        if spec.fixed_ground:
            py = np.full(len(idx), float(np.median([r["bottom"] for r in recs[:8] if r])))
        if spec.fixed_x is not None:
            px = np.full(len(idx), float(spec.fixed_x))
        frames_out, fx_out = [], []
        for n, k in enumerate(idx):
            rec = recs[k]
            s = g * spec.scale / max(zoom[k], 1e-3)
            bk = body_of[k]
            img = cv2.imread(str(frames_root / spec.clip / f"c{bk:04d}.png"), cv2.IMREAD_UNCHANGED)
            if defringe_edges and meta.get("clip") and not meta.get("neural") and not meta.get("redraw"):
                img = clean_edges(img, clip_bg(meta["clip"]))
            x0, y0 = recs[bk]["box"][:2]
            img = resize_rgba(img, s)
            img = _premultiply_bleed(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
            sheet, rect = body_pack.add(img)
            off = [round((x0 - px[n]) * s, 2), round((y0 - py[n]) * s, 2)]
            frames_out.append({"sheet": sheet, "rect": rect, "offset": off, "src": k})
            efx = frames_root / spec.clip / f"e{k:04d}.png"
            if spec.fx and "fx_box" in rec and efx.exists():
                e = cv2.imread(str(efx), cv2.IMREAD_UNCHANGED)
                ys, xs = np.nonzero(e[..., 3] > 6)
                if len(xs) > 30:
                    cx0, cy0 = max(0, xs.min() - 2), max(0, ys.min() - 2)
                    e = e[cy0 : ys.max() + 3, cx0 : xs.max() + 3]
                    e = resize_rgba(e, s)
                    e = _premultiply_bleed(cv2.cvtColor(e, cv2.COLOR_BGRA2RGBA))
                    fsheet, frect = fx_pack.add(e)
                    ex0, ey0 = rec["fx_box"][0] + cx0, rec["fx_box"][1] + cy0
                    fx_out.append(
                        {
                            "frame": n,
                            "sheet": fsheet,
                            "rect": frect,
                            "offset": [round((ex0 - px[n]) * s, 2), round((ey0 - py[n]) * s, 2)],
                        }
                    )
        anim = {
            "clip": spec.clip,
            "fps": spec.fps,
            "loop": spec.loop,
            "pingpong": spec.pingpong,
            "frames": frames_out,
            "fx": fx_out,
            "src_range": [start, end],
        }

        events = []
        for ev in spec.events:
            k = ev["frame"]
            if k not in idx:
                k = min(idx, key=lambda q: abs(q - ev["frame"]))
            n = idx.index(k)
            rec = recs[k]
            s = g * spec.scale / max(zoom[k], 1e-3)
            e = {key: val for key, val in ev.items() if key not in ("window", "hand_clip")}
            e["frame"] = n
            if "hand_clip" in ev:
                hx, hy = ev["hand_clip"]
                e["hand"] = [round((hx - px[n]) * s, 1), round((hy - py[n]) * s, 1)]
                events.append(e)
                continue

            lo, hi = ev.get("window", [ev["frame"] - 3, ev["frame"] + 3])
            cands = []
            for q in range(max(0, lo), min(len(recs) - 1, hi) + 1):
                if not recs[q]:
                    continue
                kq = np.asarray(recs[q]["kp"])
                hs = [h for h in (9, 10) if kq[h, 2] > 0.3]
                if hs:
                    h = max(hs, key=lambda z: kq[z, 0])
                    cands.append(kq[h, :2])
            if cands:
                hx, hy = np.median(np.asarray(cands), 0)
                e["hand"] = [round((hx - px[n]) * s, 1), round((hy - py[n]) * s, 1)]
            events.append(e)
        anim["events"] = events
        if spec.speed_from_feet:
            sp = ground_speed(meta, start, end, g)
            anim["ground_speed"] = round(sp, 1) if sp else None
            log(spec.name, "ground speed", anim["ground_speed"], "px/s")
        out["animations"][spec.name] = anim
        log(spec.name, len(frames_out), "frames", len(fx_out), "fx frames")
    out["sheets"] = []
    for kind, pack in (("body", body_pack), ("fx", fx_pack)):
        for n, sheet in enumerate(pack.sheets):
            if sheet.shape[0] == 0:
                continue
            path = out_dir / f"{prefix}_{kind}_{n}.png"
            cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGBA2BGRA))
            out["sheets"].append(
                {"kind": kind, "index": n, "file": path.name, "size": [sheet.shape[1], sheet.shape[0]]}
            )
    write_json(out_dir / f"{prefix}.json", out)
    log("sheets", [(s["file"], s["size"]) for s in out["sheets"]])
    if sound:
        from .sound import add_to_pack

        try:
            add_to_pack(out_dir, frames_root, prefix, log=log, **(sound if isinstance(sound, dict) else {}))
            out = json.loads((out_dir / f"{prefix}.json").read_text(encoding="utf-8"))
        except Exception as e:
            print(f"SOUND NOT ADDED to {out_dir}: {e!r}", flush=True)
    return out
