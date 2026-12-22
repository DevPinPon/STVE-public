"""Heroclips"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from .sidesheets import _descriptor, best_loop


def _load(frames_root, name):
    return json.loads((Path(frames_root) / f"{name}.json").read_text(encoding="utf-8"))


def _runs(mask):
    """[(start, end)] inclusive runs of True."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def segment(frames_root, name, log=print):
    meta = _load(frames_root, name)
    recs = meta["frames"]
    n = len(recs)
    face = np.array([r["facing"] if r else 0 for r in recs], float)
    face = ndimage.median_filter(face, 9, mode="nearest")
    heights = np.array([(r["bottom"] - r["top"]) if r else np.nan for r in recs], float)
    ref_h = float(np.nanmedian(heights[:12]))

    desc = [_descriptor(frames_root, name, r) if r else None for r in recs]
    energy = np.zeros(n)
    for k in range(2, n):
        if desc[k] is not None and desc[k - 2] is not None:
            energy[k] = float(np.abs(desc[k] - desc[k - 2]).mean())
    energy = ndimage.uniform_filter1d(energy, 5, mode="nearest")
    left = _runs(face < 0)
    left = [s for s in left if s[1] - s[0] >= 6]
    first_left = left[0][0] if left else int(n * 0.45)
    last_left_end = left[-1][1] if left else int(n * 0.6)
    right_after = [s for s in _runs(face > 0) if s[0] > last_left_end and s[1] - s[0] >= 4]
    final_start = right_after[0][0] if right_after else min(n - 1, last_left_end + 8)

    pre = energy[: max(8, first_left)]
    hot = pre > 0.55 * float(np.percentile(pre, 95))
    stretches = [s for s in _runs(hot) if s[1] - s[0] >= 8]
    run_a, run_b = max(stretches, key=lambda s: s[1] - s[0]) if stretches else (int(n * 0.1), first_left - 5)
    run_start = run_a

    a, b = run_a + 2, min(run_b, first_left - 4)
    loop = None
    if b - a >= 12:
        i, j, err = best_loop(frames_root, name, meta, a, b, min(12, b - a - 1), min(26, b - a))
        loop = (i, j - 1, round(err, 4))

    reach = np.full(n, -np.inf)
    for k in range(final_start, n):
        r = recs[k]
        if not r:
            continue
        kp = np.asarray(r["kp"])
        ws = [kp[w, 0] for w in (9, 10) if kp[w, 2] > 0.2]
        if ws:
            reach[k] = (max(ws) - r["pelvis_x"]) / ref_h
    peak = int(np.argmax(reach)) if np.isfinite(reach).any() else int(n * 0.85)

    p0, p1 = max(final_start, peak - 10), min(n - 1, peak + 10)

    area = np.array([r["area"] if r else np.nan for r in recs], float)
    calm_ref = area[final_start:p0] if p0 - final_start >= 4 else area[run_a : run_b + 1]
    base = float(np.nanmedian(calm_ref)) if np.isfinite(calm_ref).any() else float(np.nanmedian(area))
    fx_cut = None
    for k in range(p0, min(n, p1 + 6)):
        if np.isfinite(area[k]) and area[k] > 1.45 * base:
            fx_cut = k
            break
    if fx_cut is not None and fx_cut <= p1:
        p1 = max(p0 + 4, fx_cut - 1)
        peak = min(peak, p1)
        p0 = max(final_start, min(p0, p1 - 12))

    jump_rise = jump_fall = None
    if loop:
        spread = {}
        for k in range(loop[0], loop[1] + 1):
            kp = np.asarray(recs[k]["kp"])
            if min(kp[15, 2], kp[16, 2]) > 0.2:
                spread[k] = abs(kp[15, 0] - kp[16, 0]) / ref_h
        if spread:
            jump_rise = max(spread, key=spread.get)
            jump_fall = min(spread, key=spread.get)

    idle = [0, max(4, run_start - 2)]
    run_energy = (
        float(np.median(energy[run_a : run_b + 1])) if run_b > run_a else float(np.percentile(energy, 90))
    )
    calm = (energy < 0.4 * run_energy) & (face >= 0)
    tail = [s for s in _runs(calm) if s[0] >= peak + 8 and s[1] - s[0] >= 8]
    if tail:
        best = max(tail, key=lambda s: s[1] - s[0])
        if best[1] - best[0] > idle[1] - idle[0]:
            idle = [int(best[0]), int(best[1])]
    seg = {
        "name": name,
        "frames": n,
        "ref_height": ref_h,
        "run_start": run_start,
        "first_left": first_left,
        "final_start": final_start,
        "idle": idle,
        "run": loop,
        "power": [p0, p1],
        "power_peak": peak,
        "peak_reach": round(float(reach[peak]), 3) if np.isfinite(reach[peak]) else None,
        "fx_cut": fx_cut,
        "jump_rise": jump_rise,
        "jump_fall": jump_fall,
    }
    log(name, seg)
    return seg


def specs_for(seg, hero, target_height):
    """Anim specs (sidesheets.Anim kwargs) for one hero."""
    name = seg["name"]
    out = [
        {
            "name": "idle",
            "clip": name,
            "start": seg["idle"][0],
            "end": seg["idle"][1],
            "loop": True,
            "pingpong": True,
        }
    ]
    if seg["run"]:
        out.append(
            {
                "name": "run",
                "clip": name,
                "start": seg["run"][0],
                "end": seg["run"][1],
                "loop": True,
                "speed_from_feet": True,
            }
        )
    if seg["jump_rise"] is not None:
        out.append({"name": "jump_rise", "clip": name, "start": seg["jump_rise"], "end": seg["jump_rise"]})
        out.append({"name": "jump_fall", "clip": name, "start": seg["jump_fall"], "end": seg["jump_fall"]})
    power = {
        "name": "power",
        "clip": name,
        "start": seg["power"][0],
        "end": seg["power"][1],
        "events": [{"frame": seg["power_peak"], "type": "release"}],
    }
    if seg.get("power_skip"):
        power["skip"] = [tuple(r) for r in seg["power_skip"]]
    out.append(power)
    return out
