"""A gait, measured off a run or walk clip's pose records, so that the eight directions of
a no-mesh 3D character run IN STEP.

Each direction's run is its own generated clip: its own tempo, its own starting foot. Shown
one after the other as the camera comes round, they would break the stride at every change
of view (a leg jumps, the body pops up or down, the tempo changes). Three measurements fix
that; the builder stores them and the stage plays by them:

  step_period    frames per step, from the body's up-and-down (one bounce per step). The
                 cycle taken from the clip is TWO steps long, in every direction, so that it
                 closes on the same foot (a three-step "loop" closes on the other foot: it
                 limps once per round).
  left_stance    where in the cycle (0..1) the left foot carries the weight. Every direction
                 is played with this moment at the same time; a mirrored direction half a
                 cycle later (mirroring turns its left foot into a right foot).
  one tempo      the stage plays every direction over the same cycle time (the median).

Records are the forge's (flatclip): 'kp' = 17 COCO keypoints [x, y, confidence] in clip px.
"""

from __future__ import annotations

import math

import numpy as np

L_SH, R_SH, L_HIP, R_HIP, L_ANK, R_ANK = 5, 6, 11, 12, 15, 16


def _fill(v: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    return np.interp(np.arange(len(v)), np.nonzero(ok)[0], v[ok])


def _series(recs, a, b, fn) -> np.ndarray:
    out = []
    for k in range(a, b + 1):
        r = recs[k] if 0 <= k < len(recs) else None
        try:
            out.append(float(fn(np.asarray(r["kp"], np.float64))) if r else math.nan)
        except Exception:
            out.append(math.nan)
    return _fill(np.asarray(out, np.float64))


def body_y(kp) -> float:
    return float(np.mean(kp[[L_SH, R_SH, L_HIP, R_HIP], 1]))


def _detrend(v: np.ndarray, win: int) -> np.ndarray:
    win = max(3, min(win, len(v) // 2 * 2 - 1)) | 1
    pad = win // 2
    ext = np.pad(v, pad, mode="reflect")
    trend = np.convolve(ext, np.ones(win) / win, mode="valid")
    return v - trend


def step_period(recs, a: int, b: int, lo: int = 6, hi: int = 18) -> dict:
    """Frames per step in frames a..b, and how clearly the bounce repeats (0..1)."""
    y = _detrend(_series(recs, a, b, body_y), 2 * hi + 1)
    n = len(y)
    best = (-2.0, lo)
    scores = {}
    for lag in range(lo, min(hi, n // 2) + 1):
        p, q = y[:-lag], y[lag:]
        den = math.sqrt(float((p * p).sum()) * float((q * q).sum())) or 1.0
        c = float((p * q).sum()) / den
        scores[lag] = c
        if c > best[0]:
            best = (c, lag)
    c, lag = best

    half = lag // 2
    for cand in (half, half + 1, half - 1):
        if cand in scores and scores[cand] > 0.75 * c:
            c, lag = scores[cand], cand
            break

    if lag - 1 in scores and lag + 1 in scores:
        y0, y1, y2 = scores[lag - 1], scores[lag], scores[lag + 1]
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
        period = lag + max(-0.5, min(0.5, frac))
    else:
        period = float(lag)
    return {"frames_per_step": round(period, 2), "clarity": round(c, 3)}


def _harmonic(v: np.ndarray, k: int) -> tuple:
    """Fraction of the cycle (0..1/k) where harmonic k of v is at its maximum, and its share of the signal."""
    n = len(v)
    v = v - v.mean()
    t = np.arange(n) / n
    c = complex((v * np.exp(-2j * math.pi * k * t)).sum())
    amp = 2 * abs(c) / n
    total = float(np.sqrt((v * v).mean())) * math.sqrt(2) or 1.0

    frac = (-math.atan2(c.imag, c.real) / (2 * math.pi * k)) % (1.0 / k)
    return frac, min(1.0, amp / total)


def _circ(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


LATERAL = {"s": 1.0, "sw": 0.7, "se": 0.7, "w": 0.0, "e": 0.0, "nw": -0.7, "ne": -0.7, "n": -1.0}


def _planted_x(recs, i: int, j: int, frac: float) -> float:
    """Round cycle fraction `frac`: where the lower (planted) ankle is, left or right of the hips' middle."""
    length = j - i
    k0 = int(round(frac * length)) % length
    vals = []
    for dk in (-1, 0, 1):
        r = recs[i + (k0 + dk) % length]
        if not r:
            continue
        kp = np.asarray(r["kp"], np.float64)
        low = kp[L_ANK] if kp[L_ANK, 1] >= kp[R_ANK, 1] else kp[R_ANK]
        vals.append(low[0] - 0.5 * (kp[L_HIP, 0] + kp[R_HIP, 0]))
    return float(np.median(vals)) if vals else 0.0


def left_stance(recs, i: int, j: int, view: str = "") -> dict:
    """Where in the cycle i..j-1 the LEFT foot carries the weight"""
    low, low_share = _harmonic(_series(recs, i, j - 1, body_y), 2)

    def by_label(kp):
        return kp[L_ANK, 1] - kp[R_ANK, 1]

    def by_picture(kp):
        a, b = kp[L_ANK], kp[R_ANK]
        right, left = (a, b) if a[0] > b[0] else (b, a)
        return (right[1] - left[1]) * (1.0 if view == "s" else -1.0)

    cands = [low, (low + 0.5) % 1.0]
    lab, lab_share = _harmonic(_series(recs, i, j - 1, by_label), 1)
    pick = min(cands, key=lambda c: _circ(c, lab))
    src, sure = "pose labels", round(1.0 - _circ(pick, lab) / 0.25, 2)
    lat = LATERAL.get(view, 0.0)
    if abs(lat) >= 0.5:
        first = next((r for r in recs[:8] if r), None)
        kp0 = np.asarray(first["kp"], np.float64) if first else None
        hip_w = abs(kp0[L_HIP, 0] - kp0[R_HIP, 0]) if kp0 is not None else 1.0
        dx = (_planted_x(recs, i, j, low) - _planted_x(recs, i, j, low + 0.5)) * (1.0 if lat > 0 else -1.0)
        if abs(dx) >= 0.2 * max(hip_w, 1.0):
            pick = low if dx > 0 else (low + 0.5) % 1.0
            src, sure = (
                f"the planted foot's side ({dx:+.0f} px, hips {hip_w:.0f} px wide)",
                round(min(1.0, abs(dx) / max(hip_w, 1.0)), 2),
            )
        elif view in ("s", "n"):
            pic, pic_share = _harmonic(_series(recs, i, j - 1, by_picture), 1)
            if pic_share >= 0.25:
                pick = min(cands, key=lambda c: _circ(c, pic))
                src, sure = "the picture (feet on their own sides)", round(1.0 - _circ(pick, pic) / 0.25, 2)
        else:
            src += f"; the planted foot's side gave no answer ({dx:+.0f} px): look at the sync sheet"
    return {
        "left_stance": round(pick, 3),
        "bounce_share": round(low_share, 2),
        "foot_agrees": sure,
        "from": src,
    }


def _desc(frames_root, name, recs, lo, hi) -> dict:
    """The forge's small pivot-aligned picture of each frame (outline and brightness)."""
    from forge.sidesheets import _descriptor

    return {
        k: _descriptor(frames_root, name, recs[k])
        for k in range(max(lo, 0), min(hi, len(recs) - 1) + 1)
        if recs[k]
    }


def two_step_cycle(frames_root, name: str, meta: dict, first: int, last: int) -> dict:
    """The run"""
    recs = meta["frames"]
    desc = _desc(frames_root, name, recs, first, last)
    whole = step_period(recs, first, last)
    best = None
    for i in range(first, last - 12):
        if i not in desc or i + 1 not in desc:
            continue
        a, b = max(first, i - 8), min(last, i + 34)
        loc = step_period(recs, a, b) if b - a >= 28 else whole
        per = loc["frames_per_step"] if loc["clarity"] >= 0.45 else whole["frames_per_step"]
        two = 2.0 * per
        for j in range(int(two - 1.5), int(two + 1.5) + 2):
            if abs(j - two) > 1.6 or i + j + 1 not in desc:
                continue
            e = float(abs(desc[i] - desc[i + j]).mean()) + 0.5 * float(
                abs(desc[i + 1] - desc[i + j + 1]).mean()
            )
            if best is None or e < best["error"]:
                best = {
                    "start": i,
                    "end": i + j,
                    "error": e,
                    "frames_per_step": round(per, 2),
                    "clarity": loc["clarity"],
                }
    if best is None:
        raise ValueError(f"{name}: no two-step cycle found between frames {first} and {last}")
    best["error"] = round(best["error"], 4)
    return best


def calm_window(
    frames_root, name: str, meta: dict, skip: int = 30, min_len: int = 36, max_len: int = 72
) -> dict:
    """The stretch of an idle clip to play forward and back (a ping-pong loop).

    Why forward and back: a cross-faded loop blends the clip's end into its beginning; where
    the two differ (the coat hung differently, a hand moved) the blend shows both at once, a
    ghost on every round. Playing a calm stretch to its end and back needs no blended frame
    at all. It turns round where she is stillest (the least change from one frame to the
    next), so the turn reads as the end of a breath, not as a bounce.

    skip: frames left out at the start. A direction's idle starts from a turntable frame, so
    the coat and hair are still settling from the turn for the first second."""
    recs = meta["frames"]
    n = len(recs)
    lo, hi = min(skip, max(0, n - min_len - 2)), n - 1
    desc = _desc(frames_root, name, recs, lo, hi)
    ks = sorted(desc)
    move = {k: float(abs(desc[k] - desc[k + 1]).mean()) for k in ks if k + 1 in desc}

    sm = {k: float(np.mean([move[q] for q in (k - 1, k, k + 1) if q in move])) for k in move}
    med = float(np.median(list(sm.values()))) or 1e-6
    best = None
    for a in sm:
        for b in sm:
            length = b - a
            if length < min_len or length > max_len:
                continue

            score = (sm[a] + sm[b]) / med - 0.012 * length
            if best is None or score < best[0]:
                best = (score, a, b)
    if best is None:
        a, b = lo, hi - 1
        return {
            "start": a,
            "end": b,
            "stillness": None,
            "note": "the clip is too short to choose: all of it after the skipped start",
        }
    _, a, b = best
    drift = float(abs(desc[a] - desc[b]).mean())
    return {
        "start": a,
        "end": b,
        "stillness": round((sm[a] + sm[b]) / (2 * med), 2),
        "travel": round(drift, 4),
    }
