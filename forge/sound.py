"""Sound"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .common import write_json

SR = 48000
HOP = 240
WIN = 2400
LAG = 0.085
LAG_RANGE = (-0.05, 0.2)
MIN_GAP = 0.085
MIN_PIECE = 0.12
RISE_DB = 6.0
PRE_FRAMES = 2
TAIL_MAX = 0.6
DECAY_DB = 25.0
LOOP_PIECE_MAX = 0.8
FADE_IN = 0.003
FADE_OUT = 0.012
TAIL_FADE = 0.08

LEVELS = {"step": -21.0, "jump": -21.0, "land": -18.0, "turn": -20.0, "attack": -15.0, "idle": -32.0}
MAX_BOOST_DB = 18.0
PEAK = 0.89
STEP_ANIMS = ("run", "walk", "jog", "sprint")
TURN_WINDOW = (-10, 5)
TURN_MAX = 0.75
FORMAT = {"ext": ".ogg", "args": ["-c:a", "libvorbis", "-q:a", "4"]}


def kind_of(name: str) -> str:
    """The kind of sound an animation makes, from its name."""
    n = name.lower()
    if any(n == s or n.startswith(s + "_") or n.startswith(s + "-") for s in STEP_ANIMS):
        return "step"
    if n.startswith("idle") or n.startswith("loop") or n.startswith("stand"):
        return "idle"
    if n in ("land", "landing") or n.endswith("_land"):
        return "land"
    if n.startswith("turn") or n.startswith("pivot"):
        return "turn"
    if "jump" in n or "leap" in n or n in ("rise", "fall"):
        return "jump"
    return "attack"


def ffmpeg() -> str:
    return shutil.which("ffmpeg") or "ffmpeg"


@lru_cache(maxsize=24)
def load(path: str) -> np.ndarray | None:
    """A clip's sound, mono float32 at SR; None when it has none."""
    r = subprocess.run(
        [ffmpeg(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
    )
    if r.returncode != 0 or len(r.stdout) < 4 * SR // 10:
        return None
    x = np.frombuffer(r.stdout, np.float32).astype(np.float32)
    return x - float(x.mean())


def _db(v):
    return 20.0 * np.log10(np.maximum(v, 1e-9))


class ClipSound:
    """One clip's sound: cleaned, its loudness over time, its hits."""

    def __init__(self, path):
        self.path = Path(path)
        x = load(str(self.path))
        self.ok = x is not None and float(np.abs(x).max()) > 1e-4
        if not self.ok:
            return
        self.dur = len(x) / SR
        self.x = self._clean(x)
        self.loud = self._loudness(self.x)
        settle = min(1.0, 0.15 * self.dur)
        body = self.loud[
            int(settle * SR / HOP) : max(int(settle * SR / HOP) + 10, len(self.loud) - int(0.2 * SR / HOP))
        ]
        self.floor = float(np.percentile(body if len(body) else self.loud, 20))
        self.env = self._flux(self.x)
        self.hits = self._hits()

    def _clean(self, x):
        """Gate out the steady hiss / room tone: what stands well above the noise passes whole,
        what does not is turned down (never off: -20 dB, so nothing sounds chopped)."""
        n, hop = 1024, 256
        _, t, S = signal.stft(x, SR, nperseg=n, noverlap=n - hop)
        mag = np.abs(S)
        e = mag.mean(0)
        use = (t > min(1.0, 0.15 * self.dur)) & (t < self.dur - 0.2)
        if use.sum() < 12:
            use = np.ones_like(t, bool)
        quiet = use & (e <= np.percentile(e[use], 12))
        noise = np.median(mag[:, quiet], 1) + 1e-7
        g = np.clip(mag / (2.0 * noise[:, None]) - 1.0, 0.0, 1.0)
        g = np.maximum(ndimage.uniform_filter(g, size=(3, 5)), 0.1)
        _, y = signal.istft(S * g, SR, nperseg=n, noverlap=n - hop)
        y = np.asarray(y[: len(x)], np.float32)
        if len(y) < len(x):
            y = np.concatenate([y, np.zeros(len(x) - len(y), np.float32)])
        return y

    @staticmethod
    def _loudness(y):
        c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
        starts = np.arange(0, max(1, len(y) - WIN), HOP)
        ms = (c[np.minimum(starts + WIN, len(y))] - c[starts]) / WIN
        return _db(np.sqrt(np.maximum(ms, 0)))

    @staticmethod
    def _flux(y):
        _, _, S = signal.stft(y, SR, nperseg=1024, noverlap=1024 - HOP)
        mag = np.abs(S)
        L = np.log1p(mag * (1000.0 / (np.percentile(mag, 99.5) + 1e-9)))
        fl = np.maximum(0.0, np.diff(L, axis=1)).sum(0)
        return np.concatenate([[0.0], fl])

    def _hits(self):
        """Where a new sound starts. Two witnesses: a sharp spectral change (feet, impacts: broadband
        clicks) or the level jumping up (a squeak, a shout, a whoosh: tonal sounds hardly register as
        spectral change). A hit inside a sound already going (closer than MIN_PIECE) is part of it."""
        e = self.env
        med = float(np.median(e))
        mad = float(np.median(np.abs(e - med))) + 1e-9
        strong = med + 6.0 * mad
        cand, _ = signal.find_peaks(e, height=med + 1.5 * mad, distance=max(1, int(MIN_GAP * SR / HOP)))
        kept = []
        for p in cand:
            t = p * HOP / SR
            after = self.level(t, t + 0.06)
            if after < self.floor + 10.0:
                continue
            rise = after - self.level(max(0.0, t - 0.09), t - 0.01)
            if e[p] < strong and rise < RISE_DB:
                continue

            if kept and t - kept[-1][0] < MIN_PIECE and after < kept[-1][2] + RISE_DB:
                continue
            kept.append((t, float(e[p]), after))
        top = max((s for _, s, _ in kept), default=1.0)
        return [(round(t, 4), round(s / top, 3)) for t, s, _ in kept]

    def level(self, a, b):
        """The loudest 50 ms between a and b (dBFS)."""
        i0 = max(0, int(a * SR / HOP))
        i1 = max(i0 + 1, int((b - WIN / SR) * SR / HOP) + 1)
        seg = self.loud[i0 : min(i1, len(self.loud))]
        return float(seg.max()) if len(seg) else -120.0

    def audible(self, a, b, above=10.0):
        return self.level(a, b) > self.floor + above

    def quiet_from(self, t, limit):
        """Where the sound has died down after t (80 ms below the floor + 6 dB), at most `limit`."""
        k = int(t * SR / HOP)
        run, need = 0, int(0.08 * SR / HOP)
        while k < len(self.loud) and k * HOP / SR < limit:
            run = run + 1 if self.loud[k] < self.floor + 6.0 else 0
            if run >= need:
                return (k - need + 1) * HOP / SR
            k += 1
        return limit

    def ring_out(self, t, limit):
        """How long what sounds at t rings on by itself: while it dies away (at least DECAY_DB a
        second, after a short hold). A sound that holds or swells is the next action's: stop there."""
        k0 = int(t * SR / HOP)
        if k0 >= len(self.loud):
            return t
        start = float(self.loud[k0])
        k = k0
        while k < len(self.loud) and k * HOP / SR < limit:
            dt = (k - k0) * HOP / SR
            if self.loud[k] < self.floor + 6.0:
                return k * HOP / SR
            if self.loud[k] > start + 3.0 - max(0.0, dt - 0.06) * DECAY_DB:
                return max(t, k * HOP / SR - 0.02) if dt > 0.06 else t + 0.06
            k += 1
        return min(limit, k * HOP / SR)

    def hits_in(self, a, b):
        return [t for t, _ in self.hits if a <= t < b]

    def next_hit(self, after):
        return next((t for t, _ in self.hits if t > after), None)

    def piece(self, a, b, fade_out):
        i0, i1 = int(round(a * SR)), int(round(b * SR))
        y = self.x[max(0, i0) : max(0, min(len(self.x), i1))].copy()
        if i0 < 0:
            y = np.concatenate([np.zeros(-i0, np.float32), y])
        n_in, n_out = min(len(y), int(FADE_IN * SR)), min(len(y) // 2, int(fade_out * SR))
        if n_in:
            y[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)
        if n_out:
            y[-n_out:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, n_out))).astype(np.float32)
        return y


@lru_cache(maxsize=24)
def clip_sound(path: str) -> ClipSound:
    return ClipSound(path)


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def resolve_clip(clip, frames_root: Path) -> Path | None:
    """The video a frames folder came from; when the workspace moved (another PC, another drive)
    the path written at extraction may be stale: look beside the frames for the same file name."""
    if not clip:
        return None
    p = Path(clip)
    if p.exists():
        return p
    for c in (frames_root.parent / "clips" / p.name, frames_root / p.name, frames_root.parent / p.name):
        if c.exists():
            return c
    return None


class Track:
    """A frames folder's records traced back to their video: record index -> seconds into the clip."""

    def __init__(self, frames_root: Path, name: str):
        self.name = name
        self.meta = _read(frames_root / f"{name}.json") or {}
        self.recs = self.meta.get("frames", [])
        src_name = self.meta.get("source")
        smeta = _read(frames_root / f"{src_name}.json") if src_name else None
        if smeta:
            self.vfps = float(smeta.get("fps", 24))
            srecs = smeta.get("frames", [])
            start = int(smeta.get("start", 0))

            def vf(k):
                r = self.recs[k] if 0 <= k < len(self.recs) else None
                sk = int(r["src"]) if r and "src" in r else k
                s = srecs[sk] if 0 <= sk < len(srecs) else None
                return float(s["src"]) if s and "src" in s else float(sk + start)

            self.clip = resolve_clip(smeta.get("clip") or self.meta.get("clip"), frames_root)
        else:
            self.vfps = float(self.meta.get("fps", 24))
            start = int(self.meta.get("start", 0))

            def vf(k):
                r = self.recs[k] if 0 <= k < len(self.recs) else None
                return float(r["src"]) if r and "src" in r else float(k + start)

            self.clip = resolve_clip(self.meta.get("clip"), frames_root)
        self.video_frame = vf

    def time(self, k: int) -> float:
        return self.video_frame(k) / self.vfps


def footfalls(track: Track) -> list:
    """Records where a foot lands: the silhouette's lowest point comes down onto the ground line."""
    idx = [k for k, r in enumerate(track.recs) if r and "bottom" in r]
    if len(idx) < 12:
        return []
    bot = np.array([track.recs[k]["bottom"] for k in idx], float)
    lands = []

    for s in range(0, len(idx), 24):
        part = slice(max(0, s - 12), min(len(idx), s + 36))
        b = bot[part]
        ground, low = np.percentile(b, 90), np.percentile(b, 5)
        span = ground - low
        if span < 6.0 or span > 80.0:
            continue
        thr = ground - 0.15 * span
        for q in range(max(1, s), min(len(idx), s + 24)):
            if bot[q] >= thr > bot[q - 1] and idx[q] - idx[q - 1] == 1:
                lands.append(idx[q])
    return sorted(set(lands))


def measure_lag(track: Track, cs: ClipSound):
    """Seconds the sound runs behind the picture, from the footfalls seen and heard; None when the
    clip has too few footfalls or they cannot be heard clearly."""
    lands = footfalls(track)
    if len(lands) < 3 or not cs.ok:
        return None
    lags = np.arange(LAG_RANGE[0], LAG_RANGE[1] + 1e-9, 0.005)
    seen = np.array([track.time(k) for k in lands])
    score = []
    for L in lags:
        i = np.round((seen + L) * SR / HOP).astype(int)
        s = 0.0
        for q in i:
            if 0 <= q < len(cs.env):
                s += float(cs.env[max(0, q - 2) : q + 3].max())
        score.append(s)
    score = np.asarray(score)
    best = int(score.argmax())
    if score[best] < 2.0 * float(np.median(score)) + 1e-9:
        return None
    if best in (0, len(lags) - 1):
        return None
    return round(float(lags[best]), 3)


def turn_frames(track: Track) -> list:
    """Records where the hero turns round: the facing flips and holds on both sides."""
    face = np.array([float(np.sign(r.get("facing", 0))) if r else 0.0 for r in track.recs])
    if not np.any(face) or len(face) < 12:
        return []
    avg = ndimage.uniform_filter1d(face, 9, mode="nearest")
    out, k = [], 5
    while k < len(avg) - 5:
        if (avg[k - 5] <= -0.5 and avg[k + 4] >= 0.5) or (avg[k - 5] >= 0.5 and avg[k + 4] <= -0.5):
            z = k - 5 + int(np.argmin(np.abs(avg[k - 5 : k + 5])))
            if not out or z - out[-1] > 12:
                out.append(z)
            k += 10
        else:
            k += 1
    return out


def cut_anim(cs: ClipSound, times, vfps: float, lag: float, loop: bool):
    """Pieces of one animation's sound: [(frame, start s, end s, fade-out s)] in the clip's own time.

    times: video seconds of each frame of the animation (in playing order)."""
    A = np.asarray(times, float) + lag
    n = len(A)
    if n == 0 or not cs.ok:
        return []
    fr = 1.0 / vfps
    t0, t1 = float(A[0]), float(A[-1]) + fr
    lo = t0 if loop else t0 - PRE_FRAMES * fr
    hits = cs.hits_in(lo - 1e-6, t1)

    def frame_of(t):
        return max(0, min(n - 1, int(np.searchsorted(A, t + 1e-4, "right")) - 1))

    starts = sorted({frame_of(h) for h in hits})
    if not loop:
        first = float(A[starts[0]]) if starts else t1
        if (not starts or starts[0] != 0) and cs.audible(t0, first):
            starts.insert(0, 0)
    out = []
    for j, f in enumerate(starts):
        a = float(A[f])
        if f == 0 and not loop:
            pre = [h for h in hits if h < a]
            if pre:
                a = max(0.0, min(pre) - 0.004)
        if j + 1 < len(starts):
            b, fade = float(A[starts[j + 1]]), FADE_OUT
        elif loop:
            own = next((h for h in hits if frame_of(h) == f), a)
            nxt = cs.next_hit(own + MIN_GAP)
            b = min(nxt - 0.004 if nxt else a + LOOP_PIECE_MAX, a + LOOP_PIECE_MAX)
            fade = FADE_OUT if nxt and nxt - 0.004 < a + LOOP_PIECE_MAX else TAIL_FADE
        else:
            nxt = cs.next_hit(max(t1, a + MIN_GAP) - 1e-6)
            limit = min(t1 + TAIL_MAX, nxt - 0.004 if nxt is not None else cs.dur)
            b = max(cs.ring_out(t1, limit), t1) if limit > t1 else limit
            fade = TAIL_FADE
        b = min(b, cs.dur)
        if b - a >= 0.03:
            out.append((f, a, b, min(fade, (b - a) / 3)))
    if loop and out:
        out = [p for p in out if cs.audible(p[1], p[2], 8.0)]
    return out


def turn_pieces(track: Track, cs: ClipSound, lag: float, frames=None):
    """[(start s, end s)] of each turn filmed in a clip: from the first hit of the skid on, until it
    dies down (or the next step after the turn's window). frames: where the turns are (records), when
    the builder knows better than the facing the pose model saw (it misses some turns)."""
    out = []
    for k in frames if frames else turn_frames(track):
        a = track.time(max(0, k + TURN_WINDOW[0])) + lag
        b = track.time(min(len(track.recs) - 1, k + TURN_WINDOW[1])) + lag
        if not cs.audible(a, b, 12.0):
            continue
        hits = cs.hits_in(a, b)
        if not hits:
            hits = [h for h in cs.hits_in(a - 0.15, a)][-1:]
        if not hits:
            continue
        start = hits[0] - 0.006
        end = min(cs.quiet_from(b, b + 0.3), start + TURN_MAX, cs.dur)
        if end - start >= 0.12:
            out.append((round(start, 4), round(end, 4)))
    return out


def sound_groups(cs: ClipSound, a: float, b: float, quiet: float = 0.2):
    """[(start s, end s)] of each sound between a and b, split where it is quiet for `quiet` seconds:
    a turn on the spot filmed as a turntable is a shuffle or two of the feet with silence between."""
    k0, k1 = max(0, int(a * SR / HOP)), min(len(cs.loud), int(b * SR / HOP))
    on = cs.loud[k0:k1] > cs.floor + 12.0
    out, start, gap = [], None, 0
    for i, v in enumerate(on):
        if v:
            start = i if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap * HOP / SR >= quiet:
                out.append((start, i - gap + 1))
                start, gap = None, 0
    if start is not None:
        out.append((start, len(on) - gap))
    spans = []
    for i0, i1 in out:
        t0 = (k0 + i0) * HOP / SR
        t1 = (k0 + i1) * HOP / SR + WIN / SR
        hits = cs.hits_in(t0 - 0.05, t1)
        t0 = hits[0] - 0.006 if hits else t0
        if t1 - t0 >= 0.15:
            spans.append((round(t0, 4), round(min(t1 + 0.05, t0 + TURN_MAX), 4)))
    return spans


def _limit(y):
    """Keep peaks under -1 dBFS: a fast gain envelope rather than clipping."""
    env = ndimage.maximum_filter1d(np.abs(y), 240)
    g = np.minimum(1.0, PEAK / np.maximum(env, 1e-9))
    g = ndimage.uniform_filter1d(g, 240)
    return (y * g).astype(np.float32)


def write_audio(y: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    r = subprocess.run(
        [
            ffmpeg(),
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-i",
            "-",
            *FORMAT["args"],
            str(tmp),
        ],
        input=np.ascontiguousarray(y, np.float32).tobytes(),
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write {path.name}: {r.stderr.decode(errors='ignore')[-300:]}")
    tmp.replace(path)


def _short_peak_db(y):
    if len(y) < WIN:
        return float(_db(np.sqrt(np.mean(y.astype(np.float64) ** 2)) if len(y) else 0.0))
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    ms = (c[WIN:] - c[:-WIN]) / WIN
    return float(_db(np.sqrt(max(float(ms.max()), 0.0))))


def add_to_pack(
    pack_dir,
    frames_root,
    prefix: str = "hero",
    log=print,
    kinds=None,
    turns: bool = True,
    turn_hints: dict | None = None,
) -> dict:
    """Give a built pack (<pack_dir>/<prefix>.json) the sound of its clips: `sounds` on every
    animation that has any, `sound` at the top (delays measured, extras such as `turn`). Pieces are
    written to <pack_dir>/sound/; the old ones are replaced. Returns the pack's `sound` summary.
    turn_hints: {frames name: [records where the hero turns round]}, e.g. a 2D hero's segmentation
    (first_left, final_start); without, the turns are found where the facing flips."""
    pack_dir, frames_root = Path(pack_dir), Path(frames_root)
    path = pack_dir / f"{prefix}.json"
    pack = json.loads(path.read_text(encoding="utf-8"))
    sdir = pack_dir / "sound"
    if sdir.exists():
        for old in sdir.glob("*"):
            if old.is_file():
                old.unlink()
    tracks = {}

    def track(name):
        if name not in tracks:
            tracks[name] = Track(frames_root, name)
        return tracks[name]

    lags, measured = {}, {}
    anims = pack.get("animations", {})
    for an, a in anims.items():
        tr = track(a["clip"])
        if tr.clip is None or tr.clip.name in measured:
            continue
        cs = clip_sound(str(tr.clip))
        measured[tr.clip.name] = measure_lag(tr, cs) if cs.ok else None
    good = [v for v in measured.values() if v is not None]
    default = float(np.median(good)) if good else LAG
    for name, v in measured.items():
        lags[name] = v if v is not None else default

    pieces = {}
    groups = {}
    for an, a in anims.items():
        kind = kind_of(an)
        if kinds is not None and kind not in kinds:
            continue
        if a.get("pingpong"):
            continue
        tr = track(a["clip"])
        if tr.clip is None:
            continue
        cs = clip_sound(str(tr.clip))
        if not cs.ok:
            continue
        lag = lags.get(tr.clip.name, default)
        times = [tr.time(int(f["src"])) for f in a["frames"]]
        cut = cut_anim(cs, times, tr.vfps, lag, bool(a.get("loop")))
        if not cut:
            continue
        ys = [(f, p0, p1, fade, cs.piece(p0, p1, fade)) for f, p0, p1, fade in cut]
        loud = max(_short_peak_db(y) for *_, y in ys)
        if loud < cs.floor + 10.0:
            continue
        pieces[an] = (kind, tr.clip.name, ys)
        key = (tr.clip.name, kind)
        groups[key] = max(groups.get(key, -120.0), loud)

    extras = {}
    if turns:
        seen = set()
        for an, a in anims.items():
            if kind_of(an) != "step":
                continue
            tr = track(a["clip"])
            if tr.clip is None or tr.clip.name in seen:
                continue
            seen.add(tr.clip.name)
            cs = clip_sound(str(tr.clip))
            if not cs.ok:
                continue
            hint = (turn_hints or {}).get(a["clip"])
            for p0, p1 in turn_pieces(tr, cs, lags.get(tr.clip.name, default), hint):
                y = cs.piece(p0, p1, TAIL_FADE)
                extras.setdefault("turn", []).append((tr.clip.name, p0, p1, y))
                key = (tr.clip.name, "turn")
                groups[key] = max(groups.get(key, -120.0), _short_peak_db(y))

    for an, a in anims.items():
        if kind_of(an) != "turn" or (kinds is not None and "turn" not in kinds):
            continue

        tr = track(a["clip"])
        if tr.clip is None:
            continue
        cs = clip_sound(str(tr.clip))
        if not cs.ok:
            continue
        lag = lags.get(tr.clip.name, default)
        times = [tr.time(int(f["src"])) for f in a["frames"]]
        for p0, p1 in sound_groups(cs, min(times) + lag, max(times) + lag + 1.0 / tr.vfps):
            y = cs.piece(p0, p1, TAIL_FADE)
            extras.setdefault("turn", []).append((tr.clip.name, p0, p1, y))
            key = (tr.clip.name, "turn")
            groups[key] = max(groups.get(key, -120.0), _short_peak_db(y))

    gains = {k: float(np.clip(LEVELS[k[1]] - v, -30.0, MAX_BOOST_DB)) for k, v in groups.items()}
    total, files = 0.0, 0
    for an, (kind, clip, ys) in pieces.items():
        g = 10.0 ** (gains[(clip, kind)] / 20.0)
        out = []
        for i, (f, p0, p1, fade, y) in enumerate(ys):
            rel = f"sound/{an}-{i}{FORMAT['ext']}"
            yy = _limit(y * g)
            write_audio(yy, pack_dir / rel)
            out.append(
                {
                    "frame": int(f),
                    "file": rel,
                    "seconds": round(len(y) / SR, 3),
                    "db": round(_short_peak_db(yy), 1),
                }
            )
            total += len(y) / SR
            files += 1
        anims[an]["sounds"] = out

        cover = {}
        for ev in anims[an].get("events", []):
            before = [ev["frame"] - o["frame"] for o in out if o["frame"] <= ev["frame"] + 1]
            cover[f"{ev.get('type')}@{ev['frame']}"] = min(before) if before else None
        log(
            an,
            kind,
            len(out),
            "pieces",
            f"{gains[(clip, kind)]:+.1f} dB",
            [o["frame"] for o in out],
            *(["events: piece starts this many frames before", cover] if cover else []),
        )
    for an, a in anims.items():
        if an not in pieces:
            a.pop("sounds", None)
    ex_out = {}
    for name, items in extras.items():
        for i, (clip, p0, p1, y) in enumerate(items):
            g = 10.0 ** (gains[(clip, name)] / 20.0)
            rel = f"sound/x-{name}-{i}{FORMAT['ext']}"
            yy = _limit(y * g)
            write_audio(yy, pack_dir / rel)
            ex_out.setdefault(name, []).append(
                {
                    "file": rel,
                    "seconds": round(len(y) / SR, 3),
                    "clip": clip,
                    "from": round(p0, 3),
                    "db": round(_short_peak_db(yy), 1),
                }
            )
            total += len(y) / SR
            files += 1
        log(name, len(items), "pieces")
    summary = {
        "made": time.strftime("%Y-%m-%d %H:%M"),
        "lag": lags,
        "lag_measured": {k: v for k, v in measured.items() if v is not None},
        "gain_db": {f"{c}:{k}": round(v, 1) for (c, k), v in gains.items()},
        "extras": ex_out,
        "files": files,
        "seconds": round(total, 2),
        "note": "Each animation's `sounds` are pieces of the sound filmed with its own frames (cut at the hits, the "
        "generator's delay taken off): play a piece when its frame is shown. extras.turn: the skid of a turn filmed.",
    }
    pack["sound"] = summary
    write_json(path, pack)
    return summary


def sheet(pack_dir, out_png, prefix: str = "hero") -> Path:
    """The pieces of every animation drawn as waveforms on one sheet, with the frame each starts on."""
    import cv2

    pack_dir = Path(pack_dir)
    pack = json.loads((pack_dir / f"{prefix}.json").read_text(encoding="utf-8"))
    rows = [(an, a) for an, a in pack.get("animations", {}).items() if a.get("sounds")]
    rows += [
        (f"extra {k}", {"sounds": [{"frame": 0, **v} for v in vs], "fps": 24, "frames": [0]})
        for k, vs in pack.get("sound", {}).get("extras", {}).items()
    ]
    W, H, L = 1400, 90, 170
    img = np.full((max(1, len(rows)) * H, W, 3), 24, np.uint8)
    px_per_s = (W - L - 10) / 2.0
    for r, (an, a) in enumerate(rows):
        y0 = r * H
        cv2.putText(img, an, (6, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        fps = float(a.get("fps", 24))
        cv2.putText(
            img,
            f"{len(a['frames'])} fr @ {fps:g}",
            (6, y0 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1,
        )
        mid = y0 + H // 2
        cv2.line(img, (L, mid), (W - 10, mid), (60, 60, 60), 1)
        end = len(a["frames"]) / fps
        cv2.line(
            img, (L + int(end * px_per_s), y0 + 4), (L + int(end * px_per_s), y0 + H - 4), (90, 90, 160), 1
        )
        for i, s in enumerate(a["sounds"]):
            y = load(str(pack_dir / s["file"]))
            if y is None:
                continue
            x0 = L + int(s["frame"] / fps * px_per_s)
            col = (80, 200, 255) if i % 2 == 0 else (120, 255, 140)
            n = max(1, int(len(y) / SR * px_per_s))
            for q in range(n):
                seg = y[int(q * len(y) / n) : int((q + 1) * len(y) / n)]
                if len(seg) and x0 + q < W - 10:
                    h = int(min(1.0, float(np.abs(seg).max())) * (H // 2 - 6))
                    cv2.line(img, (x0 + q, mid - h), (x0 + q, mid + h), col, 1)
            cv2.line(img, (x0, y0 + 4), (x0, y0 + H - 4), (255, 255, 255), 1)
            cv2.putText(
                img, str(s["frame"]), (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1
            )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)
    return out_png


def describe(clip) -> dict:
    cs = ClipSound(clip)
    if not cs.ok:
        return {"clip": str(clip), "sound": False}
    return {
        "clip": str(clip),
        "sound": True,
        "seconds": round(cs.dur, 2),
        "floor_db": round(cs.floor, 1),
        "loudest_db": round(float(cs.loud.max()), 1),
        "hits": [t for t, _ in cs.hits],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sound from generated clips for sprite packs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("pack_dir")
    p.add_argument("--frames", help="the frames folder the pack was built from (default: <project>/frames)")
    p.add_argument("--prefix", default="hero")
    p.add_argument("--no-turns", action="store_true")
    c = sub.add_parser("clip")
    c.add_argument("video")
    s = sub.add_parser("sheet")
    s.add_argument("pack_dir")
    s.add_argument("out")
    args = ap.parse_args(argv)
    if args.cmd == "pack":
        pd = Path(args.pack_dir)
        fr = (
            Path(args.frames)
            if args.frames
            else next((q / "frames" for q in pd.parents if (q / "frames").is_dir()), None)
        )
        if fr is None:
            raise SystemExit("no frames folder found above the pack: pass --frames")
        print(json.dumps(add_to_pack(pd, fr, args.prefix, turns=not args.no_turns), indent=1))
    elif args.cmd == "clip":
        print(json.dumps(describe(args.video), indent=1))
    else:
        print(sheet(args.pack_dir, args.out))


if __name__ == "__main__":
    main()
