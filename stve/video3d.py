"""Build a view-dependent character from a turntable and directional videos."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from stve import paths

ALL = ["s", "se", "e", "ne", "n", "nw", "w", "sw"]
WORDS = {
    "s": "facing the camera, seen from the front",
    "sw": "turned three-quarters toward the camera, facing left of it",
    "w": "in strict side view, facing left",
    "nw": "turned three-quarters away from the camera, facing left",
    "n": "facing away from the camera, seen from directly behind",
    "ne": "turned three-quarters away from the camera, facing right",
    "e": "in strict side view, facing right",
    "se": "turned three-quarters toward the camera, facing right of it",
}
ANCHOR_DEG = {"s": 0.0, "sw": 45.0, "w": 90.0, "nw": 135.0, "n": 180.0, "se": 45.0, "e": 90.0, "ne": 135.0}
NIGHT = (46, 20, 24)


def jload(p, fallback=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return fallback


def conf_of(root: Path) -> dict:
    c = jload(root / ".stve" / "project.json", {}) or {}
    if c.get("kind") != "video3d":
        raise SystemExit(f"{root} is not a video3d project (.stve/project.json kind)")
    c.setdefault("filmed", ["s", "sw", "w", "nw", "n"])
    c.setdefault("mirror", {"se": "sw", "e": "w", "ne": "nw"})
    c.setdefault("actions", {"idle": {"seconds": 4}, "run": {"skip_first": 12, "seconds": 5}})
    c.setdefault("borrow", {})
    c.setdefault("rings", {})
    c.setdefault("height_m", 1.7)
    c.setdefault("target_height", 284)
    return c


def rings_of(c: dict) -> list:
    """The camera heights the character is filmed at. The eye ring always comes first; its
    files carry no suffix (it is the character as first built)."""
    eye = dict(c["rings"].get("eye") or {})
    out = [
        {
            "name": "eye",
            "elevation": float(eye.get("elevation", 0.0)),
            "suffix": "",
            "base": "",
            "pick": eye.get("turntable_frames") or c.get("turntable_frames") or {},
        }
    ]
    for name, spec in c["rings"].items():
        if name != "eye":
            out.append(
                {
                    "name": name,
                    "elevation": float(spec.get("elevation", 40.0)),
                    "suffix": "@" + name,
                    "base": name,
                    "pick": spec.get("turntable_frames") or {},
                    "rise_frame": spec.get("rise_frame"),
                    "takes_over": spec.get("takes_over_deg"),
                    "from_climb": bool(spec.get("from_climb")),
                    "actions": spec.get("actions"),
                }
            )
    return out


def climb_conf(c: dict):
    """The climbs: {"elevation": where the shot should end (degrees), "from_deg": the camera height above which
    standing pictures come from the climbs, "every_deg": one picture every so many degrees, "depth": the body's depth
    as a share of its height (how much of it shows from above)}, or None."""
    cl = c.get("climb")
    if not cl:
        return None
    return {
        "elevation": float(cl.get("elevation", 55)),
        "from_deg": float(cl.get("from_deg", 18)),
        "every_deg": float(cl.get("every_deg", 1.5)),
        "depth": float(cl.get("depth", 0.15)),
        "max_deg": float(cl.get("max_deg", 90.0)),
        "catch_up_deg": float(cl.get("catch_up_deg", 6.0)),
    }


def climb_path(root: Path, d: str, c: dict) -> dict:
    """The camera's height in every frame of clips/climb-<d>.mp4.

    The camera keeps its distance (her width across the picture holds), so what shrinks is her height:
    a figure of depth D and height H seen from e degrees above is H*cos(e) + D*sin(e) tall. That gives e
    for each frame. Only the rising part is used, up to the frame where she is shortest: the generator
    brought the camera back down at the end of every test shot, whatever the words said."""
    import cv2
    import numpy as np

    clip = root / "clips" / f"climb-{d}.mp4"
    cache = root / ".stve" / f"climb-{d}.json"
    posef = root / "frames" / f"climb-{d}.json"
    have_pose = posef.exists() and posef.stat().st_mtime >= clip.stat().st_mtime
    old = jload(cache)
    if (
        old
        and old.get("v") == 4
        and cache.stat().st_mtime >= clip.stat().st_mtime
        and (old.get("method") == "pose" or not have_pose)
    ):
        return old
    cap = cv2.VideoCapture(str(clip))
    hs, ws, bg = [], [], None
    while True:
        ok, im = cap.read()
        if not ok:
            break
        g = im.astype(np.int16)
        if bg is None:
            bg = np.median(np.concatenate([g[:40, :40].reshape(-1, 3), g[:40, -40:].reshape(-1, 3)]), axis=0)
        mask = np.abs(g - bg).sum(axis=2) > 60
        mask[int(im.shape[0] * 0.78) :, int(im.shape[1] * 0.87) :] = False
        ys, xs = np.nonzero(mask)
        hs.append(float(ys.max() - ys.min()) if len(ys) else np.nan)
        ws.append(float(xs.max() - xs.min()) if len(xs) else np.nan)
    cap.release()
    h, w = np.array(hs), np.array(ws)
    n = len(h)

    def med(a, r):
        return np.array([np.nanmedian(a[max(0, k - r) : k + r + 1]) for k in range(len(a))])

    hm = med(h, 4)
    zoom = np.clip(med(w, 24) / np.nanmedian(w[:12]), 0.9, 1.1)
    top = int(np.nanargmin(hm[n // 4 :]) + n // 4)
    r = hm / (np.nanmedian(hm[:6]) * zoom)
    depth = climb_conf(c)["depth"]
    grid = np.radians(np.arange(0.0, 89.0, 0.25))
    look = np.cos(grid) + depth * np.sin(grid)
    elev = []
    for k in range(top + 1):
        if not np.isfinite(r[k]) or r[k] >= 1.0:
            elev.append(0.0)
        else:
            elev.append(float(np.degrees(grid[int(np.argmin(np.abs(look - r[k])))])))
    elev[:6] = [0.0] * min(6, len(elev))
    elev = _rising(elev)
    method = "outline"
    if have_pose:
        recs = (jload(posef) or {}).get("frames") or []
        L, SW = np.full(len(recs), np.nan), np.full(len(recs), np.nan)
        for k, rec in enumerate(recs):
            if rec and rec.get("bottom", 0) < 1074 and rec.get("top", 99) > 3:
                kp = np.asarray(rec["kp"], np.float64)
                if min(kp[5, 2], kp[6, 2], kp[15, 2], kp[16, 2]) > 0.2:
                    L[k] = 0.5 * (kp[15, 1] + kp[16, 1]) - 0.5 * (kp[5, 1] + kp[6, 1])
                    SW[k] = abs(kp[5, 0] - kp[6, 0])
        if len(recs) == n and np.isfinite(L).sum() > 0.8 * n:
            Lm = med(L, 4)
            zp = med(SW, 24) / np.nanmedian(SW[:12]) if d != "w" and d != "e" else zoom.copy()
            zp = np.clip(zp / zp[0], 0.85, 1.15)
            ep = np.degrees(np.arccos(np.clip(Lm / (np.nanmedian(Lm[:6]) * zp), 0.0, 1.0)))

            ep = med(ep, 12)
            top = int(np.nanargmax(ep[: n - 3]))
            seq = np.nan_to_num(ep[: top + 1])
            seq[:6] = 0.0
            elev = _rising(seq)
            method = "pose"
    out = {
        "frames": n,
        "top_frame": top,
        "top_deg": round(float(elev[-1]), 1),
        "elev": [round(float(e), 2) for e in elev],
        "zoom": [round(float(z), 4) for z in zoom],
        "method": method,
        "v": 4,
    }
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def _rising(y) -> list:
    """The closest never-falling curve to y (pool adjacent violators): a lone high value is averaged with its
    neighbours instead of lifting everything after it, as a running maximum would."""
    blocks = []
    for v in (float(x) for x in y):
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            sm, cnt = blocks.pop()
            blocks[-1][0] += sm
            blocks[-1][1] += cnt
    out = []
    for sm, cnt in blocks:
        out += [sm / cnt] * cnt
    return out


def climb_frame_at(path: dict, deg: float) -> int:
    """The first frame of a climb that looks from `deg` degrees or higher (its top frame when it never gets there)."""
    for k, e in enumerate(path["elev"]):
        if e >= deg:
            return k
    return path["top_frame"]


HEAD = (
    "Animate this 2D game character exactly as drawn: keep the same hand-painted cel-shaded 2D art style, ink outlines, "
    "colors, costume and proportions. "
)
TAIL = (
    " The character stays at the center of the frame and stays exactly the same size: it does not move forward, backward "
    "or sideways. Locked camera: it never moves, never zooms and never cuts. Its hands are empty. No visual effects at "
    "all: no glow, no fire, no dust, no speed lines, no motion blur, no particles, no magic. Plain flat light-grey "
    "background the whole time, no floor, no shadow, no scenery, no other objects, no text."
)


def prompt(action: str, d: str, elevation: float = 0.0, describe: str = "") -> str:
    hidden = (
        ("The parts of the character that this image does not show look like this: " + describe.strip() + " ")
        if describe.strip()
        else ""
    )
    high = elevation >= 15.0
    angle = (
        "seen from this exact high camera angle, looking down at the character from above"
        if high
        else "seen from this exact camera angle"
    )

    hold = (
        (
            " The camera stays exactly this high for the whole video and never comes down toward eye level: in every frame the "
            "top of the head and the tops of the shoulders are seen from above exactly as much as in the image, and the body and "
            "legs look exactly as short, foreshortened by the high angle, as in the image. The character does not grow taller or "
            "longer as it moves: its head stays at about the same height in the frame and its planted foot always lands exactly "
            "where its feet stand in the image."
        )
        if high
        else ""
    )
    if action == "climb":
        return (
            "Keep this 2D game character exactly as drawn: the same hand-painted cel-shaded 2D art style, ink outlines, colors, "
            "costume, hair and proportions. "
            + hidden
            + "The character stays in this exact standing pose for the whole video, "
            + WORDS[d]
            + ", breathing calmly as in an idle animation: it does not walk, turn or gesture, and its hair and clothes keep exactly "
            "the shape and the length they have in the image: there is no wind at all. Only the camera moves, like a crane shot: "
            "it rises straight up, slowly and steadily, at a constant speed, for the whole video, tilting down to keep the character "
            "centered. The camera stays on exactly the same side of the character the whole time: it does not move around the "
            "character and does not swing toward its front or its back, so the character is seen in exactly the same view from the "
            "first frame to the last, only from higher and higher. The camera keeps the same distance from the character the whole "
            "time: it does not zoom in or out and does not move closer or further away. It rises at the same speed from start to "
            "end and never moves back down. It starts exactly at eye level, as in this image, and climbs all the way to a steep "
            f"high angle: in the last frame it looks down at the character from about {int(round(max(elevation, 30)))} degrees "
            "above, so that the top of the head and the tops of the shoulders are clearly seen from above, like the camera of "
            "an isometric strategy game. The camera is far away and uses a long lens: there is no "
            "wide-angle distortion, the head does not grow and the legs do not shrink; the character keeps exactly its proportions "
            "and stays the same size in the frame; only the viewing angle changes. The whole body, from the top of the head to the "
            "soles of the feet, stays inside the frame with space around it the whole time. Plain flat light-grey background the "
            "whole time, no floor, no ground lines, no shadow, no scenery, no other objects, no text. No visual effects at all."
        )
    if action == "rise":
        return (
            "Keep this 2D game character exactly as drawn: the same hand-painted cel-shaded 2D art style, ink outlines, colors, "
            "costume and proportions. The character stands perfectly still in this exact pose for the whole video, like a statue: "
            "it does not move, turn, walk or gesture. Only the camera moves: it rises smoothly in an arc up and over the character "
            "while tilting down to keep the character centered, starting at eye level in front of the character and ending high "
            f"above and in front of it, looking down at the character from a steep high angle of about {int(round(max(elevation, 30)))} "
            "degrees, like the camera of an isometric or top-down strategy game. At the end the top of the head and the shoulders are "
            "seen from above and the body appears foreshortened. The whole character stays in frame, at the same distance, the whole "
            "time. Plain flat light-grey background the whole time, no floor, no ground lines, no shadow, no scenery, no other "
            "objects, no text. No visual effects at all."
        )
    if action == "turntable":
        return (
            HEAD
            + hidden
            + "Character turntable for a game"
            + (", " + angle if high else "")
            + ": the character relaxes into a neutral "
            "standing pose with both arms hanging down at its sides and its feet together, and turns slowly on the spot through one "
            "full 360-degree rotation at a constant speed, like a model on a rotating display stand, so that it is seen from the "
            "front, from one side, from behind, from the other side and from the front again. It does not walk, does not gesture and "
            "keeps the same neutral pose the whole time; only the turning moves its hair and clothes slightly. Locked camera: it "
            "never moves, never zooms and never cuts"
            + (", and it keeps looking down from exactly this height and angle" if high else "")
            + ", and the character stays the same size at the center of the frame, whole body visible from head to feet. Its hands are "
            "empty. No visual effects at all: no glow, no fire, no particles, no magic. Plain flat light-grey background the whole "
            "time, no floor, no shadow, no scenery, no other objects, no text."
        )
    game = "an isometric action game" if high else "a video game"
    if action == "run":
        return (
            HEAD + f"Seamless looping run cycle for {game}, " + angle + ": the character runs in place "
            "on the spot with an energetic athletic run, as if on a treadmill, "
            + WORDS[d]
            + ", exactly as in the image. It keeps "
            "exactly this body orientation the whole time and never turns. Arms pumping, knees lifting high, feet leaving the "
            "ground, hair and clothes bouncing with each stride." + hold + TAIL
        )
    if action == "idle":
        return (
            HEAD + f"Seamless looping idle animation for {game}, " + angle + ": the character stays in "
            "this exact standing pose, "
            + WORDS[d]
            + ", for the whole video, breathing calmly with a gentle rise and fall of the "
            "chest and shoulders and a subtle weight shift. Its hair keeps exactly the shape and the length it has in the "
            "image and its clothes barely move: there is no wind at all. Its feet stay planted: no walking, no turning, no "
            "gestures." + hold + TAIL
        )
    if action == "walk":
        return (
            HEAD + f"Seamless looping walk cycle for {game}, " + angle + ": the character walks in "
            "place on the spot at a relaxed, even pace, as if on a treadmill, "
            + WORDS[d]
            + ", exactly as in the image. It keeps "
            "exactly this body orientation the whole time and never turns." + hold + TAIL
        )
    raise SystemExit(
        f'no prompt template for action "{action}": write one in the playbook\'s terms and add it here'
    )


MAX_GROWTH = 0.06
MAX_TAKES = 3
HELD_FRAMES = 30


def _upper_body(recs: list) -> list:
    """Per frame, the crown-to-hips length in pixels"""
    out = []
    for r in recs:
        kp = r.get("kp") if r else None
        if (
            kp
            and len(kp) == 17
            and min(kp[11][2], kp[12][2]) >= 0.3
            and r.get("top") is not None
            and (kp[11][1] + kp[12][1]) / 2 > r["top"]
        ):
            out.append((kp[11][1] + kp[12][1]) / 2 - r["top"])
        else:
            out.append(None)
    return out


def held_stretch(recs: list, first: int, limit: float = MAX_GROWTH, fps: int = 24) -> dict | None:
    """Where in a clip filmed from above the upper body keeps the length it has in the start
    picture: each frame is judged by the median within half a step of it, as growth over the
    first three frames. A camera that sinks only later in a clip leaves its first part usable: the
    build takes the loop from there. Returns the longest held stretch from `first` on, and the
    growth of the whole clip after it (the median)."""
    ub = _upper_body(recs)
    start = sorted(v for v in ub[:3] if v)
    later = sorted(v for v in ub[first:] if v)
    if not start or len(later) < 10:
        return None
    v0 = start[len(start) // 2]
    w = max(2, fps // 4)
    grow = []
    for k in range(len(ub)):
        near = sorted(v for v in ub[max(0, k - w) : k + w + 1] if v)
        grow.append(near[len(near) // 2] / v0 - 1.0 if near else None)
    best, s = (0, None, None), None
    for k in range(first, len(ub)):
        ok = grow[k] is not None and grow[k] <= limit
        if ok and s is None:
            s = k
        if s is not None and (not ok or k == len(ub) - 1):
            e = k if ok else k - 1
            if e - s + 1 > best[0]:
                best = (e - s + 1, s, e)
            s = None
    return {
        "growth": round(later[len(later) // 2] / v0 - 1.0, 4),
        "held": best[0],
        "start": best[1],
        "end": best[2],
    }


def camera_sank(root: Path, key: str, clip: Path, skip: int = 12) -> dict | None:
    """Did the camera sink toward eye level"""
    fj = root / "frames" / f"{key}.json"
    if not clip.exists() or not fj.exists() or fj.stat().st_mtime + 1 < clip.stat().st_mtime:
        return None
    hs = held_stretch((jload(fj, {}) or {}).get("frames") or [], skip)
    if hs is None:
        return None
    growth = hs["growth"]
    rec_path = root / ".stve" / "drift.json"
    rec = jload(rec_path, {}) or {}
    takes = rec.setdefault(key, {})
    sig = f"{clip.stat().st_size}-{int(clip.stat().st_mtime)}"
    if sig not in takes:
        takes[sig] = round(growth, 4)
        rec_path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    sank = growth > MAX_GROWTH and hs["held"] < HELD_FRAMES
    return {
        "growth": round(growth, 4),
        "sank": sank,
        "held": hs["held"],
        "held_range": [hs["start"], hs["end"]],
        "takes": len(takes),
        "retake": sank and len(takes) < MAX_TAKES,
    }


def plan(root: Path) -> dict:
    """What the character needs, ring by ring, and what is there. The clips still to make come
    back as jobs, in the order they can be made (a ring's turntable before its direction clips)."""
    c = conf_of(root)
    rows, jobs, waits = [], [], []
    cl = climb_conf(c)
    if cl:
        for d in c["filmed"]:
            clip, startf = root / "clips" / f"climb-{d}.mp4", root / "staged" / f"climb-start-{d}.png"
            stale = clip.exists() and paths.source_changed(root, f"climb-{d}", startf)
            rows.append(
                {
                    "ring": "climb",
                    "action": "climb",
                    "direction": d,
                    "state": "made from an older start frame: make it again"
                    if stale
                    else "clip"
                    if clip.exists()
                    else "missing",
                }
            )
            if stale or not clip.exists():
                if not startf.exists():
                    waits.append(
                        "run the stage frames: it cuts each direction's climb start from its eye-level idle"
                    )
                    continue
                jobs.append(
                    {
                        "name": f"climb-{d}",
                        "file": str(startf),
                        "prompt": prompt("climb", d, cl["elevation"], str(c.get("describe") or "")),
                        "seconds": 15,
                        "res": "1080p",
                    }
                )
    for R in rings_of(c):
        sfx, elev = R["suffix"], R["elevation"]
        tt = root / "clips" / f"turntable{sfx}.mp4"
        start = root / "staged" / f"turntable-start{sfx}.png"
        if R.get("from_climb"):
            if not cl or not all((root / "clips" / f"climb-{d}.mp4").exists() for d in c["filmed"]):
                waits.append(
                    f'ring "{R["name"]}" comes from the climbs: make the climbs first (and give the project a "climb" entry)'
                )
                continue
        elif not tt.exists():
            if sfx and not start.exists():
                rise = root / "clips" / f"rise{sfx}.mp4"
                if not rise.exists():
                    jobs.append(
                        {
                            "name": f"rise{sfx}",
                            "file": str(root / "staged" / "dir-s.png"),
                            "prompt": prompt("rise", "s", elev),
                            "seconds": 5,
                            "res": "1080p",
                        }
                    )
                    waits.append(
                        f'ring "{R["name"]}": after the rise clip, run the stage frames (it cuts the ring\'s start image '
                        f"from the clip's last frame), then plan again for its turntable"
                    )
                else:
                    waits.append(
                        f'ring "{R["name"]}": run the stage frames to cut its start image from clips/rise{sfx}.mp4'
                    )
                continue
            jobs.append(
                {
                    "name": f"turntable{sfx}",
                    "file": str(start),
                    "prompt": prompt("turntable", "s", elev, str(c.get("describe") or "")),
                    "seconds": 8,
                    "res": "1080p",
                }
            )
            continue
        problem = picks_problem(root, R) if (R["pick"] and not R.get("from_climb")) else ""
        if problem:
            waits.append(problem)
            continue
        if not R["pick"] and not R.get("from_climb"):
            waits.append(
                f'ring "{R["name"]}": look at its turntable sheet (sheet --turntable'
                + (f', ring "{R["name"]}"' if sfx else "")
                + ") and write the five frame numbers into .stve/project.json "
                + (
                    f'("rings": {{"{R["name"]}": {{"turntable_frames": ...}}}})'
                    if sfx
                    else '("turntable_frames")'
                )
            )
            continue
        for action, spec in c["actions"].items():
            if R.get("actions") and action not in R["actions"]:
                continue
            for d in c["filmed"]:
                key = f"{action}-{d}{sfx}"
                clip = root / "clips" / f"{key}.mp4"
                borrowed = key in c["borrow"]
                startf = root / "staged" / f"dir-{d}{sfx}.png"
                stale = clip.exists() and not borrowed and paths.source_changed(root, key, startf)
                state = (
                    "borrowed"
                    if borrowed
                    else (
                        "made from an older start frame: make it again"
                        if stale
                        else "clip"
                        if clip.exists()
                        else "missing"
                    )
                )

                sank = (
                    camera_sank(root, key, clip, int(spec.get("skip_first", 0)))
                    if elev >= 15.0 and clip.exists() and not borrowed and not stale
                    else None
                )
                if sank and sank["retake"]:
                    state = (
                        f"the camera sank in it (her upper body is drawn {sank['growth'] * 100:+.1f}% longer than in her start "
                        f"picture): make it again (take {sank['takes'] + 1} of at most {MAX_TAKES})"
                    )
                elif sank and sank["sank"]:
                    state += f", the camera sank in all {sank['takes']} takes (this one {sank['growth'] * 100:+.1f}%): kept, say so"
                if (root / "frames" / f"{key}.json").exists():
                    state += ", extracted"
                pack = jload(root / "character" / R["base"] / d / "hero.json", {}) or {}
                if action in pack.get("animations", {}):
                    state += ", packed"
                rows.append({"ring": R["name"], "action": action, "direction": d, "state": state})
                if not borrowed and (stale or not clip.exists() or (sank and sank["retake"])):
                    if not startf.exists():
                        waits.append(f'ring "{R["name"]}": run the stage frames (no start frame for {d} yet)')
                        continue
                    jobs.append(
                        {
                            "name": key,
                            "file": str(startf),
                            "prompt": prompt(action, d, elev),
                            "seconds": int(spec.get("seconds", 5 if action != "idle" else 4)),
                            "res": "1080p",
                        }
                    )
    return {
        "project": root.name,
        "filmed": c["filmed"],
        "mirror": c["mirror"],
        "rings": [{"name": R["name"], "camera_elevation_deg": R["elevation"]} for R in rings_of(c)],
        "table": rows,
        "clips_to_make": jobs,
        "seconds_to_generate": sum(j["seconds"] for j in jobs),
        "before_more_can_be_planned": sorted(set(waits)),
    }


def _frames_of(path: Path) -> list:
    import cv2

    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    return out


def _no_sparkle(f):
    """The generator's sparkle (bottom right, every frame) painted out with the backdrop beside
    it, or the next clip would be given it as part of the picture."""
    import numpy as np

    f = f.copy()
    h, w = f.shape[:2]
    x0, y0, x1, y1 = int(w * 0.878), int(h * 0.783), int(w * 0.934), int(h * 0.883)
    f[y0:y1, x0:x1] = np.median(f[y0 - 6 : y1 + 6, x0 - 130 : x0 - 10].reshape(-1, 3), axis=0)
    return f


def _write_if_changed(path: Path, img) -> bool:
    """Write a picture only if it differs from the file there: the clips made from a start frame
    are judged stale by its content, so an unchanged frame keeps its file."""
    import cv2

    data = cv2.imencode(".png", img)[1].tobytes()
    if path.exists() and path.read_bytes() == data:
        return False
    path.write_bytes(data)
    return True


SIDE_OF = {"sw": ("s", "w"), "se": ("s", "e"), "nw": ("w", "n"), "ne": ("e", "n")}


def _widths(meta) -> dict:
    """Frame -> the width of the shoulders across the picture (the median of five frames)."""
    import numpy as np

    raw = {}
    for k, r in enumerate(meta["frames"]):
        if r:
            kp = np.asarray(r["kp"], np.float64)
            if min(kp[5, 2], kp[6, 2]) > 0.2:
                raw[k] = abs(kp[5, 0] - kp[6, 0])
    return {k: float(np.median([raw[q] for q in range(k - 2, k + 3) if q in raw])) for k in raw}


def measure_picks(root: Path, R: dict, c: dict) -> dict:
    """A ring's three-quarter frames against the eye ring's, which the designer judged. The width"""
    import numpy as np

    eye_meta = jload(root / "frames" / "turntable.json")
    eye_pick, pick = c.get("turntable_frames") or {}, R["pick"]
    if not eye_meta or "s" not in eye_pick or "s" not in pick:
        return {}
    name = f"turntable{R['suffix']}"
    _extract(root, name, root / "clips" / f"{name}.mp4", [None], False, float(c.get("extract_scale", 0.5)))
    we, wr = _widths(eye_meta), _widths(jload(root / "frames" / f"{name}.json"))

    def share(w, picks, k):
        f = int(picks["s"])
        front = [w[q] for q in range(f - 4, f + 5) if q in w]
        return w[int(k)] / float(np.median(front)) if front and int(k) in w else None

    out = {}
    for d, (a, b) in SIDE_OF.items():
        if not all(x in pick for x in (d, a, b)) or d not in eye_pick:
            continue
        want, got = share(we, eye_pick, eye_pick[d]), share(wr, pick, pick[d])
        if want is None or got is None:
            continue
        lo, hi = sorted((int(pick[a]), int(pick[b])))
        cands = [(abs(v - want), k) for k in range(lo + 1, hi) for v in [share(wr, pick, k)] if v is not None]
        out[d] = {
            "picked": int(pick[d]),
            "share": round(got, 3),
            "eye_share": round(want, 3),
            "matches": min(cands)[1] if cands else None,
            "ok": abs(got - want) <= 0.08,
        }

    for d in ("w", "e"):
        if not all(x in pick for x in (d, "s", "n")) or not all(x in eye_pick for x in (d, "s", "n")):
            continue

        def profile(w, picks):
            lo, hi = sorted((int(picks["s"]), int(picks["n"])))
            ks = [k for k in range(lo + 1, hi) if k in w]
            return min(ks, key=lambda k: w[k]) if ks else None

        pe, pr = profile(we, eye_pick), profile(wr, pick)
        want, got = share(we, eye_pick, eye_pick[d]), share(wr, pick, pick[d])
        if pe is None or pr is None or want is None or got is None:
            continue
        if abs(int(eye_pick[d]) - pe) <= 1:
            best, side, ok = pr, "profile", abs(int(pick[d]) - pr) <= 2
        else:
            front_side = (int(eye_pick[d]) - pe) * (int(eye_pick["s"]) - pe) > 0
            end = int(pick["s"]) if front_side else int(pick["n"])
            lo, hi = sorted((pr, end))
            cands = [
                (abs(v - want), k) for k in range(lo, hi + 1) for v in [share(wr, pick, k)] if v is not None
            ]
            best = min(cands)[1] if cands else None
            same_side = (int(pick[d]) - pr) * (end - pr) >= 0
            side, ok = ("front" if front_side else "back"), abs(got - want) <= 0.08 and same_side
        out[d] = {
            "picked": int(pick[d]),
            "share": round(got, 3),
            "eye_share": round(want, 3),
            "matches": best,
            "ok": ok,
            "side_of_profile": side,
            "profile_frames": {"eye": pe, "ring": pr},
        }
    return out


def picks_problem(root: Path, R: dict) -> str:
    """'' when a ring's frames were measured and match the eye ring's (or were never measured);
    otherwise what to do."""
    if not R["suffix"]:
        return ""
    pk = jload(root / ".stve" / f"picks{R['suffix']}.json")
    if not pk:
        return ""
    if {k: int(v) for k, v in (pk.get("picks") or {}).items()} != {k: int(v) for k, v in R["pick"].items()}:
        return f'ring "{R["name"]}": its frames changed since they were measured: run the stage frames again'
    bad = {d: v for d, v in (pk.get("measured") or {}).items() if not v.get("ok")}
    if not bad:
        return ""
    return (
        f'ring "{R["name"]}": '
        + "; ".join(
            f"{d} frame {v['picked']} is turned differently from the eye ring's {d} (shoulders "
            f"{v['share']} of the front against {v['eye_share']}): frame {v['matches']} matches"
            for d, v in bad.items()
        )
        + ". Write the matching frames into the project file and run the stage frames again"
    )


def frames_from_turntable(root: Path, ring: str | None = None) -> None:
    """Per ring: one start frame per filmed direction, cut from the ring's turntable at the
    frames named in the project file; and, for a ring above eye level that has a rise clip but
    no start image yet, the start image (the rise clip's last frame)."""
    c = conf_of(root)
    (root / "staged").mkdir(exist_ok=True)
    did = False
    cl = climb_conf(c)
    if cl and (not ring or ring == "climb"):
        ranges = jload(root / ".stve" / "ranges.json", {}) or {}
        for d in c["filmed"]:
            idle = root / "clips" / f"idle-{d}.mp4"
            if not idle.exists():
                continue
            k = int((ranges.get(f"idle-{d}") or {}).get("range", [0])[0])
            changed = _write_if_changed(
                root / "staged" / f"climb-start-{d}.png", _no_sparkle(_frames_of(idle)[k])
            )
            print(
                f"climb: {d} starts from eye-level idle frame {k}" + ("" if changed else " (unchanged)"),
                flush=True,
            )
            did = True
    for R in rings_of(c):
        if ring and R["name"] != ring:
            continue
        sfx = R["suffix"]
        if R.get("from_climb"):
            for d in c["filmed"]:
                clip = root / "clips" / f"climb-{d}.mp4"
                if not clip.exists():
                    continue
                path = climb_path(root, d, c)
                k = climb_frame_at(path, R["elevation"])
                changed = _write_if_changed(
                    root / "staged" / f"dir-{d}{sfx}.png", _no_sparkle(_frames_of(clip)[k])
                )
                print(
                    f"{R['name']}: {d} start frame from climb frame {k} ({path['elev'][min(k, len(path['elev']) - 1)]:.0f} degrees; "
                    f"the climb tops out at {path['top_deg']:.0f})" + ("" if changed else " (unchanged)"),
                    flush=True,
                )
                did = True
            continue
        rise = root / "clips" / f"rise{sfx}.mp4"
        start = root / "staged" / f"turntable-start{sfx}.png"
        if sfx and rise.exists() and not start.exists():
            frames = _frames_of(rise)
            k = int(R.get("rise_frame") if R.get("rise_frame") is not None else len(frames) - 1)
            _write_if_changed(start, _no_sparkle(frames[k]))
            print(f"{R['name']}: start image from frame {k} of {rise.name}", flush=True)
            did = True
        tt = root / "clips" / f"turntable{sfx}.mp4"
        if not tt.exists() or not R["pick"]:
            continue
        frames = _frames_of(tt)
        for d, k in R["pick"].items():
            changed = _write_if_changed(root / "staged" / f"dir-{d}{sfx}.png", _no_sparkle(frames[int(k)]))
            print(
                f"{R['name']}: {d} start frame from turntable frame {k}"
                + ("" if changed else " (unchanged)"),
                flush=True,
            )
            did = True
        if sfx:
            m = measure_picks(root, R, c)
            (root / ".stve" / f"picks{sfx}.json").write_text(
                json.dumps({"picks": R["pick"], "measured": m}, indent=1), encoding="utf-8"
            )
            for d, v in m.items():
                print(
                    f"{R['name']}: {d} frame {v['picked']}: shoulders {v['share']} of the front, the eye ring's {d} {v['eye_share']}"
                    + (
                        ""
                        if v["ok"]
                        else f": NOT the same turn. Frame {v['matches']} matches; write it into the project file and run "
                        "this stage again"
                    ),
                    flush=True,
                )
    if not did:
        raise SystemExit(
            'nothing to cut: name the frames first (.stve/project.json "turntable_frames": {"s": 24, "sw": 40, ...}, or '
            '"rings": {"<ring>": {"turntable_frames": ...}}); look at the turntable sheet to choose them'
        )


def _extract(root, name, clip, pose_box, force, scale):
    """Clip -> frames (flat matte + pose). Done again when the processing scale changed, and when
    the clip is newer than its frames: a retake under the same name, whose old frames, frozen
    ranges and re-matte record all belong to the clip it replaced."""
    from forge.flatclip import extract_clip

    meta_path = root / "frames" / f"{name}.json"
    meta = jload(meta_path)
    retake = bool(meta) and Path(clip).stat().st_mtime > meta_path.stat().st_mtime + 1
    if meta and not force and not retake and abs(float(meta.get("scale", 0.5)) - scale) < 1e-6:
        return False
    if retake:
        print(name, ": the clip is newer than its frames (a retake): extracting it again", flush=True)
    if pose_box[0] is None:
        from forge.pose2d import PoseModel

        pose_box[0] = PoseModel()
    t = time.time()
    extract_clip(clip, name, root / "frames", pose_box[0], scale=scale)
    print(name, "extracted in", round(time.time() - t, 1), "s at scale", scale, flush=True)
    return True


def turn_angles(frames_root, name: str, recs, anchors: dict) -> dict:
    """How far she has turned in each turntable frame between the front and the back anchor
    (degrees: 0 = facing the camera, 90 = strict profile, 180 = from behind).

    Between two frames a person picked (`anchors`: frame -> degrees) the angle is shared out
    by how much the PICTURE changes from one frame to the next: while she holds still it does
    not advance, while she turns it advances with the turn. (Measuring the angle off the
    shoulders' width was tried first: it leaps by 20 degrees past the profile, where the far
    shoulder is hidden.)"""
    import numpy as np
    from forge.sidesheets import _descriptor

    ks = sorted(anchors)
    desc = {k: _descriptor(frames_root, name, recs[k]) for k in range(ks[0], ks[-1] + 1) if recs[k]}
    out = {}
    for a, b in zip(ks[:-1], ks[1:]):
        idx = [k for k in range(a, b + 1) if k in desc]
        d = np.array([float(np.abs(desc[q] - desc[p]).mean()) for p, q in zip(idx[:-1], idx[1:])])
        if len(d) == 0:
            continue

        lo, hi = np.percentile(d, 25), np.percentile(d, 70)
        d = np.clip((d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        total = float(d.sum())
        cum = np.concatenate([[0.0], np.cumsum(d)]) / total if total > 0 else np.linspace(0.0, 1.0, len(idx))
        near, far = min(anchors[a], anchors[b]), max(anchors[a], anchors[b])
        if near == 0.0 and far <= 60.0:

            def nose_off(k):
                kp = np.asarray(recs[k]["kp"], np.float64)
                return float(kp[0, 0] - 0.5 * (kp[5, 0] + kp[6, 0]))

            front_first = anchors[a] == 0.0
            f = np.array([nose_off(k) for k in (idx if front_first else idx[::-1])])
            f = np.convolve(np.pad(f, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
            span = f[-1] - f[0]
            if abs(span) > 4.0:
                u2 = np.clip((f - f[0]) / span, 0.0, 1.0)
                u2 = np.maximum.accumulate(u2)
                frac = np.degrees(np.arcsin(np.clip(u2 * np.sin(np.radians(far)), 0.0, 1.0))) / far
                frac = _shoulder_plateau(recs, idx if front_first else idx[::-1], frac, far)
                cum = frac if front_first else (1.0 - frac[::-1])
        for k, u in zip(idx, cum):
            out[k] = float(anchors[a] + (anchors[b] - anchors[a]) * u)
    return out


def _shoulder_plateau(recs, seq, frac, far: float):
    """From the front towards the three-quarter view the nose stops telling the turn past about"""
    import numpy as np

    th = np.asarray(frac, np.float64) * far
    j = len(th) - 2
    while j > 0 and th[j] >= far - 1.0:
        j -= 1
    if j >= len(th) - 3:
        return frac
    raw = []
    for k in seq:
        kp = np.asarray(recs[k]["kp"], np.float64)
        raw.append(abs(kp[5, 0] - kp[6, 0]) if min(kp[5, 2], kp[6, 2]) > 0.2 else np.nan)
    raw = np.array(raw)
    wid = np.array(
        [
            np.nanmedian(raw[max(0, q - 1) : q + 2])
            if not np.all(np.isnan(raw[max(0, q - 1) : q + 2]))
            else np.nan
            for q in range(len(raw))
        ]
    )
    w0, wq = np.nanmedian(wid[:3]), np.nanmedian(wid[-2:])
    if not (w0 > 0 and 0 < wq < w0):
        return frac
    span_q = np.degrees(np.arccos(np.clip(wq / w0, 0.0, 1.0)))
    share = far * np.degrees(np.arccos(np.clip(wid / w0, 0.0, 1.0))) / max(span_q, 1e-6)
    for q in range(j + 1, len(th) - 1):
        if not np.isnan(share[q]):
            th[q] = min(far, max(th[q - 1], share[q]))
    th[-1] = far
    return np.maximum.accumulate(th) / far


def _shoulders(meta) -> float | None:
    """How wide the shoulders are in a clip's first frames (clip px): the same from any camera
    height when she faces the camera, so it compares the size of two rings."""
    import numpy as np

    vals = []
    for r in (meta or {}).get("frames", [])[:8]:
        if r:
            kp = np.asarray(r["kp"], np.float64)
            if min(kp[5, 2], kp[6, 2]) > 0.3:
                vals.append(abs(kp[5, 0] - kp[6, 0]))
    return float(np.median(vals)) if vals else None


def _gpu_warning() -> None:
    """The neural re-matte needs a few GB of the GPU to itself. When other programs hold most of
    it, the model pages to system memory and crawls (Dec 1: one frame a second became none in
    fourteen minutes beside a training run): say so, and how to go on."""
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        if free < 3.0 * 2**30:
            print(
                f"WARNING: only {free / 2**30:.1f} GB of the GPU's {total / 2**30:.0f} GB are free (other programs hold the rest): "
                "the neural re-matte may page to system memory and crawl. If no frame is re-matted for minutes, stop the build, "
                "build with --no-rematte to go on with a draft, and build again when the GPU "
                "is free.",
                flush=True,
            )
    except Exception:
        pass


def build(root: Path, only=None, force=False, no_rematte=False, ring: str | None = None) -> None:
    import numpy as np
    from forge.idleloop import make_idle_loop
    from forge.sidesheets import Anim
    from forge.sidesheets import build as build_pack

    from stve import gait

    c = conf_of(root)
    fr = root / "frames"
    scale = float(c.get("extract_scale", 0.5))
    target = int(c["target_height"])
    pose = [None]
    seg = [None]
    drafts = {}
    seen = {}

    def rematte(name, idx, ring_name="eye") -> bool:
        """Neural re-matte of the frames in use. Which frames were done is kept per clip"""
        seen.setdefault(ring_name, set()).add(name)
        meta = jload(fr / f"{name}.json")
        done = set(meta.get("neural_frames") or [])
        want = sorted(i for i in set(idx) if 0 <= i < len(meta["frames"]) and i not in done)
        if not want:
            return False
        if no_rematte:
            drafts.setdefault(ring_name, set()).add(name)
            return False
        from forge.neuralmatte import Segmenter, rematte_clip

        if seg[0] is None:
            _gpu_warning()
        seg[0] = seg[0] or Segmenter()
        rematte_clip(fr, name, seg[0], want)
        meta = jload(fr / f"{name}.json")
        meta["neural_frames"] = sorted(done | set(want))
        (fr / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
        print(name, "re-matted", len(want), "frames", flush=True)
        return True

    ref_d = c.get("reference") or c["filmed"][0]
    common_ref = None

    def reference():
        nonlocal common_ref
        if common_ref is None:
            m = jload(fr / f"idle-{ref_d}.json") or jload(fr / f"run-{ref_d}.json")
            if not m:
                raise SystemExit(
                    f'the reference direction "{ref_d}" of the eye ring has no extracted clip yet: build the eye ring first'
                )
            common_ref = {"frames": [r for r in m["frames"][:8] if r]}
        return common_ref

    built = jload(root / "character" / "build.json", {}) or {}

    ranges_path = root / ".stve" / "ranges.json"
    ranges = jload(ranges_path, {}) or {}
    old_manifest = jload(root / "character" / "character.json", {}) or {}
    old_rings = {r["name"]: r for r in old_manifest.get("rings", [])}
    if not old_rings and old_manifest.get("directions"):
        old_rings["eye"] = {
            "name": "eye",
            "elevation": 0.0,
            "scale_to_eye": 1.0,
            "directions": old_manifest["directions"],
            "sync": old_manifest.get("sync", {}),
            "cycle_seconds": old_manifest.get("cycle_seconds", {}),
            "turn": old_manifest.get("turn"),
            "missing_directions": old_manifest.get("missing_directions", []),
            "draft_clips": [],
        }
    ring_out = []

    for R in rings_of(c):
        sfx, base = R["suffix"], R["base"]
        if ring and R["name"] != ring:
            if R["name"] in old_rings:
                ring_out.append(old_rings[R["name"]])
            continue
        dirs = [d for d in c["filmed"] if not only or d in only]

        ring_scale = 1.0
        if sfx and not R.get("from_climb"):
            we = _shoulders(jload(fr / f"idle-{ref_d}.json"))
            wr = (
                _shoulders(jload(fr / f"idle-{ref_d}{sfx}.json"))
                if (fr / f"idle-{ref_d}{sfx}.json").exists()
                else None
            )
            if wr is None and (root / "clips" / f"idle-{ref_d}{sfx}.mp4").exists():
                _extract(
                    root, f"idle-{ref_d}{sfx}", root / "clips" / f"idle-{ref_d}{sfx}.mp4", pose, force, scale
                )
                wr = _shoulders(jload(fr / f"idle-{ref_d}{sfx}.json"))
            if we and wr:
                ring_scale = round(we / wr, 4)
            print(
                f"ring {R['name']}: shoulders {wr} px against {we} px at eye level: scale {ring_scale}",
                flush=True,
            )

        for d in dirs:
            specs, notes, info = [], {}, {}
            for action, spec in c["actions"].items():
                if R.get("actions") and action not in R["actions"]:
                    continue
                key = f"{action}-{d}{sfx}"
                b = c["borrow"].get(key)
                if b:
                    clip_name = b["clip"]
                    meta = jload(fr / f"{clip_name}.json")
                    if not meta:
                        raise SystemExit(f"{key} borrows frames/{clip_name}, which is not there")
                    a0, a1 = b["range"]
                    rematte(clip_name, set(range(8)) | set(range(a0, a1 + 1)), R["name"])
                    if action == "idle":
                        specs.append(
                            Anim(
                                name=action,
                                clip=clip_name,
                                start=a0,
                                end=a1,
                                loop=True,
                                pingpong=bool(b.get("pingpong", True)),
                            )
                        )
                    else:
                        specs.append(
                            Anim(
                                name=action,
                                clip=clip_name,
                                start=a0,
                                end=a1,
                                loop=True,
                                find_loop=tuple(spec.get("cycle", (14, 30))),
                                speed_from_feet=True,
                                scale=float(b.get("scale", 1.0)),
                            )
                        )
                    notes[action] = f"borrowed from {clip_name} {a0}-{a1}"
                    continue
                clip = root / "clips" / f"{key}.mp4"
                if not clip.exists():
                    print(key, ": no clip yet; this direction is built without it", flush=True)
                    continue
                fresh = _extract(root, key, clip, pose, force, scale)
                meta = jload(fr / f"{key}.json")
                recs = meta["frames"]
                n = len(recs)
                if action == "idle":
                    if spec.get("method", "pingpong") == "crossfade":
                        lo, hi = spec.get("loop", (36, 84))
                        loop_name = f"loop-{d}{sfx}"
                        if fresh or not (fr / f"{loop_name}.json").exists():
                            make_idle_loop(
                                fr,
                                key,
                                loop_name,
                                main=None,
                                min_len=min(lo, n - 20),
                                max_len=min(hi, n - 8),
                                step=2,
                                blend=6,
                            )
                        lm = jload(fr / f"{loop_name}.json")
                        i, j = lm["loop"]
                        step, blend = lm["step"], lm["blend"]
                        length = j - i
                        n_out = length // step
                        used = (
                            set(range(8))
                            | {i + q * step for q in range(n_out)}
                            | {i + q * step - length for q in range(n_out - blend, n_out)}
                        )
                        if rematte(key, used, R["name"]):
                            make_idle_loop(fr, key, loop_name, main=None, step=step, blend=blend, loop=(i, j))
                            lm = jload(fr / f"{loop_name}.json")
                        specs.append(
                            Anim(
                                name="idle",
                                clip=loop_name,
                                start=0,
                                end=len(lm["frames"]) - 1,
                                loop=True,
                                fps=lm["fps"],
                                scale=ring_scale,
                            )
                        )
                        notes[action] = f"cross-faded loop {i}-{j} of {n} frames, cost {lm.get('cost')}"
                        info[action] = {"seconds": round(len(lm["frames"]) / float(lm["fps"]), 3)}
                    else:
                        frozen = ranges.get(key)
                        if fresh and frozen and frozen.get("by") != "hand":
                            frozen = None
                        if frozen and not force:
                            win = {
                                "start": int(frozen["range"][0]),
                                "end": int(frozen["range"][1]),
                                "stillness": frozen.get("stillness"),
                                "travel": frozen.get("travel"),
                            }
                        else:
                            win = gait.calm_window(
                                fr,
                                key,
                                meta,
                                int(spec.get("skip_first", 30)),
                                int(spec.get("min_frames", 36)),
                                int(spec.get("max_frames", 72)),
                            )
                        i, j = win["start"], win["end"]
                        j -= (j - i) % 2
                        if not (frozen and frozen.get("by") == "hand"):
                            ranges[key] = {
                                "range": [i, j],
                                "stillness": win.get("stillness"),
                                "travel": win.get("travel"),
                                "by": "found",
                            }
                        rematte(key, set(range(8)) | set(range(i, j + 1, 2)), R["name"])
                        meta = jload(fr / f"{key}.json")
                        recs = meta["frames"]
                        pelvis = float(np.median([recs[k]["pelvis_x"] for k in range(i, j + 1) if recs[k]]))
                        specs.append(
                            Anim(
                                name="idle",
                                clip=key,
                                start=i,
                                end=j,
                                step=2,
                                fps=12.0,
                                loop=True,
                                pingpong=True,
                                fixed_ground=True,
                                fixed_x=pelvis,
                                scale=ring_scale,
                            )
                        )
                        count = (j - i) // 2 + 1
                        notes[action] = (
                            f"frames {i}-{j} of {n}, every second one, forward and back "
                            f"(stillness at the turns {win.get('stillness')}, travel {win.get('travel')})"
                        )
                        info[action] = {"seconds": round((2 * count - 2) / 12.0, 3), "pingpong": True}
                else:
                    first = int(spec.get("skip_first", 12))
                    within = (c.get("within") or {}).get(key) or [first, n - 2]
                    held = None
                    if R["elevation"] >= 15.0 and not (c.get("within") or {}).get(key):
                        hs = held_stretch(recs, first)
                        if hs and hs["growth"] > MAX_GROWTH and hs["held"] >= HELD_FRAMES:
                            within, held = [hs["start"], min(hs["end"], n - 2)], hs
                    frozen = ranges.get(key)
                    if fresh and frozen and frozen.get("by") != "hand":
                        frozen = None
                    if (
                        held
                        and frozen
                        and frozen.get("by") != "hand"
                        and not (
                            within[0] <= int(frozen["range"][0]) and int(frozen["range"][1]) <= within[1] + 1
                        )
                    ):
                        frozen = None
                    if frozen and not force:
                        cyc = {
                            "start": int(frozen["range"][0]),
                            "end": int(frozen["range"][1]),
                            "error": float(frozen.get("error", 0.0)),
                            "frames_per_step": frozen.get(
                                "frames_per_step", (frozen["range"][1] - frozen["range"][0]) / 2.0
                            ),
                            "clarity": frozen.get("clarity", 0.0),
                        }
                    else:
                        cyc = gait.two_step_cycle(fr, key, meta, int(within[0]), int(within[1]))
                    i, j, err = cyc["start"], cyc["end"], cyc["error"]
                    if not (frozen and frozen.get("by") == "hand"):
                        ranges[key] = {
                            "range": [i, j],
                            "error": err,
                            "frames_per_step": cyc["frames_per_step"],
                            "clarity": cyc["clarity"],
                            "by": "found",
                        }
                    st = gait.left_stance(recs, i, j, d)
                    if f"{d}{sfx}" in (c.get("sync_flip") or []):
                        st["left_stance"] = round((st["left_stance"] + 0.5) % 1.0, 3)
                        st["from"] += "; flipped by hand (sync_flip)"
                    rematte(key, set(range(8)) | set(range(i, j)), R["name"])

                    specs.append(
                        Anim(
                            name=action,
                            clip=key,
                            start=i,
                            end=j - 1,
                            loop=True,
                            fixed_ground=True,
                            speed_from_feet=(d in ("w", "e") and not sfx),
                            scale=ring_scale,
                        )
                    )
                    notes[action] = (
                        f"cycle {i}-{j} ({j - i} frames = 2 steps of {cyc['frames_per_step']}, closing error {err:.4f}); "
                        f"left foot down at {st['left_stance']} ({st['from']}, agreement {st['foot_agrees']})"
                    )
                    if held:
                        notes[action] += (
                            f"; the camera sank later in the clip (upper body {held['growth'] * 100:+.1f}%): the loop "
                            f"comes from frames {held['start']}-{held['end']}, where it held"
                        )
                    info[action] = {
                        "seconds": round((j - i) / 24.0, 3),
                        "frames_per_step": cyc["frames_per_step"],
                        "clarity": cyc["clarity"],
                        "left_stance": st["left_stance"],
                        "foot_agrees": st["foot_agrees"],
                        "closing_error": round(err, 4),
                    }
            if not specs:
                continue
            out = root / "character" / base / d
            out.mkdir(parents=True, exist_ok=True)
            for old in out.glob("*.png"):
                old.unlink()

            pack = build_pack(
                fr,
                specs,
                out,
                target_height=target,
                log=lambda *a: None,
                ref_meta=reference(),
                prefix="hero",
                sheet_width=4096 if target > 400 else 2048,
                sheet_height=4096,
                defringe_edges=True,
                sound={"turns": False},
            )
            for action in info:
                gs = pack["animations"].get(action, {}).get("ground_speed")
                if gs:
                    info[action]["ground_speed_px"] = gs
            built[f"{d}{sfx}"] = {
                "animations": {k: len(v["frames"]) for k, v in pack["animations"].items()},
                "notes": notes,
                "measured": info,
                "sheets": [s["size"] for s in pack["sheets"]],
            }
            print(f"{d}{sfx}", json.dumps(built[f"{d}{sfx}"]), flush=True)

        turn = (
            (old_rings.get(R["name"]) or {}).get("turn")
            if R["name"] in old_rings
            else (old_manifest.get("turn") if not sfx else None)
        )
        tt = root / "clips" / f"turntable{sfx}.mp4"
        if (
            (not only or "turn" in only)
            and tt.exists()
            and "s" in R["pick"]
            and "n" in R["pick"]
            and c.get("turn") is not False
            and not R.get("from_climb")
        ):
            name = f"turntable{sfx}"
            fresh_tt = _extract(root, name, tt, pose, force, scale)
            recs = jload(fr / f"{name}.json")["frames"]
            anchors = {
                int(k): ANCHOR_DEG[d] for d, k in R["pick"].items() if d in ANCHOR_DEG and d in c["filmed"]
            }
            frozen = ranges.get(name)
            if (
                frozen
                and not force
                and not fresh_tt
                and frozen.get("anchors") == {str(k): v for k, v in anchors.items()}
            ):
                deg = {int(k): float(v) for k, v in frozen["angles"].items()}
            else:
                deg = turn_angles(fr, name, recs, anchors)
                ranges[name] = {
                    "anchors": {str(k): v for k, v in anchors.items()},
                    "angles": {str(k): round(v, 3) for k, v in deg.items()},
                    "by": "found",
                }
            step_deg = float(c.get("turn_step_deg", 2.0))

            by_angle = sorted((k for k in deg if recs[k]), key=lambda k: deg[k])
            keep, last = [], None
            for k in by_angle:
                if last is None or deg[k] - last >= step_deg or k == by_angle[-1]:
                    keep.append(k)
                    last = deg[k]
            keep.sort()
            rematte(name, set(range(8)) | set(keep), R["name"])
            gaps, prev = [], keep[0]
            for k in keep[1:]:
                if k - prev > 1:
                    gaps.append((prev + 1, k - 1))
                prev = k
            out = root / "character" / base / "turn"
            out.mkdir(parents=True, exist_ok=True)
            for old in out.glob("*.png"):
                old.unlink()
            pack = build_pack(
                fr,
                [
                    Anim(
                        name="turn",
                        clip=name,
                        start=keep[0],
                        end=keep[-1],
                        loop=False,
                        skip=gaps,
                        fixed_ground=True,
                        scale=ring_scale,
                    )
                ],
                out,
                target_height=target,
                log=lambda *x: None,
                ref_meta=reference(),
                prefix="hero",
                sheet_width=4096 if target > 400 else 2048,
                sheet_height=4096,
                defringe_edges=True,
                sound={"turns": False},
            )
            srcs = [f["src"] for f in pack["animations"]["turn"]["frames"]]
            angles = [round(deg[k], 2) for k in srcs]
            turn = {
                "pack": (base + "/turn") if base else "turn",
                "action": "turn",
                "angles": angles,
                "mirror": bool(c.get("mirror")),
                "frames": srcs,
            }
            ordered = sorted(angles)
            steps = [q - p for p, q in zip(ordered[:-1], ordered[1:])] or [0.0]
            print(
                f"turn{sfx}",
                json.dumps(
                    {
                        "views": len(angles),
                        "from": srcs[0],
                        "to": srcs[-1],
                        "largest_step_deg": round(max(steps), 1),
                        "sheets": [q["size"] for q in pack["sheets"]],
                    }
                ),
                flush=True,
            )

        have = [d for d in c["filmed"] if (root / "character" / base / d / "hero.json").exists()]
        directions = {d: {"pack": (base + "/" + d) if base else d} for d in have}
        for d, src in c["mirror"].items():
            if src in have:
                directions[d] = {"pack": (base + "/" + src) if base else src, "mirror": True}
        sync, cycle = {}, {}
        for action in c["actions"]:
            m = {d: built.get(f"{d}{sfx}", {}).get("measured", {}).get(action, {}) for d in have}
            if not any("left_stance" in v for v in m.values()):
                continue

            sync[action] = {d: float(m[d].get("left_stance", 0.0)) for d in have}
            for d, src in c["mirror"].items():
                if src in have:
                    sync[action][d] = round((sync[action][src] + 0.5) % 1.0, 3)
            cycle[action] = round(float(np.median([v["seconds"] for v in m.values() if "seconds" in v])), 3)
        if have:
            ring_out.append(
                {
                    "name": R["name"],
                    "elevation": R["elevation"],
                    "scale_to_eye": ring_scale,
                    "directions": directions,
                    "sync": sync,
                    "cycle_seconds": cycle,
                    "turn": turn,
                    "missing_directions": [d for d in ALL if d not in directions],
                    "draft_clips": sorted(
                        drafts.get(R["name"], set())
                        | (
                            set((old_rings.get(R["name"]) or {}).get("draft_clips") or [])
                            - seen.get(R["name"], set())
                        )
                    ),
                    "takes_over_deg": R.get("takes_over"),
                }
            )
            if ring_out[-1]["draft_clips"]:
                print(
                    f"DRAFT ring {R['name']}: packed without the neural re-matte: {', '.join(ring_out[-1]['draft_clips'])}. "
                    "Build again without --no-rematte when the GPU is free (only the frames still to do are re-matted).",
                    flush=True,
                )

    climbs = old_manifest.get("climbs") if ring and ring != "climb" else None
    cl = climb_conf(c)
    if cl and (not ring or ring == "climb") and (not only or "climb" in only):
        cdirs = {}
        for d in c["filmed"]:
            clip = root / "clips" / f"climb-{d}.mp4"
            if not clip.exists():
                continue
            name = f"climb-{d}"
            _extract(root, name, clip, pose, force, scale)
            recs = jload(fr / f"{name}.json")["frames"]
            path = climb_path(root, d, c)
            whole = [bool(rec) and rec.get("bottom", 0) < 1074 and rec.get("top", 99) > 3 for rec in recs]
            top_deg = min(path["top_deg"], cl["max_deg"])
            catch = cl["from_deg"] + cl["catch_up_deg"]

            targets = [catch * q / 5.0 for q in range(5)]
            e = catch
            while e <= top_deg + 1e-6:
                targets.append(e)
                e += cl["every_deg"]
            keep, shown = [], {}
            for e in targets:
                k = climb_frame_at(path, max(e, 0.0)) if e > 0 else 0
                while k < len(whole) - 1 and not whole[k]:
                    k += 1
                if whole[k] and (not keep or k > keep[-1]):
                    keep.append(k)
                    real = path["elev"][min(k, len(path["elev"]) - 1)]
                    shown[k] = real if real >= catch else cl["from_deg"] + (real / catch) * cl["catch_up_deg"]
            if len(keep) < 2:
                print(
                    f"climb {d}: the shot does not climb past {cl['from_deg']:.0f} degrees: not used",
                    flush=True,
                )
                continue
            rematte(name, set(range(8)) | set(keep), "climb")
            gaps = [(a + 1, b - 1) for a, b in zip(keep[:-1], keep[1:]) if b - a > 1]
            out = root / "character" / "climb" / d
            out.mkdir(parents=True, exist_ok=True)
            for old in out.glob("*.png"):
                old.unlink()
            zoom = path["zoom"] + [path["zoom"][-1]] * max(0, len(recs) - len(path["zoom"]))
            pack = build_pack(
                fr,
                [
                    Anim(
                        name="climb",
                        clip=name,
                        start=keep[0],
                        end=keep[-1],
                        loop=False,
                        skip=gaps,
                        fixed_ground=False,
                        scale=1.0,
                        zoom=zoom[: len(recs)],
                    )
                ],
                out,
                target_height=target,
                log=lambda *x: None,
                ref_meta=reference(),
                prefix="hero",
                sheet_width=4096 if target > 400 else 2048,
                sheet_height=4096,
                defringe_edges=True,
                sound=False,
            )
            srcs = [f["src"] for f in pack["animations"]["climb"]["frames"]]
            cdirs[d] = {
                "pack": f"climb/{d}",
                "elevations": [round(shown[k], 2) for k in srcs],
                "frames": srcs,
                "filmed_deg": [round(path["elev"][min(k, len(path["elev"]) - 1)], 2) for k in srcs],
                "top_deg": top_deg,
            }
            print(
                f"climb {d}",
                json.dumps(
                    {
                        "pictures": len(srcs),
                        "from_deg": cdirs[d]["elevations"][0],
                        "to_deg": cdirs[d]["elevations"][-1],
                        "frames": [srcs[0], srcs[-1]],
                        "top_frame": path["top_frame"],
                    }
                ),
                flush=True,
            )
        for d, src in c["mirror"].items():
            if src in cdirs:
                cdirs[d] = {**cdirs[src], "mirror": True}
        if cdirs:
            climbs = {
                "from_deg": cl["from_deg"],
                "top_deg": min(v["top_deg"] for v in cdirs.values()),
                "directions": cdirs,
                "draft_clips": sorted(drafts.get("climb", set())),
            }
            if climbs["draft_clips"]:
                print(
                    "DRAFT climbs: packed without the neural re-matte: " + ", ".join(climbs["draft_clips"]),
                    flush=True,
                )

    (root / "character").mkdir(exist_ok=True)
    (root / "character" / "build.json").write_text(json.dumps(built, indent=1), encoding="utf-8")
    ranges_path.parent.mkdir(parents=True, exist_ok=True)
    ranges_path.write_text(json.dumps(ranges, indent=1), encoding="utf-8")
    if not ring_out:
        print("nothing is built yet: no direction of any ring has a pack")
        return
    ring_out.sort(key=lambda r: r["elevation"])
    eye = next((r for r in ring_out if r["name"] == "eye"), ring_out[0])
    for r in ring_out:
        for action, secs in eye["cycle_seconds"].items():
            if action in r["cycle_seconds"]:
                r["cycle_seconds"][action] = secs
    px = float(c["height_m"]) / float(target)
    speeds = [v.get("measured", {}).get("run", {}).get("ground_speed_px") for v in built.values()]
    speeds = [s for s in speeds if s]
    manifest = {
        "schema": "stve-video3d/v2",
        "name": c.get("name", root.name),
        "height_m": c["height_m"],
        "target_height": target,
        "run_speed_mps": round(float(np.median(speeds)) * px, 3)
        if speeds
        else float(c.get("run_speed_mps", 2.2)),
        "actions": list(c["actions"]),
        "directions": eye["directions"],
        "sync": eye["sync"],
        "cycle_seconds": eye["cycle_seconds"],
        "turn": eye["turn"],
        "missing_directions": eye["missing_directions"],
        "rings": ring_out,
        "climbs": climbs,
        "camera": {
            "filmed_elevations_deg": [r["elevation"] for r in ring_out],
            "covers_up_to_deg": round(climbs["top_deg"] + 2.0, 1)
            if climbs
            else round(max(r["elevation"] + 18.0 for r in ring_out), 1),
        },
        "note": "no mesh: a camera-facing cut-out; the picture is chosen by where the camera is. rings: the character as cameras at "
        "different heights see her (elevation in degrees above eye level); the camera's height picks the ring, its side "
        "the direction. A mirrored direction is the flipped picture of the one named. sync: where in each direction's "
        "cycle the left foot is down, so all run in step; cycle_seconds: the one tempo everything is played at. turn: "
        "standing views every few degrees (angles from the front round her left to the back; the other half mirrored).",
    }
    _run_feel(manifest, c)
    (root / "character" / "character.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(
        "MANIFEST",
        json.dumps(
            {
                "rings": [
                    {
                        "name": r["name"],
                        "elevation": r["elevation"],
                        "directions": list(r["directions"]),
                        "standing_views": len((r.get("turn") or {}).get("angles", [])),
                        "scale_to_eye": r["scale_to_eye"],
                    }
                    for r in ring_out
                ],
                "run_speed_mps": manifest["run_speed_mps"],
                "camera": manifest["camera"],
            }
        ),
    )


def _run_feel(man: dict, c: dict) -> dict:
    """How fast she travels while running, and how fast her stride plays: the project's choice"""
    spec = (c.get("actions") or {}).get("run") or {}
    if "run_speed_measured_mps" not in man:
        man["run_speed_measured_mps"] = man.get("run_speed_mps")
    if "cycle_seconds_measured" not in man:
        man["cycle_seconds_measured"] = dict(man.get("cycle_seconds") or {})
    speed = spec.get("speed_mps")
    tempo = float(spec.get("tempo", 1.0) or 1.0)
    man["run_speed_mps"] = round(float(speed), 3) if speed else man["run_speed_measured_mps"]
    man["run_tempo"] = tempo
    measured = man["cycle_seconds_measured"]
    for holder in [man] + list(man.get("rings") or []):
        cs = holder.get("cycle_seconds")
        if cs is not None and "run" in measured:
            cs["run"] = round(float(measured["run"]) / tempo, 4)
    return man


def retime(root: Path) -> dict:
    """The run's speed and tempo from the project file into the built character, without
    building anything else (the pictures do not change)."""
    path = root / "character" / "character.json"
    man = jload(path)
    if not man:
        raise SystemExit(f"{root.name} has no character yet: build it first")
    _run_feel(man, conf_of(root))
    path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    out = {
        "run_speed_mps": man["run_speed_mps"],
        "measured_mps": man["run_speed_measured_mps"],
        "run_tempo": man["run_tempo"],
        "cycle_seconds": man["cycle_seconds"],
    }
    print("RETIMED", json.dumps(out), flush=True)
    return out


def _cell(sheets, f, mirror, k, cw, chh, label=None):
    import cv2
    import numpy as np

    x, y, w, h = f["rect"]
    img = sheets[f["sheet"]][y : y + h, x : x + w]
    ox = f["offset"][0]
    if mirror:
        img = img[:, ::-1]
        ox = -(ox + w)
    im = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cell = np.full((chh, cw, 3), NIGHT, np.uint8)
    px0, py0 = int(cw / 2 + ox * k), int(chh - 8 + f["offset"][1] * k)
    x0, y0 = max(px0, 0), max(py0, 0)
    x1, y1 = min(px0 + im.shape[1], cw), min(py0 + im.shape[0], chh)
    if x1 > x0 and y1 > y0:
        part = im[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        al = part[..., 3:4].astype(np.float32) / 255.0
        cell[y0:y1, x0:x1] = (part[..., :3] * al + cell[y0:y1, x0:x1] * (1 - al)).astype(np.uint8)
    cv2.line(cell, (0, chh - 8), (cw, chh - 8), (90, 70, 70), 1)
    if label:
        cv2.putText(cell, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return cell


def sheet(root: Path, turntable=False, sync=False, ring: str | None = None, standing=False) -> None:
    import cv2
    import numpy as np

    out_dir = root / ".stve" / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"@{ring}" if ring and ring != "eye" else ""
    if turntable:
        cap = cv2.VideoCapture(str(root / "clips" / f"turntable{tag}.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            print(f"no turntable clip for this ring yet (clips/turntable{tag}.mp4)")
            return
        cells = []
        for k in range(0, n, max(1, n // 96)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            cell = cv2.resize(f[int(h * 0.06) : int(h * 0.97), int(w * 0.32) : int(w * 0.68)], (170, 240))
            cv2.putText(cell, str(k), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cells.append(cell)
        while len(cells) % 16:
            cells.append(np.zeros_like(cells[0]))
        img = np.vstack([np.hstack(cells[i : i + 16]) for i in range(0, len(cells), 16)])
        dst = out_dir / f"turntable{tag}.jpg"
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 86])
        print("SHEET " + str(dst))
        return
    man = jload(root / "character" / "character.json")
    if not man:
        print("no character yet: build it first")
        return
    rings = man.get("rings") or [
        {"name": "eye", "directions": man["directions"], "sync": man.get("sync", {}), "turn": man.get("turn")}
    ]
    R = next((r for r in rings if r["name"] == (ring or "eye")), None)
    if R is None:
        print('this character has no ring "' + str(ring) + '". Rings: ' + ", ".join(r["name"] for r in rings))
        return

    def load(pack_path):
        base = root / "character" / pack_path
        pack = jload(base / "hero.json")
        return pack, {
            q["index"]: cv2.imread(str(base / q["file"]), cv2.IMREAD_UNCHANGED)
            for q in pack["sheets"]
            if q["kind"] == "body"
        }

    if standing:
        t = R.get("turn")
        if not t:
            print("this ring has no standing views yet")
            return
        pack, sheets = load(t["pack"])
        frames = pack["animations"][t["action"]]["frames"]
        k = 0.5 * 568.0 / pack["target_height"]
        cells = [
            _cell(sheets, f, False, k, 170, 330, f"{t['angles'][i]:.0f} deg  f{f['src']}")
            for i, f in enumerate(frames)
        ]
        while len(cells) % 13:
            cells.append(np.full((330, 170, 3), NIGHT, np.uint8))
        dst = out_dir / f"standing{tag}.jpg"
        cv2.imwrite(
            str(dst),
            np.vstack([np.hstack(cells[i : i + 13]) for i in range(0, len(cells), 13)]),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        print("SHEET " + str(dst))
        return
    rows = []
    if sync:
        act = next((a for a in R.get("sync", {})), None)
        if not act:
            print("no gait to compare: this ring has no synchronised action")
            return
        for d in ALL:
            if d not in R["directions"]:
                continue
            info = R["directions"][d]
            pack, sheets = load(info["pack"])
            frames = pack["animations"][act]["frames"]
            k = (270 - 16) / (pack["target_height"] * 1.14)
            cells = []
            for q in range(10):
                ph = (q / 10 + float(R["sync"][act].get(d, 0.0))) % 1.0
                f = frames[min(int(ph * len(frames)), len(frames) - 1)]
                cells.append(
                    _cell(
                        sheets,
                        f,
                        info.get("mirror"),
                        k,
                        200,
                        270,
                        (f"{d} " + ("(mirror) " if info.get("mirror") else "") if q == 0 else "")
                        + f"{q / 10:.1f}",
                    )
                )
            rows.append(np.hstack(cells))
        dst = out_dir / f"sync{tag}.jpg"
    else:
        for d in ALL:
            if d not in R["directions"]:
                continue
            info = R["directions"][d]
            pack, sheets = load(info["pack"])
            cells = []
            for action in man["actions"]:
                a = pack["animations"].get(action)
                if not a:
                    continue
                frames = a["frames"]
                k = min(1.0, (250 - 14) / max(pack["target_height"] * 1.12, 1))
                for q in range(6):
                    f = frames[int(q * len(frames) / 6)]
                    cells.append(
                        _cell(
                            sheets,
                            f,
                            info.get("mirror"),
                            k,
                            190,
                            250,
                            (f"{d} {action}" + (" (mirror)" if info.get("mirror") else ""))
                            if q == 0
                            else None,
                        )
                    )
            if cells:
                rows.append(np.hstack(cells))
        dst = out_dir / f"directions{tag}.jpg"
    wmax = max(r.shape[1] for r in rows)
    rows = [
        np.hstack([r, np.full((r.shape[0], wmax - r.shape[1], 3), NIGHT, np.uint8)])
        if r.shape[1] < wmax
        else r
        for r in rows
    ]
    cv2.imwrite(str(dst), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("SHEET " + str(dst))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument(
        "command",
        choices=["plan", "frames", "build", "sheet", "retime"],
        help="retime: the run's speed and tempo from the project file into the built character (no pictures change)",
    )
    ap.add_argument("--only", help='build: these directions (and "turn" for the standing views) only')
    ap.add_argument(
        "--ring", help='one camera-height ring only (default: all for build and frames, "eye" for sheets)'
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-rematte", action="store_true")
    ap.add_argument("--turntable", action="store_true")
    ap.add_argument(
        "--sync", action="store_true", help="sheet: every direction at the same moments of the stride"
    )
    ap.add_argument("--standing", action="store_true", help="sheet: the standing views with their angles")
    args = ap.parse_args(argv)
    root = Path(args.project).resolve()
    if args.command == "plan":
        print(json.dumps(plan(root), indent=1))
    elif args.command == "frames":
        frames_from_turntable(root, args.ring)
    elif args.command == "build":
        build(root, args.only.split(",") if args.only else None, args.force, args.no_rematte, args.ring)
    elif args.command == "sheet":
        sheet(root, args.turntable, args.sync, args.ring, args.standing)
    elif args.command == "retime":
        retime(root)
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
