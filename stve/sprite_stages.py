"""Stage, extract, review and pack 2D character clips."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NIGHT = (46, 20, 24)
FAMILIES = ("jump", "leap", "combo", "heavy", "reach", "air")
HERO = re.compile(r"\d\d-[a-z0-9_]+")


def jload(p, fallback=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return fallback


def jsave(p, v):
    Path(p).write_text(json.dumps(v, indent=1), encoding="utf-8")


def conf_of(root: Path) -> dict:
    if not (root / "heroes.json").exists():
        raise SystemExit("Expected heroes.json in the project directory")
    return jload(root / ".stve" / "project.json", {}) or {}


def names_of(root: Path, given: str | None) -> list:
    if given:
        return [n for n in given.split(",") if n]
    return sorted(p.stem for p in (root / "heroes").glob("*.png") if HERO.fullmatch(p.stem))


def start_frames(root, names, force):
    import cv2
    from forge.heroimg import matte_flat, stage_frame

    out = root / "staged"
    out.mkdir(exist_ok=True)
    for n in names:
        src = root / "heroes" / f"{n}.png"
        if not src.exists():
            print(n, "has no image (heroes/%s.png)" % n)
            continue
        dst = out / f"{n}-start.png"
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime and not force:
            print(n, "start frame is up to date")
            continue
        rgba = matte_flat(cv2.imread(str(src)))
        cv2.imwrite(str(out / f"{n}-cutout.png"), rgba)
        frame, s = stage_frame(rgba)
        cv2.imwrite(str(dst), frame)
        print(n, "staged at scale", round(s, 3), flush=True)


def extract(root, names, force, conf):
    from forge.flatclip import extract_clip

    pose = None
    for n in names:
        for clip, name in (
            (root / "clips" / f"{conf.get('clip_prefix', 'main-')}{n}.mp4", n),
            (root / "clips" / f"idle-{n}.mp4", f"idle-{n}"),
        ):
            if not clip.exists():
                print(name, ": no clip", clip.name)
                continue
            if (root / "frames" / f"{name}.json").exists() and not force:
                print(name, "already extracted")
                continue
            if pose is None:
                from forge.pose2d import PoseModel

                pose = PoseModel()
            t = time.time()
            extract_clip(clip, name, root / "frames", pose)
            print(name, "extracted in", round(time.time() - t, 1), "s", flush=True)


def idle_loop(root, names, force):
    from forge.idleloop import make_idle_loop

    for n in names:
        if not (root / "frames" / f"idle-{n}.json").exists():
            print(n, ": idle clip not extracted yet")
            continue
        if (root / "frames" / f"loop-{n}.json").exists() and not force:
            print(n, "loop exists")
            continue
        make_idle_loop(root / "frames", f"idle-{n}", f"loop-{n}", main=n)
        print(n, "loop made", flush=True)


def ranges(root, names, freeze):
    from forge.heroclips import segment

    over = jload(root / "overrides.json", {}) or {}
    out = {}
    for n in names:
        if not (root / "frames" / f"{n}.json").exists():
            print(n, ": not extracted yet")
            continue
        seg = segment(root / "frames", n, log=lambda *a: None)
        seg.update(over.get(n, {}))
        keep = {
            k: seg[k]
            for k in ("idle", "run", "power", "power_peak", "jump_rise", "jump_fall", "fx_cut", "peak_reach")
            if k in seg
        }
        out[n] = keep
        if freeze:
            o = over.setdefault(n, {})
            for k in ("run", "power", "power_peak", "jump_rise", "jump_fall"):
                if k in seg and k not in o:
                    o[k] = seg[k]
    if freeze:
        jsave(root / "overrides.json", over)
    print("RANGES " + json.dumps(out))


def rematte(root, names):
    from forge.idleloop import make_idle_loop
    from forge.neuralmatte import Segmenter, rematte_clip

    fr = root / "frames"
    over = jload(root / "overrides.json", {}) or {}
    seg = Segmenter()
    for n in names:
        o = over.get(n)
        if not o or "run" not in o or "power" not in o:
            print(n, ': ranges are not frozen (run the "ranges" stage with --freeze first)')
            continue
        t = time.time()
        want = set(range(6))
        want.update(range(o["run"][0], o["run"][1] + 1))
        want.update(range(o["power"][0], o["power"][1] + 1))
        want.update(k for k in (o.get("jump_rise"), o.get("jump_fall")) if k is not None)
        rematte_clip(fr, n, seg, sorted(want))
        lm = jload(fr / f"loop-{n}.json")
        if lm:
            i, j = lm["loop"]
            step, blend = lm["step"], lm["blend"]
            length = j - i
            n_out = length // step
            idle = (
                set(range(6))
                | {i + q * step for q in range(n_out)}
                | {i + q * step - length for q in range(n_out - blend, n_out)}
            )
            rematte_clip(fr, f"idle-{n}", seg, sorted(k for k in idle if k >= 0))
            make_idle_loop(fr, f"idle-{n}", f"loop-{n}", main=n, step=step, blend=blend, loop=(i, j))
        print(n, "re-matted in", round(time.time() - t, 1), "s", flush=True)


def moves(root, names, force, no_rematte):
    from forge.flatclip import extract_clip
    from forge.moveclips import segment_combo, segment_heavy, segment_jump, segment_leap, segment_reach

    fr = root / "frames"
    pose = None
    for n in names:
        for fam in FAMILIES:
            clip = root / "clips" / f"{fam}-{n}.mp4"
            if clip.exists() and (force or not (fr / f"{fam}-{n}.json").exists()):
                if pose is None:
                    from forge.pose2d import PoseModel

                    pose = PoseModel()
                t = time.time()
                extract_clip(clip, f"{fam}-{n}", fr, pose)
                print(f"{fam}-{n}", "extracted in", round(time.time() - t, 1), "s", flush=True)
    over = jload(root / "overrides.json", {}) or {}
    keepers = {
        "jump": ("rise", "fall", "land", "airborne", "scale"),
        "leap": ("rise", "fall", "land", "airborne", "scale"),
        "combo": ("hits", "scale"),
        "heavy": ("range", "release", "scale"),
        "reach": ("range", "release", "scale"),
    }
    finders = {
        "jump": segment_jump,
        "leap": segment_leap,
        "combo": segment_combo,
        "heavy": segment_heavy,
        "reach": segment_reach,
    }
    todo = {}
    for n in names:
        o = over.setdefault(n, {})
        for fam, find in finders.items():
            if not (fr / f"{fam}-{n}.json").exists():
                continue
            if "clip" in o.get(fam, {}):
                continue
            found = find(fr, f"{fam}-{n}", n)
            found.update(o.get(fam, {}))
            o[fam] = {**o.get(fam, {}), **{k: found[k] for k in keepers[fam] if k in found}}
            if fam in ("jump", "leap"):
                idx = set(range(found["rise"][0], found["land"][1] + 1))
            elif fam == "combo":
                idx = {k for a, b, _ in found["hits"] for k in range(a, b + 1)}
            else:
                idx = set(range(found["range"][0], found["range"][1] + 1))
            todo[f"{fam}-{n}"] = set(range(8)) | idx
            print(f"{fam}-{n}", json.dumps(o[fam]), flush=True)

        if (fr / f"air-{n}.json").exists():
            meta = jload(fr / f"air-{n}.json")
            todo[f"air-{n}"] = set(range(len(meta["frames"])))
    jsave(root / "overrides.json", over)
    if no_rematte:
        return
    from forge.neuralmatte import Segmenter, rematte_clip

    seg = None
    for name, idx in todo.items():
        meta = jload(fr / f"{name}.json")
        if meta.get("neural") and not force:
            continue
        seg = seg or Segmenter(size=768)
        rematte_clip(fr, name, seg, sorted(i for i in idx if i < len(meta["frames"])))
        print(name, "re-matted", flush=True)


def pack(root, names):
    (root / "_gen").mkdir(exist_ok=True)
    cmd = [sys.executable, "-X", "utf8", str(HERE / "build_heroes.py")]
    if names:
        cmd.append(",".join(names))
    raise SystemExit(subprocess.run(cmd, cwd=root).returncode)


def _tile(cells, cols, label_h=0):
    import numpy as np

    while len(cells) % cols:
        cells.append(np.full_like(cells[0], NIGHT))
    return np.vstack([np.hstack(cells[k : k + cols]) for k in range(0, len(cells), cols)])


def _frame_on_night(folder: Path, idx: int, cell=(220, 300), zoom=None):
    """Frame crop `idx` of an extracted clip, composited on the night colour, feet on one line."""
    import cv2
    import numpy as np

    canvas = np.full((cell[1], cell[0], 3), NIGHT, np.uint8)
    p = folder / f"c{idx:04d}.png"
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None
    if img is not None and img.shape[2] == 4:
        s = zoom or min((cell[0] - 8) / img.shape[1], (cell[1] - 26) / img.shape[0], 4.0)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        w, h = min(w, cell[0]), min(h, cell[1] - 20)
        img = img[:h, :w]
        x0, y0 = (cell[0] - w) // 2, cell[1] - h - 4
        a = img[..., 3:4].astype(np.float32) / 255.0
        canvas[y0 : y0 + h, x0 : x0 + w] = (
            img[..., :3] * a + canvas[y0 : y0 + h, x0 : x0 + w] * (1 - a)
        ).astype(np.uint8)
    cv2.putText(canvas, str(idx), (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def sheet(root, kind, name, clip, a, b, step, out):
    import cv2

    fr = root / "frames"
    out_dir = root / ".stve" / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    over = (jload(root / "overrides.json", {}) or {}).get(name, {})
    if kind == "pack":
        p = root / "_gen" / f"pack-{name}.jpg"
        print("SHEET " + str(p) if p.exists() else "no pack preview yet: build the pack first")
        return
    if kind == "edges":
        idx = sorted(
            set(range(over.get("run", [0, 8])[0], over.get("run", [0, 8])[1] + 1, 3))
            | set(range(over.get("power", [0, 0])[0], over.get("power", [0, 0])[1] + 1, 3))
        )[:12]
        cells = [_frame_on_night(fr / name, i, cell=(440, 600)) for i in idx]
        img = _tile(cells, 4)
    else:
        target = clip or {"frames": name, "loop": f"loop-{name}", "moves": clip or f"jump-{name}"}[kind]
        meta = jload(fr / f"{target}.json")
        if not meta:
            print(f"{target} is not extracted")
            return
        n = len(meta["frames"])
        if kind == "loop":
            idx = list(range(0, n, max(1, n // 12)))[:12] + [n - 3, n - 2, n - 1, 0, 1, 2]
        else:
            lo = 0 if a is None else a
            hi = n - 1 if b is None else min(b, n - 1)
            st = step or max(1, (hi - lo) // 35)
            idx = list(range(lo, hi + 1, st))[:48]
        cells = [_frame_on_night(fr / target, i) for i in idx]
        img = _tile(cells, 8 if len(cells) > 16 else 6)
        name = target
    dst = Path(out) if out else out_dir / f"{kind}-{name}.jpg"
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 86])
    print("SHEET " + str(dst))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("stage")
    ap.add_argument("--names")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--no-rematte", action="store_true")
    ap.add_argument("--kind", default="frames")
    ap.add_argument("--clip")
    ap.add_argument("--a", type=int)
    ap.add_argument("--b", type=int)
    ap.add_argument("--step", type=int)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    root = Path(args.project).resolve()
    conf = conf_of(root)
    names = names_of(root, args.names)
    if not names or any(not HERO.fullmatch(n) for n in names):
        raise SystemExit("Supply heroes/NN-name.png or --names NN-name")
    st = args.stage
    if st == "start_frames":
        start_frames(root, names, args.force)
    elif st == "extract":
        extract(root, names, args.force, conf)
    elif st == "idle_loop":
        idle_loop(root, names, args.force)
    elif st == "ranges":
        ranges(root, names, args.freeze)
    elif st == "rematte":
        rematte(root, names)
    elif st == "moves":
        moves(root, names, args.force, args.no_rematte)
    elif st == "pack":
        pack(root, names if args.names else [])
    elif st == "sheet":
        sheet(root, args.kind, names[0], args.clip, args.a, args.b, args.step, args.out)
    else:
        raise SystemExit(f"unknown stage {st}")
    print("STAGE DONE", flush=True)


if __name__ == "__main__":
    main()
