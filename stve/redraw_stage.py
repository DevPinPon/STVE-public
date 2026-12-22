"""Plan, register, review or revert externally redrawn frames."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from stve import paths

HERO_ID = re.compile(r"\d\d-[a-z0-9_]+")


def conf_of(root: Path) -> dict:
    return paths.read_json(root / ".stve" / "project.json", {}) or {}


def character_of(root: Path, clip: str) -> str:
    m = HERO_ID.search(clip)
    if m and (root / "heroes" / f"{m.group(0)}.png").exists():
        return m.group(0)
    return conf_of(root).get("character", root.name)


def design_of(root: Path, character: str, given: str | None = None) -> Path:
    """the character's approved design image: --design, else heroes/<id>.png, else the project's hero image"""
    if given:
        p = Path(given)
        p = p if p.is_absolute() else root / p
        if not p.exists():
            raise SystemExit(f"no design image {p}")
        return p
    for p in (root / "heroes" / f"{character}.png", root / "heroes" / f"{root.name}.png"):
        if p.exists():
            return p
    pics = sorted((root / "heroes").glob("*.png")) if (root / "heroes").is_dir() else []
    if len(pics) == 1:
        return pics[0]
    raise SystemExit("give the design image with --design (the approved picture of the character)")


def run_of(root: Path, args) -> Path:
    if args.run:
        p = Path(args.run)
        p = p if p.is_absolute() else root / p
    elif args.clip:
        p = root / "redraw" / args.clip
    else:
        raise SystemExit("give --clip NAME (frames/NAME) or --run FOLDER")
    if not p.resolve().is_relative_to(root.resolve()):
        raise SystemExit("the run must be inside the project")
    return p.resolve()


def _plan(root: Path, args) -> int:
    from forge import redraw

    if not args.clip:
        raise SystemExit("give --clip NAME: the frames to redraw are frames/NAME")
    frames = root / "frames" / args.clip
    if not frames.is_dir():
        raise SystemExit(f"no frames/{args.clip}: extract the clip first")
    run = run_of(root, args)
    if (run / "manifest.json").exists():
        painted = sorted(p.name for p in run.glob("s[0-9][0-9]-out.png"))
        if painted:
            raise SystemExit(
                f"{run} has paintings already ({', '.join(painted)}): plan into another folder with --run"
            )
        if not args.force:
            raise SystemExit(f"{run} is planned already: --force plans it again")
    character = character_of(root, args.clip)
    design = design_of(root, character, args.design)
    cols, rows = (int(v) for v in args.grid.lower().split("x"))
    cw, ch = (int(v) for v in args.canvas.lower().split("x"))
    cells = None
    if args.range:
        a, b = (int(v) for v in args.range.split("-"))
        cells = list(range(a, b + 1, max(1, args.step)))
    man = redraw.plan(
        frames,
        run,
        design=design,
        cells=cells,
        step=args.step,
        cols=cols,
        rows=rows,
        canvas=(cw, ch),
        clip=args.clip,
        character=character,
        log=lambda *a: print(*a, flush=True),
    )
    print(
        f"REDRAW PLAN {run} : {man['frames_total']} frames ({man['out_fps']:g} fps) in {len(man['sessions'])} sessions of "
        f"{cols}x{rows} panels. Paint them OUTSIDE the app as PAINT.txt says (each sNN-in.png with the design {design.name} "
        f"and prompt.txt -> sNN-out.png), then run fix.",
        flush=True,
    )
    return 0


def _fix(root: Path, args) -> int:
    from forge import redraw

    run = run_of(root, args)
    man = redraw.jload(run / "manifest.json")
    if not man:
        raise SystemExit(f"{run} has no manifest.json: plan it first (plan)")
    character = man.get("character") or man.get("hero") or character_of(root, man.get("frames") or "")
    design = design_of(root, character, args.design or man.get("design") or None)
    rep = redraw.fix(run, design, local=args.local, force=args.force, log=lambda *a: print(*a, flush=True))
    ch = rep["checks"]
    d = ch.get("design_first_frame", {}).get("dE", {})
    seams = ch.get("seams", {})
    st = ch.get("steadiness", {})
    print(
        f"REDRAW FIX {run.name}: {rep['frames_in_clip_order']} frames fixed in {len(rep['painted'])} sessions"
        + (f" ({len(rep['missing'])} not painted yet)" if rep["missing"] else "")
        + ". "
        + (
            f"Distance to the design on the first frame: footage {d.get('footage')}, redraw {d.get('redraw')}, fixed {d.get('fixed')} dE. "
            if d
            else ""
        )
        + (
            f"Seams: redraw {seams['redraw']['mean']} -> fixed {seams['fixed']['mean']} dE. "
            if seams.get("redraw") and seams.get("fixed")
            else ""
        )
        + (
            f"Colour jump at session changes: redraw {st['redraw']['at_session_change']} -> fixed {st['fixed']['at_session_change']} "
            f"(footage {st['footage']['at_session_change']}). "
            if st.get("fixed")
            else ""
        )
        + f"Look at {run / 'fixed' / 'eval'} (compare.mp4, design.png, overview.png) before it counts.",
        flush=True,
    )
    return 0


def _apply(root: Path, args, back: bool) -> int:
    from forge import redraw

    run = run_of(root, args)
    if not (run / "manifest.json").exists():
        raise SystemExit(f"{run} has no manifest.json")
    log = lambda *a: print(*a, flush=True)
    if back:
        ok = redraw.revert(run, root / "frames", log)
        print(
            f"REDRAW REVERT {run.name}: {'footage frames back; rebuild the pack' if ok else 'nothing to put back'}",
            flush=True,
        )
        return 0
    r = redraw.apply(run, root / "frames", log)
    print(
        f"REDRAW APPLY {run.name}: {r['redrawn']} redrawn frames and {r['held']} held frames in frames/"
        f"{redraw.jload(run / 'manifest.json').get('frames')}. Rebuild the pack (the build uses them); revert puts the "
        f"footage back.",
        flush=True,
    )
    return 0


def _status(root: Path) -> int:
    from forge import redraw

    runs = (
        sorted(p.parent for p in (root / "redraw").glob("*/manifest.json"))
        if (root / "redraw").is_dir()
        else []
    )
    if not runs:
        print("no redraw runs in this project (plan one with plan)")
    for r in runs:
        s = redraw.state(r)
        meta = paths.read_json(root / "frames" / f"{s['clip']}.json", {}) or {}
        applied = (meta.get("redraw") or {}).get("run", "")
        print(
            f"{r.name}: {s['state']}, {s['painted']} of {s['sessions']} sessions painted"
            + (f", applied ({applied})" if applied else ""),
            flush=True,
        )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("action", choices=["plan", "fix", "apply", "revert", "status"])
    ap.add_argument("--clip", help="the clip's frames name (frames/NAME)")
    ap.add_argument("--run", help="the run folder (default redraw/<clip>)")
    ap.add_argument("--design", help="the approved design image (default heroes/<character>.png)")
    ap.add_argument("--step", type=int, default=2, help="redraw every Nth frame (2: 12 fps of a 24 fps clip)")
    ap.add_argument("--range", help="only frames A-B")
    ap.add_argument("--grid", default="4x3")
    ap.add_argument("--canvas", default="1536x1024")
    ap.add_argument("--local", type=float, default=15.0, help="local pass strength in dE (0: off)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.project).resolve()
    try:
        if args.action == "plan":
            code = _plan(root, args)
        elif args.action == "fix":
            code = _fix(root, args)
        elif args.action in ("apply", "revert"):
            code = _apply(root, args, args.action == "revert")
        else:
            code = _status(root)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"REDRAW {args.action}: {exc}", flush=True)
        code = 1
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        print(f"REDRAW {args.action}: {exc.code}", flush=True)
        code = 1
    print("STAGE DONE" if code == 0 else "STAGE FAILED", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
