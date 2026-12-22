"""Redraw"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import colourfix as cf

BG = (216, 214, 215)
LINE = (176, 174, 175)
MARGIN = 8
INSET, SEARCH, NFFT = 6, 64, 512
KEY_HI = 10.0
LINE_ZONE = 16
EDGE = 16

PROMPT = """Redraw every panel in this grid with crisp, high-detail linework, rich cel-shading and clean lighting, in the style of the design sheet, while keeping the exact poses, framing and proportions identical.

Image 1 is the grid to redraw: a {cols}-column by {rows}-row grid of {cells} equal panels (read left to right, top to bottom, with thin divider lines between them). Every panel shows the SAME character, one frame of one continuous animation. Image 2 is the approved design sheet of this character: keep its design exactly as painted there (face, eyes, hair, costume, trims, every colour and every material). Do NOT copy the pose of image 2.

Output: the same {cols}x{rows} grid on a landscape canvas of exactly the same size and proportions as image 1 ({width} by {height} pixels), the same panel positions and the same thin divider lines. In every panel the character keeps the exact pose, position, size, feet line and proportions of the same panel in image 1. Do not re-pose, re-crop, zoom, mirror, swap, merge or reorder panels, and do not leave any panel empty. Draw all panels in one identical rendering: clean ink linework of even weight, multi-tone cel-shading with hard-edged shadow shapes, lighting from the upper left. Frames that are nearly identical in image 1 must stay nearly identical in the output: do not vary colours, line weight, face or details from panel to panel. Where something in image 1 is blurred or smeared (for example a moving hand), draw it cleanly as it would be in that same position.

Background: flat plain light grey (#D8D6D7), identical in every panel, nothing behind the character. No scenery, no ground, no cast shadows, no effects, no smoke, no text, no labels, no numbers, no watermarks.
"""

PAINT = """How to paint this run (outside the app; the app never paints it):

  For each session sNN, one request to the image model, with
    image 1: sNN-in.png (the grid to paint over)
    image 2: the design sheet ({design})
    the prompt: prompt.txt
  and save the picture it returns here as sNN-out.png (beside sNN-in.png).

  Sessions are independent: they can be painted in any order, by any number of chats. A painted grid of another size
  is resampled; panels may drift a little, the register step fits each one back onto its footage frame.
  Then run the stage fix. Do not edit sNN-in.png or manifest.json.

Sessions: {sessions}
"""


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def jload(path, fallback=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else fallback


def jsave(path, value, indent=1):
    Path(path).write_text(json.dumps(value, indent=indent), encoding="utf-8")


def frame_info(img: Image.Image) -> dict | None:
    """where the figure is in one frame crop: feet centre (ax), lowest point (ay), extent"""
    a = np.asarray(img.getchannel("A")) > 127
    ys, xs = np.where(a)
    if not len(xs):
        return None
    top, bottom, left, right = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    h = bottom - top + 1
    ax = float(np.where(a[bottom - max(1, int(0.15 * h)) : bottom + 1])[1].mean())
    return dict(
        ax=ax, ay=bottom, top=top, left=left, right=right, w=right - left + 1, h=h, W=img.width, H=img.height
    )


def placement(v: dict, scale: float, pw: int, ph: int, margin: int = MARGIN) -> list:
    """[x0, y0, rw, rh]: where the frame crop, resized by scale, sits in its panel (feet centre on the panel centre,
    lowest point on the ground line, moved in where it would leave the panel)"""
    ground = ph - margin
    x0 = round(pw / 2 - v["ax"] * scale)
    x0 = max(margin - round(v["left"] * scale), min(x0, pw - margin - round((v["right"] + 1) * scale)))
    return [
        int(x0),
        int(round(ground - v["ay"] * scale)),
        int(round(v["W"] * scale)),
        int(round(v["H"] * scale)),
    ]


def make_panel(img: Image.Image, place: list, pw: int, ph: int) -> Image.Image:
    x0, y0, rw, rh = place
    im = img.resize((rw, rh), Image.LANCZOS)
    p = Image.new("RGB", (pw, ph), BG)
    p.paste(im, (x0, y0), im)
    return p


def plan(
    frames_dir,
    run,
    design=None,
    cells=None,
    step=2,
    cols=4,
    rows=3,
    canvas=(1536, 1024),
    clip="",
    character="",
    log=print,
) -> dict:
    """Lay a clip's frames out in grids for an image model to paint over. frames_dir: <project>/frames/<clip>."""
    frames_dir, run = Path(frames_dir), Path(run)
    meta = jload(frames_dir.parent / f"{frames_dir.name}.json", {}) or {}
    recs = meta.get("frames") or []
    have = sorted(int(p.stem[1:]) for p in frames_dir.glob("c[0-9][0-9][0-9][0-9].png"))
    if cells is None:
        cells = list(range(0, (max(have) + 1) if have else 0, max(1, int(step))))
    sel = [n for n in cells if n in set(have) and (not recs or (n < len(recs) and recs[n]))]
    if not sel:
        raise ValueError(f"no frames to plan in {frames_dir}")
    cw, ch = canvas
    pw, ph = cw // cols, ch // rows
    per = cols * rows
    imgs = {n: Image.open(frames_dir / f"c{n:04d}.png").convert("RGBA") for n in sel}
    info = {n: frame_info(im) for n, im in imgs.items()}
    sel = [n for n in sel if info[n]]
    wmax, hmax = max(info[n]["w"] for n in sel), max(info[n]["h"] for n in sel)
    scale = math.floor(min((pw - 2 * MARGIN) / wmax, (ph - 2 * MARGIN) / hmax) * 100) / 100
    log(
        f"{cols}x{rows} on {cw}x{ch}: panel {pw}x{ph}; widest frame {wmax} px, tallest {hmax} px -> scale {scale}"
    )
    place = {n: placement(info[n], scale, pw, ph) for n in sel}
    sessions, nxt = [], 0
    while nxt < len(sel):
        witness = sessions[-1]["owned"][-1] if sessions else None
        owned = sel[nxt : nxt + (per if witness is None else per - 1)]
        sessions.append(dict(id=len(sessions) + 1, witness=witness, owned=owned))
        nxt += len(owned)
    run.mkdir(parents=True, exist_ok=True)
    for s in sessions:
        sid = f"s{s['id']:02d}"
        cl = ([s["witness"]] if s["witness"] is not None else []) + s["owned"]
        (run / sid / "in").mkdir(parents=True, exist_ok=True)
        grid = Image.new("RGB", (cw, ch), BG)
        for i, n in enumerate(cl):
            p = make_panel(imgs[n], place[n], pw, ph)
            p.save(run / sid / "in" / f"p{i + 1:02d}-c{n:04d}.png")
            grid.paste(p, ((i % cols) * pw, (i // cols) * ph))
        d = ImageDraw.Draw(grid)
        for c in range(1, cols):
            d.line([(c * pw, 0), (c * pw, rows * ph)], fill=LINE, width=2)
        for r in range(1, rows):
            d.line([(0, r * ph), (cw, r * ph)], fill=LINE, width=2)
        grid.save(run / f"{sid}-in.png")
        s.update(cells=cl, grid_in=f"{sid}-in.png", grid_out=f"{sid}-out.png")
    fps = int(meta.get("fps") or 24)
    man = dict(
        clip=clip or frames_dir.name,
        frames=frames_dir.name,
        character=character,
        design=str(design or ""),
        source_fps=fps,
        step=int(step),
        out_fps=round(fps / max(1, int(step)), 3),
        frames_total=len(sel),
        grid=dict(cols=cols, rows=rows, canvas=[cw, ch], panel=[pw, ph]),
        scale=scale,
        ground_y=ph - MARGIN,
        margin=MARGIN,
        anchor="feet centre x, lowest point y; moved in where it would leave the panel",
        place={str(n): place[n] for n in sel},
        sessions=sessions,
        made=time.strftime("%Y-%m-%d %H:%M"),
    )
    jsave(run / "manifest.json", man)
    (run / "prompt.txt").write_text(
        PROMPT.format(cols=cols, rows=rows, cells=per, width=cw, height=ch), encoding="utf-8"
    )
    (run / "PAINT.txt").write_text(
        PAINT.format(
            design=design or "the character's design image",
            sessions=", ".join(f"s{s['id']:02d}" for s in sessions),
        ),
        encoding="utf-8",
    )
    log(f"{len(sel)} frames in {len(sessions)} sessions -> {run}")
    return man


def _box(img, i, cols, rows):
    W, H = img.size
    c, r = i % cols, i // cols
    return (round(c * W / cols), round(r * H / rows), round((c + 1) * W / cols), round((r + 1) * H / rows))


def _panel(img, i, cols, rows, pw, ph):
    p = img.crop(_box(img, i, cols, rows))
    return p if p.size == (pw, ph) else p.resize((pw, ph), Image.LANCZOS)


def _fg(p):
    a = np.asarray(p).astype(int)
    core = a[INSET:-INSET, INSET:-INSET]
    ring = np.concatenate(
        [
            core[:8].reshape(-1, 3),
            core[-8:].reshape(-1, 3),
            core[:, :8].reshape(-1, 3),
            core[:, -8:].reshape(-1, 3),
        ]
    )
    bg = np.median(ring, axis=0)
    m = np.abs(a - bg).max(axis=2) > 40
    m[:INSET], m[-INSET:], m[:, :INSET], m[:, -INSET:] = False, False, False, False
    m = cv2.medianBlur((m * 255).astype(np.uint8), 5) > 127
    return m, tuple(int(v) for v in bg)


def best_shift(mi, mo, search=SEARCH):
    """(IoU, dy, dx): the translation of the painted panel that best fits the footage silhouette"""
    A = np.zeros((NFFT, NFFT), np.float32)
    B = np.zeros((NFFT, NFFT), np.float32)
    A[: mi.shape[0], : mi.shape[1]] = mi
    B[: mo.shape[0], : mo.shape[1]] = mo
    corr = np.fft.irfft2(np.fft.rfft2(A) * np.conj(np.fft.rfft2(B)), s=(NFFT, NFFT))
    na, nb = float(A.sum()), float(B.sum())
    idx = np.arange(-search, search + 1)
    sub = corr[np.ix_(idx % NFFT, idx % NFFT)]
    iou = sub / np.maximum(1.0, na + nb - sub)
    k = int(np.argmax(iou))
    return float(iou.flat[k]), int(idx[k // len(idx)]), int(idx[k % len(idx)])


def _shifted(p, dy, dx, bg):
    out = Image.new("RGB", p.size, bg)
    out.paste(p, (dx, dy))
    return out


def register_session(run, man, s, log=print) -> dict:
    run = Path(run)
    sid = f"s{s['id']:02d}"
    cols, rows = man["grid"]["cols"], man["grid"]["rows"]
    pw, ph = man["grid"]["panel"]
    gi = Image.open(run / f"{sid}-in.png").convert("RGB")
    go = Image.open(run / f"{sid}-out.png").convert("RGB")
    size_ok = go.size == gi.size
    for d in ("out", "outal"):
        shutil.rmtree(run / sid / d, ignore_errors=True)
        (run / sid / d).mkdir(parents=True, exist_ok=True)
    cl = s["cells"]
    pout = [_panel(go, i, cols, rows, pw, ph) for i in range(rows * cols)]
    res = []
    for i, n in enumerate(cl):
        name = f"p{i + 1:02d}-c{n:04d}.png"
        pin = (
            Image.open(run / sid / "in" / name).convert("RGB")
            if (run / sid / "in" / name).exists()
            else _panel(gi, i, cols, rows, pw, ph)
        )
        pout[i].save(run / sid / "out" / name)
        mi, _ = _fg(pin)
        mo, bg = _fg(pout[i])
        raw = float((mi & mo).sum() / max(1, (mi | mo).sum()))
        iou, dy, dx = best_shift(mi, mo)
        _shifted(pout[i], dy, dx, bg).save(run / sid / "outal" / name)
        res.append(dict(i=i + 1, frame=n, iou_raw=round(raw, 3), dx=dx, dy=dy, iou=round(iou, 3)))
    empties = [
        dict(i=i + 1, fg_frac=round(float(_fg(pout[i])[0].mean()), 4)) for i in range(len(cl), rows * cols)
    ]
    ious = [r["iou"] for r in res]
    out = dict(
        session=sid,
        size_in=list(gi.size),
        size_out=list(go.size),
        size_ok=size_ok,
        panels=res,
        empty_cells=empties,
        mean_iou_raw=round(float(np.mean([r["iou_raw"] for r in res])), 3),
        mean_iou=round(float(np.mean(ious)), 3),
        min_iou=round(min(ious), 3),
        max_shift=round(max(float(np.hypot(r["dx"], r["dy"])) for r in res), 1),
    )
    jsave(run / f"{sid}-metrics.json", out)
    log(
        f"{sid}: painted {go.size[0]}x{go.size[1]}{'' if size_ok else ' (resampled)'}; IoU {out['mean_iou_raw']} -> "
        f"{out['mean_iou']} after fitting (lowest {out['min_iou']}), largest move {out['max_shift']} px"
    )
    return out


def registered(run, s) -> bool:
    run = Path(run)
    sid = f"s{s['id']:02d}"
    out, al = run / f"{sid}-out.png", run / sid / "outal"
    return (
        out.exists()
        and al.is_dir()
        and len(list(al.glob("*.png"))) == len(s["cells"])
        and al.stat().st_mtime >= out.stat().st_mtime - 1
    )


def register_all(run, man, force=False, log=print) -> dict:
    """register every painted session (those already registered are kept unless force); {sid: metrics or None}"""
    run = Path(run)
    out = {}
    for s in man["sessions"]:
        sid = f"s{s['id']:02d}"
        if not (run / f"{sid}-out.png").exists():
            out[sid] = None
            continue
        out[sid] = (
            register_session(run, man, s, log)
            if force or not registered(run, s)
            else jload(run / f"{sid}-metrics.json")
        )
    return out


def order(man) -> list:
    """[(sid, panel number, clip frame)] of the frames in clip order (a witness panel is a seam check, not a frame)"""
    out = []
    for s in man["sessions"]:
        for k, n in enumerate(s["cells"]):
            if k == 0 and s["witness"] is not None:
                continue
            out.append((f"s{s['id']:02d}", k + 1, n))
    return out


def _design_table(design_u8, variants: dict) -> dict:
    """the first frame, per design colour (k-means 12 on the registered design): median dE of each variant"""
    from sklearn.cluster import KMeans

    M = cv2.GaussianBlur(cf.lab(design_u8), (0, 0), 1.0)
    ok = cf.erode(cf.fg_mask(M), 2) & (cf.local_std(M, 7) < 5.0)
    L = {name: cf.lab(u8) for name, u8 in variants.items()}
    for l in L.values():
        ok &= cf.erode(cf.fg_mask(l), 2)
    if not ok.any():
        return dict(pixels=0, rows=[], dE={})
    count = min(12, len(np.unique(M[ok], axis=0)))
    km = KMeans(count, random_state=0, n_init=4).fit(M[ok])
    cls = km.predict(M[ok])
    rows, tot = [], {name: [] for name in L}
    for c in np.argsort(-np.bincount(cls, minlength=count)):
        sel = cls == c
        if not sel.any():
            continue
        row = dict(design=cf.hexs(km.cluster_centers_[c]), pixels=int(sel.sum()))
        for name, l in L.items():
            d = np.linalg.norm(l[ok][sel] - M[ok][sel], axis=1)
            tot[name].append((int(sel.sum()), float(np.median(d))))
            row[name] = [round(float(np.median(d)), 1), cf.hexs(np.median(l[ok][sel], axis=0))]
        rows.append(row)
    weighted = {
        name: round(float(np.average([m for _, m in t], weights=[n for n, _ in t])), 2)
        for name, t in tot.items()
    }
    return dict(pixels=int(ok.sum()), rows=rows, dE=weighted)


def _seams(run, man, folder) -> dict | None:
    """the same clip frame drawn twice (last panel of a session, witness panel of the next): median dE after a 2 px blur"""
    seams = []
    ss = man["sessions"]
    for i in range(1, len(ss)):
        a_s, b_s = ss[i - 1], ss[i]
        if b_s["witness"] is None:
            continue
        n = a_s["cells"][-1]
        pa = Path(folder(f"s{a_s['id']:02d}")) / f"p{len(a_s['cells']):02d}-c{n:04d}.png"
        pb = Path(folder(f"s{b_s['id']:02d}")) / f"p01-c{n:04d}.png"
        if not (pa.exists() and pb.exists()):
            continue
        A, B = cf.lab(cf.read_rgb(pa)), cf.lab(cf.read_rgb(pb))
        m = cv2.erode((cf.fg_mask(A) & cf.fg_mask(B)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(
            bool
        )
        Ab, Bb = cv2.GaussianBlur(A, (0, 0), 2), cv2.GaussianBlur(B, (0, 0), 2)
        seams.append(float(np.median(np.linalg.norm(Ab[m] - Bb[m], axis=1))))
    if not seams:
        return None
    return dict(
        mean=round(float(np.mean(seams)), 2),
        max=round(float(np.max(seams)), 2),
        each=[round(x, 1) for x in seams],
    )


def _materials(master_u8):
    from sklearn.cluster import KMeans

    M = cf.lab(master_u8)
    m = cf.erode(cf.fg_mask(M), 1)
    mp = M[m]
    sample = mp[np.random.default_rng(0).choice(len(mp), min(len(mp), 60000), replace=False)]
    count = min(8, len(np.unique(sample, axis=0)))
    if not count:
        raise ValueError("Design has no visible foreground")
    km = KMeans(count, random_state=0, n_init=4).fit(sample)
    return km.cluster_centers_.astype(np.float32)


def _steadiness(ordr, folder, cents) -> dict:
    """per design material (k-means 8 on the master), its median colour in each frame; the mean frame-to-frame change
    inside sessions and at session changes (a recoloured session shows as a jump at its start)"""
    series = []
    for sid, k, n in ordr:
        l = cf.lab(cf.read_rgb(Path(folder(sid)) / f"p{k:02d}-c{n:04d}.png"))
        px = l[cf.erode(cf.fg_mask(l), 1)]
        d = ((px[:, None, :] - cents[None]) ** 2).sum(axis=2)
        nn, ok = d.argmin(axis=1), d.min(axis=1) < 400
        series.append(
            [
                np.median(px[ok & (nn == c)], axis=0) if (ok & (nn == c)).sum() >= 150 else None
                for c in range(len(cents))
            ]
        )
    inside, change = [], []
    for i in range(1, len(ordr)):
        same = ordr[i][0] == ordr[i - 1][0]
        for c in range(len(cents)):
            a, b = series[i - 1][c], series[i][c]
            if a is not None and b is not None:
                (inside if same else change).append(float(np.linalg.norm(a - b)))
    return dict(
        inside=round(float(np.mean(inside)), 2) if inside else None,
        at_session_change=round(float(np.mean(change)), 2) if change else None,
    )


def variants(run, fixed) -> list:
    run, fixed = Path(run), Path(fixed)
    return [
        ("footage", lambda sid: run / sid / "in"),
        ("redraw", lambda sid: run / sid / "outal"),
        ("fixed", lambda sid: fixed / sid),
    ]


def checks(run, man, fixed, master, log=print) -> dict:
    run, fixed = Path(run), Path(fixed)
    V = variants(run, fixed)
    ordr = [
        o for o in order(man) if all((Path(f(o[0])) / f"p{o[1]:02d}-c{o[2]:04d}.png").exists() for _, f in V)
    ]
    out = dict(frames=len(ordr))
    cal = np.asarray(Image.open(fixed / "calibration-first-frame.png").convert("RGB"))
    w = cal.shape[1] // 3
    sid, k, n = order(man)[0]
    first = {
        name: cf.read_rgb(Path(f(sid)) / f"p{k:02d}-c{n:04d}.png")
        for name, f in V
        if (Path(f(sid)) / f"p{k:02d}-c{n:04d}.png").exists()
    }
    if len(first) == 3:
        out["design_first_frame"] = _design_table(cal[:, w : 2 * w], first)
        log(
            "distance to the design on the first frame, dE: "
            + ", ".join(f"{a} {b}" for a, b in out["design_first_frame"]["dE"].items())
        )
    out["seams"] = {name: _seams(run, man, f) for name, f in V if name != "footage"}
    if all(out["seams"].values()):
        log(
            f"same frame drawn in two sessions, dE: redraw {out['seams']['redraw']['mean']}, fixed {out['seams']['fixed']['mean']}"
        )
    cents = _materials(cf.read_rgb(master))
    out["steadiness"] = {name: _steadiness(ordr, f, cents) for name, f in V}
    log(
        "colour jump at session changes, dE: "
        + ", ".join(f"{a} {b['at_session_change']}" for a, b in out["steadiness"].items())
        + "; inside sessions: "
        + ", ".join(f"{a} {b['inside']}" for a, b in out["steadiness"].items())
    )
    metrics = [jload(run / f"s{s['id']:02d}-metrics.json") for s in man["sessions"]]
    panels = [p for m in metrics if m for p in m["panels"]]
    if panels:
        out["register"] = dict(
            mean_iou=round(float(np.mean([p["iou"] for p in panels])), 3),
            min_iou=round(min(p["iou"] for p in panels), 3),
            poor=[(p["frame"], p["iou"]) for p in panels if p["iou"] < 0.85],
            moved_far=[
                (p["frame"], p["dx"], p["dy"]) for p in panels if max(abs(p["dx"]), abs(p["dy"])) > 12
            ],
        )
        log(
            f"panels fitted onto the footage: mean IoU {out['register']['mean_iou']}, lowest {out['register']['min_iou']}"
            + (f"; poor fit: {out['register']['poor']}" if out["register"]["poor"] else "")
        )
    return out


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found on PATH")
    return exe


def compare_video(run, man, fixed, out_mp4, log=print) -> Path:
    """footage | first redraw | colour-fixed, in clip order, at the run's frame rate"""
    run = Path(run)
    V = variants(run, fixed)
    font = _font(15)
    frames = []
    for sid, k, n in order(man):
        paths = [Path(f(sid)) / f"p{k:02d}-c{n:04d}.png" for _, f in V]
        if not all(p.exists() for p in paths):
            continue
        ims = [Image.open(p).convert("RGB") for p in paths]
        w, h = ims[0].size
        fr = Image.new("RGB", (len(ims) * (w + 6) - 6, h + 22), (255, 255, 255))
        d = ImageDraw.Draw(fr)
        for j, (im, (name, _)) in enumerate(zip(ims, V)):
            fr.paste(im, (j * (w + 6), 22))
            d.text((j * (w + 6) + 6, 3), f"{name.upper()}   frame {n}  ({sid})", fill=(0, 0, 0), font=font)
        frames.append(fr.resize((fr.width * 3 // 2 // 2 * 2, fr.height * 3 // 2 // 2 * 2), Image.LANCZOS))
    if not frames:
        raise RuntimeError("no frames to compare")
    W, H = frames[0].size
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(man.get("out_fps", 12)),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        str(out_mp4),
    ]
    pr = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        for fr in frames:
            pr.stdin.write(np.asarray(fr, np.uint8).tobytes())
    finally:
        pr.stdin.close()
    err = pr.stderr.read().decode("utf-8", "replace")
    pr.stderr.close()
    if pr.wait() != 0:
        raise RuntimeError("ffmpeg: " + err[-400:])
    log(f"compare video: {out_mp4} ({len(frames)} frames, {W}x{H})")
    return out_mp4


def overview_sheet(run, man, fixed, out_png, count=12) -> Path:
    """frames spread over the clip: footage, redraw, fixed in three rows"""
    V = variants(run, fixed)
    ordr = [
        o for o in order(man) if all((Path(f(o[0])) / f"p{o[1]:02d}-c{o[2]:04d}.png").exists() for _, f in V)
    ]
    pick = [ordr[round(i * (len(ordr) - 1) / max(1, count - 1))] for i in range(min(count, len(ordr)))]
    pw, ph = man["grid"]["panel"]
    cw = 200
    chh = round(cw * ph / pw)
    font = _font(14)
    sheet = Image.new("RGB", (90 + len(pick) * cw, 20 + 3 * chh), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for r, (name, _) in enumerate(V):
        d.text((6, 20 + r * chh + chh // 2 - 8), name, fill=(0, 0, 0), font=font)
    for j, (sid, k, n) in enumerate(pick):
        d.text((90 + j * cw + 4, 2), f"frame {n}", fill=(0, 0, 0), font=font)
        for r, (_, f) in enumerate(V):
            im = (
                Image.open(Path(f(sid)) / f"p{k:02d}-c{n:04d}.png")
                .convert("RGB")
                .resize((cw, chh), Image.LANCZOS)
            )
            sheet.paste(im, (90 + j * cw, 20 + r * chh))
    sheet.save(out_png)
    return Path(out_png)


def design_sheet(run, man, fixed, out_png, zoom=1.6) -> Path:
    """the first frame, full figure: DESIGN (registered master) | footage | redraw | fixed"""
    cal = np.asarray(Image.open(Path(fixed) / "calibration-first-frame.png").convert("RGB"))
    w = cal.shape[1] // 3
    sid, k, n = order(man)[0]
    tiles = [("DESIGN", cal[:, w : 2 * w])] + [
        (name.upper(), cf.read_rgb(Path(f(sid)) / f"p{k:02d}-c{n:04d}.png"))
        for name, f in variants(run, fixed)
    ]
    ys, xs = np.where(cf.fg_mask(cf.lab(tiles[1][1])))
    box = (max(0, xs.min() - 8), max(0, ys.min() - 8), min(w, xs.max() + 8), min(cal.shape[0], ys.max() + 8))
    cw, chh = round((box[2] - box[0]) * zoom), round((box[3] - box[1]) * zoom)
    font = _font(22)
    sheet = Image.new("RGB", (len(tiles) * (cw + 10), chh + 34), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, (name, u8) in enumerate(tiles):
        sheet.paste(Image.fromarray(u8).crop(box).resize((cw, chh), Image.LANCZOS), (i * (cw + 10), 34))
        d.text((i * (cw + 10) + 4, 5), name, fill=(0, 0, 0), font=font)
    sheet.save(out_png)
    return Path(out_png)


def review_sheet(design_png, overview_png, out_png, width=2000) -> Path:
    """the design sheet above the overview, one picture to look at (redraw overview)"""
    ims = [Image.open(p).convert("RGB") for p in (design_png, overview_png)]
    ims = [im.resize((width, round(im.height * width / im.width)), Image.LANCZOS) for im in ims]
    sheet = Image.new("RGB", (width, sum(im.height for im in ims) + 12), (255, 255, 255))
    sheet.paste(ims[0], (0, 0))
    sheet.paste(ims[1], (0, ims[0].height + 12))
    sheet.save(out_png)
    return Path(out_png)


def clip_order(man, fixed) -> int:
    """fixed/redrawn/fNNN-cXXXX.png: the fixed frames in clip order"""
    fixed = Path(fixed)
    out = fixed / "redrawn"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    i = 0
    for sid, k, n in order(man):
        src = fixed / sid / f"p{k:02d}-c{n:04d}.png"
        if src.exists():
            shutil.copyfile(src, out / f"f{i:03d}-c{n:04d}.png")
            i += 1
    return i


def fix(run, master, local=cf.LOCAL_TAU, k=cf.K, force=False, log=print) -> dict:
    """register what was painted, colour-fix it, check it, make the pictures. Returns the report (fixed/report.json)."""
    run = Path(run)
    man = jload(run / "manifest.json")
    if not man:
        raise ValueError(f"{run} has no manifest.json (plan the run first)")
    t0 = time.time()
    reg = register_all(run, man, force=force, log=log)
    painted = [sid for sid, m in reg.items() if m]
    missing = [sid for sid, m in reg.items() if not m]
    if not painted:
        raise ValueError("no session is painted yet (sNN-out.png): see PAINT.txt in the run")
    if f"s{man['sessions'][0]['id']:02d}" not in painted:
        raise ValueError(
            "session 1 must be painted: its first frame is where the design is matched to the footage"
        )
    fixed = run / "fixed"
    report = dict(run=str(run), painted=painted, missing=missing)
    log(
        f"{len(painted)} of {len(reg)} sessions painted"
        + (f"; not painted yet: {', '.join(missing)}" if missing else "")
    )
    report["colour_fix"] = {
        a: b for a, b in cf.fix_run(run, master, fixed, k=k, local=local, log=log).items() if a != "sessions"
    }
    report["frames_in_clip_order"] = clip_order(man, fixed)
    report["checks"] = checks(run, man, fixed, master, log)
    ev = fixed / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    pics = dict(
        compare=str(compare_video(run, man, fixed, ev / "compare.mp4", log)),
        overview=str(overview_sheet(run, man, fixed, ev / "overview.png")),
        design=str(design_sheet(run, man, fixed, ev / "design.png")),
    )
    pics["review"] = str(review_sheet(ev / "design.png", ev / "overview.png", ev / "review.png"))
    report["pictures"] = pics
    report["seconds"] = round(time.time() - t0, 1)
    report["made"] = time.strftime("%Y-%m-%d %H:%M")
    jsave(fixed / "report.json", report)
    return report


def placed_alpha(foot: Image.Image, place: list, pw: int, ph: int) -> np.ndarray:
    """the footage crop's alpha where its panel put it (u8, panel size)"""
    x0, y0, rw, rh = place
    canvas = Image.new("L", (pw, ph), 0)
    canvas.paste(foot.getchannel("A").resize((rw, rh), Image.LANCZOS), (x0, y0))
    return np.asarray(canvas)


def divider_lines(L, bgL):
    """the grid's divider lines as the image model draws them again (2 px, darker than the plan's, a little off the
    panel's edge, then moved by the fit): near an edge, a row or column that is mostly flat grey darker than the
    background. Only the line's grey pixels: where the character crosses a line, the character stays."""
    H, W = L.shape[:2]
    flat = np.hypot(L[..., 1] - bgL[1], L[..., 2] - bgL[2]) < 6
    dark = L[..., 0] - bgL[0]
    grey = flat & (dark < -4) & (dark > -45)
    ys = np.unique(np.r_[0 : min(LINE_ZONE, H), max(H - LINE_ZONE, 0) : H])
    xs = np.unique(np.r_[0 : min(LINE_ZONE, W), max(W - LINE_ZONE, 0) : W])
    hit = np.zeros((H, W), np.uint8)
    hit[ys[grey[ys].mean(1) > 0.5]] = 1
    hit[:, xs[grey[:, xs].mean(0) > 0.5]] = 1
    if not hit.any():
        return hit.astype(bool)
    hit = cv2.dilate(hit, np.ones((5, 5), np.uint8)).astype(bool)
    return hit & flat & (dark < -1)


def key_panel(rgb_u8, inside=None):
    """the flat background keyed to alpha: background reached from the border goes; enclosed background goes too
    when the footage is empty there (a gap between arm and body), and stays when the footage has the character
    there (a light-grey material). inside: where the footage has the character (bool, panel space).
    Returns (rgb u8 with the background's tint taken out, alpha float 0..1)."""
    S = rgb_u8.astype(np.float32)
    L = cf.lab(rgb_u8)
    bgL = cf.bg_of(L)
    B = cf.to_rgb(bgL.reshape(1, 1, 3)).reshape(3).astype(np.float32)
    d = np.linalg.norm(L - bgL, axis=2)
    lines = divider_lines(L, bgL)
    d[lines] = 0.0
    n, lbl = cv2.connectedComponents((d < KEY_HI).astype(np.uint8), connectivity=4)
    border = set(np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]).tolist())) - {0}
    go = set(border)
    if inside is not None:
        fF = np.asarray(inside, bool)
        size = np.bincount(lbl.ravel(), minlength=n)
        filled = np.bincount(lbl.ravel(), weights=fF.ravel().astype(np.float64), minlength=n)
        go |= {c for c in range(1, n) if c not in border and filled[c] < 0.5 * size[c]}
    fig = ~np.isin(lbl, sorted(go))
    if inside is not None:
        near = cv2.dilate(fF.astype(np.uint8), np.ones((19, 19), np.uint8)).ravel().astype(np.float64)
        n2, l2 = cv2.connectedComponents(fig.astype(np.uint8), connectivity=8)
        touch = np.bincount(l2.ravel(), weights=near, minlength=n2)
        far = [c for c in range(1, n2) if touch[c] == 0]
        if far:
            fig[np.isin(l2, far)] = False

    k3 = np.ones((3, 3), np.uint8)
    core = cv2.erode(fig.astype(np.uint8), k3, iterations=2).astype(bool)
    band = cv2.dilate(fig.astype(np.uint8), k3, iterations=2).astype(bool) & ~core
    a = core.astype(np.float32)
    if band.any():
        solid = np.zeros(band.shape, bool)
        if core.any():
            _, labels = cv2.distanceTransformWithLabels(
                (~core).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            table = np.zeros((int(labels.max()) + 1, 3), np.float32)
            table[labels[core]] = L[core]
            solid = fig & (np.linalg.norm(L - table[labels], axis=2) < 8.0)
        lo = (np.clip(B - S, 0, None) / np.maximum(B, 1.0)).max(-1)
        hi = (np.clip(S - B, 0, None) / np.maximum(255.0 - B, 1.0)).max(-1)
        w = np.clip((S.max(-1) - S.min(-1) - 40.0) / 60.0, 0.0, 1.0)
        a_edge = np.clip(np.maximum(lo, w * hi) * 1.08, 0.0, 1.0)
        a_edge = np.where(a_edge < 0.06, 0.0, a_edge)
        a_edge = np.where(solid, 1.0, a_edge)
        a[band] = a_edge[band]
    a[lines] = 0.0
    col = S.copy()
    mixed = (a > 0) & (a < 1)
    col[mixed] = np.clip(B + (S[mixed] - B) / np.maximum(a[mixed], 0.05)[:, None], 0, 255)
    return col.round().astype(np.uint8), a


def to_frame(rgb_u8, a, place, crop_wh):
    """a panel back into frame-crop space (EDGE px of room on each side): BGRA u8. place = [x0, y0, rw, rh] of the
    crop in the panel; crop_wh = the footage crop's size."""
    x0, y0, rw, rh = place
    cw, ch = crop_wh
    sx, sy = rw / cw, rh / ch
    M = np.array([[sx, 0, x0 + (0.5 - EDGE) * sx - 0.5], [0, sy, y0 + (0.5 - EDGE) * sy - 0.5]], np.float32)
    size = (cw + 2 * EDGE, ch + 2 * EDGE)
    pm = rgb_u8.astype(np.float32) * a[..., None]
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    P = cv2.warpAffine(pm, M, size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    A = np.clip(cv2.warpAffine(a, M, size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0), 0, 1)
    rgb = np.clip(P / np.maximum(A, 1e-4)[..., None], 0, 255)
    rgba = np.dstack([rgb, A * 255]).astype(np.float32)
    rgba[A <= 1 / 255] = 0
    return cv2.cvtColor((rgba + 0.5).astype(np.uint8), cv2.COLOR_RGBA2BGRA)


def _backup(frames_root: Path, name: str, keep: Path) -> None:
    shutil.rmtree(keep, ignore_errors=True)
    keep.mkdir(parents=True)
    shutil.copytree(frames_root / name, keep / name)
    shutil.copyfile(frames_root / f"{name}.json", keep / f"{name}.json")


def apply(run, frames_root, log=print) -> dict:
    """the fixed redraw into <frames_root>/<clip>/. The footage frames are kept in
    <run>/footage/ the first time; the records of the footage are the base every time."""
    run, frames_root = Path(run), Path(frames_root)
    man = jload(run / "manifest.json")
    name = man.get("frames") or man.get("hero")
    fixed = run / "fixed"
    if not (fixed / "report.json").exists() and not (fixed / "colour-fix.json").exists():
        raise ValueError("the run is not fixed yet: run fix first")
    meta = jload(frames_root / f"{name}.json")
    if meta is None:
        raise ValueError(f"no frames/{name}.json")
    keep = run / "footage"
    if not meta.get("redraw") or not (keep / f"{name}.json").exists():
        _backup(frames_root, name, keep)
    base = jload(keep / f"{name}.json")
    recs = [dict(r) if r else r for r in base["frames"]]
    place = {int(k): v for k, v in (man.get("place") or {}).items()}
    pw, ph = man["grid"]["panel"]
    done = {}
    W, H = (meta.get("size") or [10**6, 10**6])[:2]
    for sid, k, n in order(man):
        src = fixed / sid / f"p{k:02d}-c{n:04d}.png"
        if not src.exists() or n >= len(recs) or not recs[n]:
            continue
        foot = Image.open(keep / name / f"c{n:04d}.png").convert("RGBA")
        pl = place.get(n) or placement(frame_info(foot), man["scale"], pw, ph, man.get("margin", MARGIN))
        rgb, a = key_panel(cf.read_rgb(src), placed_alpha(foot, pl, pw, ph) > 127)
        bgra = to_frame(rgb, a, pl, foot.size)
        al = bgra[..., 3]
        ys, xs = np.nonzero(al > 8)
        if not len(xs):
            continue
        bx0, by0 = recs[n]["box"][:2]
        X0, Y0 = bx0 - EDGE, by0 - EDGE
        cx0, cy0 = max(xs.min() - 1, -X0, 0), max(ys.min() - 1, -Y0, 0)
        cx1, cy1 = min(xs.max() + 2, W - X0, al.shape[1]), min(ys.max() + 2, H - Y0, al.shape[0])
        crop = bgra[cy0:cy1, cx0:cx1]
        done[n] = crop
        ys2, xs2 = np.nonzero(crop[..., 3] > 127)
        r = recs[n]
        r["box"] = [int(X0 + cx0), int(Y0 + cy0), int(X0 + cx1), int(Y0 + cy1)]
        if len(xs2):
            r["top"], r["bottom"] = int(Y0 + cy0 + ys2.min()), int(Y0 + cy0 + ys2.max())
            r["width"], r["area"] = int(xs2.max() - xs2.min() + 1), int(len(xs2))
    if not done:
        raise ValueError("no fixed frame could be placed")
    first, last = min(done), max(done)
    step = int(man.get("step", 2))
    held = {}
    for n in range(first, min(len(recs), last + step)):
        if n in done or not recs[n]:
            continue
        src = max((q for q in done if q < n), default=None)
        if src is not None:
            held[n] = src
    out_dir = frames_root / name
    for n, crop in done.items():
        cv2.imwrite(str(out_dir / f"c{n:04d}.png"), crop)
    for n, src in held.items():
        shutil.copyfile(out_dir / f"c{src:04d}.png", out_dir / f"c{n:04d}.png")
        recs[n] = {
            **{a: b for a, b in recs[src].items() if a not in ("i", "src")},
            "i": recs[n].get("i", n),
            "src": recs[n].get("src", n),
        }
    new = dict(base)
    new["frames"] = recs
    try:
        rel = run.relative_to(frames_root.parent).as_posix()
    except ValueError:
        rel = str(run)
    new["redraw"] = dict(
        run=rel,
        applied=time.strftime("%Y-%m-%d %H:%M"),
        redrawn=len(done),
        held=len(held),
        step=step,
        range=[first, min(len(recs), last + step) - 1],
    )
    (frames_root / f"{name}.json").write_text(json.dumps(new), encoding="utf-8")
    log(
        f"{name}: {len(done)} redrawn frames in, {len(held)} frames hold the one before (on twos); footage kept in {keep}"
    )
    return new["redraw"]


def revert(run, frames_root, log=print) -> bool:
    """put the footage frames back"""
    run, frames_root = Path(run), Path(frames_root)
    man = jload(run / "manifest.json")
    name = man.get("frames") or man.get("hero")
    keep = run / "footage"
    meta = jload(frames_root / f"{name}.json", {}) or {}
    if not meta.get("redraw"):
        log(f"{name}: no redraw is applied")
        return False
    if not (keep / f"{name}.json").exists():
        raise ValueError(f"the footage frames are not in {keep}: they cannot be put back from here")
    for p in (frames_root / name).glob("c[0-9][0-9][0-9][0-9].png"):
        p.unlink()
    for p in (keep / name).iterdir():
        shutil.copyfile(p, frames_root / name / p.name)
    shutil.copyfile(keep / f"{name}.json", frames_root / f"{name}.json")
    log(f"{name}: footage frames back")
    return True


def state(run) -> dict:
    """where a run stands: planned / painted (n of m) / fixed / applied"""
    run = Path(run)
    man = jload(run / "manifest.json")
    if not man:
        return dict(run=str(run), state="none")
    sids = [f"s{s['id']:02d}" for s in man["sessions"]]
    painted = [s for s in sids if (run / f"{s}-out.png").exists()]
    rep = run / "fixed" / "report.json"
    newest = max([(run / f"{s}-out.png").stat().st_mtime for s in painted] or [0])
    fixed = (
        rep.exists()
        and rep.stat().st_mtime >= newest - 1
        and set((jload(rep) or {}).get("painted", [])) == set(painted)
    )
    return dict(
        run=str(run),
        clip=man.get("frames") or man.get("hero"),
        character=man.get("character") or man.get("hero") or "",
        sessions=len(sids),
        painted=len(painted),
        missing=[s for s in sids if s not in painted],
        fixed=bool(fixed),
        state="fixed"
        if fixed and len(painted) == len(sids)
        else ("painted" if len(painted) == len(sids) else ("painting" if painted else "planned")),
    )
