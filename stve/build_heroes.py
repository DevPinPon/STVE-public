"""Pack extracted animation ranges into sprite atlases."""

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge.heroclips import segment, specs_for
from forge.moveclips import (
    clip_scale,
    segment_combo,
    segment_heavy,
    segment_jump,
    segment_leap,
    segment_reach,
)
from forge.sidesheets import Anim, build

ROOT = Path.cwd()
FRAMES = ROOT / "frames"
OUT = ROOT / "game" / "assets" / "heroes"
BASE_HEIGHT = 255
LEAP_ZOOM = ROOT / "_gen" / "leap-zoom.json"
LEAP_ZOOM_TOLERANCE = 0.04
AIR_FRAMES = ROOT / "air-frames.json"


def preview(name, pack_dir, dst):
    pack = json.loads((pack_dir / "hero.json").read_text(encoding="utf-8"))
    sheets = {
        s["index"]: cv2.imread(str(pack_dir / s["file"]), cv2.IMREAD_UNCHANGED)
        for s in pack["sheets"]
        if s["kind"] == "body"
    }
    TW, TH = 150, 330
    rows = []
    for anim in (
        "idle",
        "run",
        "jump_rise",
        "jump_fall",
        "land",
        "leap_rise",
        "leap_fall",
        "power",
        "combo1",
        "combo2",
        "combo3",
        "heavy",
    ):
        if anim not in pack["animations"]:
            continue
        a = pack["animations"][anim]
        frames = a["frames"]
        pick = (
            list(range(len(frames)))
            if len(frames) <= 12
            else [int(round(k * (len(frames) - 1) / 11)) for k in range(12)]
        )
        tiles = []
        for f in pick:
            t = np.zeros((TH, TW, 3), np.float32)
            t[:] = (48, 38, 30)
            t[int(TH * 0.9) :] = (30, 26, 24)
            px, py = TW // 2, int(TH * 0.9)
            fr = frames[f]
            x, y, w, h = fr["rect"]
            src = sheets[fr["sheet"]][y : y + h, x : x + w].astype(np.float32)
            X, Y = int(round(px + fr["offset"][0])), int(round(py + fr["offset"][1]))
            y0, x0, y1, x1 = max(0, Y), max(0, X), min(TH, Y + h), min(TW, X + w)
            if y1 > y0 and x1 > x0:
                s = src[y0 - Y : y1 - Y, x0 - X : x1 - X]
                al = s[..., 3:] / 255
                t[y0:y1, x0:x1] = s[..., :3] * al + t[y0:y1, x0:x1] * (1 - al)
            for ev in a.get("events", []):
                if ev["frame"] == f and "hand" in ev:
                    cv2.circle(t, (int(px + ev["hand"][0]), int(py + ev["hand"][1])), 6, (0, 0, 255), 2)
            t = np.clip(t, 0, 255).astype(np.uint8)
            cv2.putText(t, f"{anim} {f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(t)
        tiles += [np.zeros((TH, TW, 3), np.uint8)] * (12 - len(tiles))
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(dst), np.vstack(rows))


def portrait(name, dst, size=160):
    """Square head-and-shoulders portrait from the staged cutout."""
    c = cv2.imread(str(ROOT / "staged" / f"{name}-cutout.png"), cv2.IMREAD_UNCHANGED)
    ys, xs = np.nonzero(c[..., 3] > 40)
    top, bottom = ys.min(), ys.max()
    h = bottom - top
    band = c[top : top + int(0.3 * h)]
    bys, bxs = np.nonzero(band[..., 3] > 40)
    cx = int(np.median(bxs))
    half = int(0.17 * h)
    y0 = max(0, top - int(0.02 * h))
    crop = c[y0 : y0 + 2 * half, max(0, cx - half) : cx + half]
    canvas = np.zeros((2 * half, 2 * half, 4), np.uint8)
    canvas[: crop.shape[0], : crop.shape[1]] = crop
    cv2.imwrite(str(dst), cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA))


def hero_color(name):
    """Signature UI colour: the median of the cutout's most saturated pixels."""
    c = cv2.imread(str(ROOT / "staged" / f"{name}-cutout.png"), cv2.IMREAD_UNCHANGED)
    px = c[c[..., 3] > 200][:, :3]
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    sat = hsv[:, 1].astype(int) * hsv[:, 2].astype(int)
    top = px[sat >= np.percentile(sat, 85)]
    b, g, r = np.median(top, 0).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def feet_x(clip, k=8):
    """Clip x of the feet: alpha centroid of the bottom fifth of the silhouette (below any
    weapon held at arm height), median over the first frames."""
    meta = json.loads((FRAMES / f"{clip}.json").read_text(encoding="utf-8"))
    xs = []
    for r in meta["frames"][:k]:
        if not r:
            continue
        img = cv2.imread(str(FRAMES / clip / f"c{r['i']:04d}.png"), cv2.IMREAD_UNCHANGED)
        a = img[..., 3].astype(np.float32) / 255
        y_lo = r["bottom"] - r["box"][1]
        h = r["bottom"] - r["top"]
        band = a[max(0, int(y_lo - 0.2 * h)) : int(y_lo) + 1]
        cols = band.sum(0)
        if cols.sum() > 0:
            xs.append(r["box"][0] + float((cols * np.arange(len(cols))).sum() / cols.sum()))
    return float(np.median(xs))


def move_specs(name, over):
    """Anims from the hero's move clips (jump-, leap-, combo-, heavy-, reach-NN-name), if present.
    overrides.json may replace any range: {"jump": {"rise": [a, b], ...}, "leap": {"rise": [a, b], ...},
    "combo": {"hits": [[a, b, hit], ...]},
    "heavy": {"range": [a, b], "release": k}, "reach": {"range": [a, b], "release": k}}"""
    specs, info = [], {}
    if (FRAMES / f"jump-{name}.json").exists():
        j = segment_jump(FRAMES, f"jump-{name}", name)
        j.update(over.get("jump", {}))
        air = [tuple(j["airborne"])]
        for an, rng in (("jump_rise", j["rise"]), ("jump_fall", j["fall"]), ("land", j["land"])):
            specs.append(
                Anim(name=an, clip=f"jump-{name}", start=rng[0], end=rng[1], airborne=air, scale=j["scale"])
            )
        info["jump"] = j
    if (FRAMES / f"leap-{name}.json").exists() and "leap" not in over.get("skip", []):
        lp = segment_leap(FRAMES, f"leap-{name}", name)
        lp.update(over.get("leap", {}))
        air = [tuple(lp["airborne"])]

        zoom = None
        zs = json.loads(LEAP_ZOOM.read_text(encoding="utf-8")) if LEAP_ZOOM.exists() else {}
        if f"leap-{name}" in zs:
            z = np.asarray(zs[f"leap-{name}"]["zoom"], float)
            seg = z[lp["rise"][0] : lp["fall"][1] + 1]
            lp["zoom"] = [round(float(seg.min()), 3), round(float(seg.max()), 3)]
            if max(abs(lp["zoom"][0] - 1.0), abs(lp["zoom"][1] - 1.0)) > LEAP_ZOOM_TOLERANCE:
                zoom = z.tolist()
        lp["evened"] = zoom is not None
        for an, rng in (("leap_rise", lp["rise"]), ("leap_fall", lp["fall"])):
            specs.append(
                Anim(
                    name=an,
                    clip=f"leap-{name}",
                    start=rng[0],
                    end=rng[1],
                    airborne=air,
                    scale=lp["scale"],
                    zoom=zoom,
                )
            )
        info["leap"] = lp
    picks = json.loads(AIR_FRAMES.read_text(encoding="utf-8")).get(name) if AIR_FRAMES.exists() else None
    if picks and (FRAMES / f"air-{name}.json").exists():
        aname = f"air-{name}"
        zs = json.loads(LEAP_ZOOM.read_text(encoding="utf-8")) if LEAP_ZOOM.exists() else {}
        zoom = zs[aname]["zoom"] if aname in zs else None
        sc = clip_scale(FRAMES, aname, name)
        span = [
            min(v[0] for k, v in picks.items() if k in ("air", "air_end", "air_k")),
            max(v[1] for k, v in picks.items() if k in ("air", "air_end", "air_k")),
        ]
        for an in ("air", "air_end", "air_k"):
            if an in picks:
                a, b = picks[an]
                specs.append(
                    Anim(
                        name=an,
                        clip=aname,
                        start=a,
                        end=b,
                        airborne=[tuple(span)],
                        scale=sc,
                        zoom=zoom,
                        skip=[tuple(s) for s in picks.get("skip", [])] if an == "air" else [],
                    )
                )
        info["air"] = {
            **picks,
            "scale": sc,
            "zoom": [round(min(zoom[span[0] : span[1] + 1]), 3), round(max(zoom[span[0] : span[1] + 1]), 3)]
            if zoom
            else None,
        }
    if (FRAMES / f"combo-{name}.json").exists():
        c = segment_combo(FRAMES, f"combo-{name}", name)
        c.update(over.get("combo", {}))
        for i, (a, b, hit) in enumerate(c["hits"]):
            specs.append(
                Anim(
                    name=f"combo{i + 1}",
                    clip=f"combo-{name}",
                    start=a,
                    end=b,
                    scale=c["scale"],
                    events=[{"frame": hit, "type": "hit"}],
                    fixed_ground=True,
                )
            )
        info["combo"] = c
    if (FRAMES / f"heavy-{name}.json").exists() and "heavy" not in over.get("skip", []):
        h = segment_heavy(FRAMES, f"heavy-{name}", name)
        h.update(over.get("heavy", {}))
        specs.append(
            Anim(
                name="heavy",
                clip=f"heavy-{name}",
                start=h["range"][0],
                end=h["range"][1],
                scale=h["scale"],
                events=[{"frame": h["release"], "type": "release"}],
                fixed_ground=True,
            )
        )
        info["heavy"] = h
    rv = over.get("reach", {})
    rclip = rv.get("clip", f"reach-{name}")
    if (FRAMES / f"{rclip}.json").exists():
        if "clip" in rv:
            r = {"range": rv["range"], "release": rv["release"], "scale": clip_scale(FRAMES, rclip, name)}
        else:
            r = segment_reach(FRAMES, rclip, name)
            r.update(rv)
        ev = {"frame": r["release"], "type": "release"}
        if "hand" in rv:
            ev["hand_clip"] = rv["hand"]
        specs.append(
            Anim(
                name="power",
                clip=rclip,
                start=r["range"][0],
                end=r["range"][1],
                scale=r["scale"],
                events=[ev],
                fixed_ground=True,
                fixed_x=feet_x(rclip) if "clip" in rv else None,
            )
        )
        info["reach"] = r
    return specs, info


def main(names=None):
    heroes = {
        f"{h['id']:02d}-{h['name'].lower()}": h
        for h in json.loads((ROOT / "heroes.json").read_text(encoding="utf-8"))["heroes"]
    }
    overrides = (
        json.loads((ROOT / "overrides.json").read_text(encoding="utf-8"))
        if (ROOT / "overrides.json").exists()
        else {}
    )
    names = names or sorted(p.stem for p in FRAMES.glob("*.json") if re.fullmatch(r"\d\d-[a-z0-9_]+", p.stem))
    if not names:
        raise SystemExit("No extracted frames to pack")
    roster, segs, moves = [], {}, {}
    for name in names:
        seg = segment(FRAMES, name, log=lambda *a: None)
        seg.update(overrides.get(name, {}))
        segs[name] = seg
        hero = heroes[name]
        target = round(BASE_HEIGHT * hero.get("scale", 1.0))
        meta = json.loads((FRAMES / f"{name}.json").read_text(encoding="utf-8"))
        ref = {"frames": [r for r in meta["frames"][seg["idle"][0] : seg["idle"][1] + 1] if r]}
        specs = [Anim(**s) for s in specs_for(seg, hero, target)]
        extra, minfo = move_specs(name, overrides.get(name, {}))
        if extra:
            have = {sp.name for sp in extra}
            specs = [sp for sp in specs if sp.name not in have] + extra
            moves[name] = minfo
        loop_meta = FRAMES / f"loop-{name}.json"
        if loop_meta.exists():
            lm = json.loads(loop_meta.read_text(encoding="utf-8"))
            specs = [
                Anim(
                    name="idle",
                    clip=f"loop-{name}",
                    start=0,
                    end=len(lm["frames"]) - 1,
                    loop=True,
                    fps=lm["fps"],
                )
            ] + [sp for sp in specs if sp.name != "idle"]
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*.png"):
            old.unlink()

        turns = {name: [int(seg[k]) for k in ("first_left", "final_start") if seg.get(k)]}
        pack = build(
            FRAMES,
            specs,
            out,
            target_height=target,
            log=lambda *a: None,
            ref_meta=ref,
            prefix="hero",
            sheet_height=2048,
            defringe_edges=True,
            sound={"turn_hints": turns},
        )
        preview(name, out, ROOT / "_gen" / f"pack-{name}.jpg")
        portrait(name, out / "portrait.png")
        anims = pack["animations"]
        roster.append(
            {
                "id": name,
                "name": hero["name"],
                "height": target,
                "color": hero_color(name),
                "run_speed": anims.get("run", {}).get("ground_speed"),
                "pack": f"heroes/{name}",
                "melee": "combo1" in anims,
            }
        )
        print(
            name,
            "target",
            target,
            {k: len(v["frames"]) for k, v in anims.items()},
            "run speed",
            anims.get("run", {}).get("ground_speed"),
            "power",
            seg["power"],
            "peak",
            seg["power_peak"],
            "reach",
            seg.get("peak_reach"),
            flush=True,
        )

    def merged(path, new, key=None):
        old = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else ({"heroes": []} if key else {})
        )
        if key:
            keep = [h for h in old.get(key, []) if h["id"] not in {n["id"] for n in new}]
            return {key: sorted(keep + new, key=lambda h: h["id"])}
        old.update(new)
        return old

    (ROOT / "segments.json").write_text(
        json.dumps(merged(ROOT / "segments.json", segs), indent=1), encoding="utf-8"
    )
    (ROOT / "moves.json").write_text(
        json.dumps(merged(ROOT / "moves.json", moves), indent=1), encoding="utf-8"
    )
    (OUT / "roster.json").write_text(
        json.dumps(merged(OUT / "roster.json", roster, "heroes"), indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
