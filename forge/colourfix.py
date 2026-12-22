"""Colourfix"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

K, SIGMA, NULL_DE = 32, 9.0, 24.0
MIN_PAIRS, MAX_MAD, N0 = 25, 9.0, 15.0
SMALL_PAIRS, SMALL_MAD, MIN_PANELS = 6, 5.0, 3
NEAR_DE, AGREE_DE = 12.0, 8.0
LOCAL_TAU, LOCAL_RAD, LOCAL_SS, LOCAL_SR, LOCAL_C0 = 15.0, 12, 6.0, 8.0, 5.0


def lab(u8):
    return cv2.cvtColor(np.asarray(u8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def to_rgb(l):
    return (np.clip(cv2.cvtColor(np.asarray(l, np.float32), cv2.COLOR_LAB2RGB), 0, 1) * 255 + 0.5).astype(
        np.uint8
    )


def hexs(l):
    r, g, b = to_rgb(np.asarray(l, np.float32).reshape(1, 1, 3))[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def bg_of(a):
    """the flat background: median of a ring 6-14 px inside the border"""
    ring = np.concatenate(
        [
            a[6:14, 6:-6].reshape(-1, 3),
            a[-14:-6, 6:-6].reshape(-1, 3),
            a[6:-6, 6:14].reshape(-1, 3),
            a[6:-6, -14:-6].reshape(-1, 3),
        ]
    )
    return np.median(ring, axis=0)


def fg_mask(l, bg=None, thr=8):
    bg = bg_of(l) if bg is None else bg
    m = (np.linalg.norm(l - bg, axis=2) > thr).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)


def erode(m, r):
    return cv2.erode(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def local_std(l, k):
    mu = cv2.blur(l, (k, k))
    mu2 = cv2.blur(l * l, (k, k))
    return np.sqrt(np.maximum(mu2 - mu * mu, 0).sum(axis=2))


def field(cents, shifts, sigma=SIGMA, null_de=NULL_DE):
    """A shift field over colour space: Gaussian-RBF blend of the given colours' shifts plus a zero-shift null anchor
    (colours far from every given colour do not move)."""
    cents = np.asarray(cents, np.float32).reshape(-1, 3)
    shifts = np.asarray(shifts, np.float32).reshape(-1, 3)

    def apply(l):
        flat = l.reshape(-1, 3)
        if not len(cents):
            return l.copy()
        d2 = ((flat[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        d2 = np.concatenate([d2, np.full((len(flat), 1), null_de * null_de, np.float32)], axis=1)
        w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * sigma * sigma))
        w /= w.sum(axis=1, keepdims=True)
        return (flat + w[:, :-1] @ shifts).reshape(l.shape)

    return apply


def _kmeans(sub, k, seed):
    from sklearn.cluster import MiniBatchKMeans

    return MiniBatchKMeans(k, random_state=seed, n_init=3, batch_size=8192).fit(sub)


def paint_table(src, dst, k, seed=0):
    """cluster src colours; per cluster the median dst colour, its MAD and the count"""
    sub = src[np.random.default_rng(seed).choice(len(src), min(len(src), 150000), replace=False)]
    km = _kmeans(sub, k, seed)
    lab_of = km.predict(src)
    rows = []
    for c in range(k):
        f = dst[lab_of == c]
        n = len(f)
        tgt = np.median(f, axis=0) if n else km.cluster_centers_[c]
        mad = float(np.median(np.linalg.norm(f - tgt, axis=1))) if n else 99.0
        rows.append(
            dict(
                c=km.cluster_centers_[c].astype(np.float32), t=np.asarray(tgt, np.float32), n=int(n), mad=mad
            )
        )
    return km, rows


def _bbox(m):
    ys, xs = np.where(m)
    return xs.min(), ys.min(), xs.max(), ys.max()


def calibrate(F0u8, Mu8, log=print) -> dict:
    """Register the master (design image) onto the clip's first footage frame and learn footage -> master colours.

    Returns {fn (the hop-2 colour map on Lab arrays), rows, scale, ncc, soften, design (the registered master, RGB
    u8, panel size), overlay (footage | design | half and half)}."""
    F0, M = lab(F0u8), lab(Mu8)
    mF0, mM = fg_mask(F0), fg_mask(M)
    fx0, fy0, fx1, fy1 = _bbox(mF0)
    mx0, my0, mx1, my1 = _bbox(mM)
    sc = (fy1 - fy0) / (my1 - my0)
    H, W = F0.shape[:2]
    small = cv2.resize(
        Mu8, (round(Mu8.shape[1] * sc), round(Mu8.shape[0] * sc)), interpolation=cv2.INTER_AREA
    )
    g_f = cv2.cvtColor(F0u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g_s = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    best = None

    for ds in np.linspace(0.96, 1.04, 9):
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                Aff = np.array(
                    [
                        [ds, 0, (fx0 + fx1) / 2 + dx - ds * (mx0 + mx1) / 2 * sc],
                        [0, ds, fy1 + dy - ds * my1 * sc],
                    ],
                    np.float32,
                )
                gw = cv2.warpAffine(g_s, Aff, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                a, b = gw[mF0] - gw[mF0].mean(), g_f[mF0] - g_f[mF0].mean()
                ncc = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
                if best is None or ncc > best[0]:
                    best = (ncc, Aff)
    ncc, Aff = best
    Mw_u8 = cv2.warpAffine(small, Aff, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    log(f"master -> first frame: scale {sc * Aff[0, 0]:.4f}, NCC {ncc:.3f}")
    Mw = lab(Mw_u8)
    calib = None
    for sb in (0.0, 0.6, 1.0, 1.4, 1.9):
        Mb = Mw if sb == 0 else cv2.GaussianBlur(Mw, (0, 0), sb)
        ok = erode(mF0, 2) & erode(fg_mask(Mb), 2)
        r = float(np.median(np.linalg.norm(F0[ok] - Mb[ok], axis=1)))
        log(f"   master softened {sb:.1f} px: median dE to the first frame {r:.2f}")
        if calib is None or r < calib[0]:
            calib = (r, sb, Mb, ok)
    _, sb, Mb, okc = calib
    okc = okc & (local_std(F0, 5) < 7.0)
    _km0, rows0 = paint_table(F0[okc], Mb[okc], 24, seed=1)
    for r in rows0:
        r["used"] = r["n"] >= 30 and r["mad"] <= 8.0
    good0 = [r for r in rows0 if r["used"]]
    fn = field([r["c"] for r in good0], [r["t"] - r["c"] for r in good0])
    log(f"hop 2 (footage -> master): {len(good0)}/24 footage paints supported, softening {sb} px")
    ov = np.concatenate([F0u8, Mw_u8, (0.5 * F0u8 + 0.5 * Mw_u8).astype(np.uint8)], axis=1)
    return dict(fn=fn, rows=rows0, scale=float(sc * Aff[0, 0]), ncc=ncc, soften=sb, design=Mw_u8, overlay=ov)


def measure_session(pairs, hop2, k=K) -> dict:
    """pairs: [(R lab, F lab)] of one session's panels (redraw registered, footage). Returns the session's paints."""
    pr, pf, pidx, allR, bgs = [], [], [], [], []
    for i, (R, F) in enumerate(pairs):
        mR, mF = fg_mask(R), fg_mask(F)
        ok = erode(mR, 2) & erode(mF, 3) & (local_std(R, 5) < 6.0) & (local_std(F, 7) < 8.0)
        pr.append(R[ok])
        pf.append(F[ok])
        pidx.append(np.full(int(ok.sum()), i))
        allR.append(R[mR])
        bgs.append(bg_of(R))
    pr, pf, pidx, allR = np.concatenate(pr), np.concatenate(pf), np.concatenate(pidx), np.concatenate(allR)
    sub = allR[np.random.default_rng(0).choice(len(allR), min(len(allR), 150000), replace=False)]
    km = _kmeans(sub, k, 0)
    lab_of = km.predict(pr) if len(pr) else np.zeros(0, int)
    rows = []
    for c in range(k):
        sel = lab_of == c
        f = pf[sel]
        n = len(f)
        cen = km.cluster_centers_[c].astype(np.float32)
        panels = int(len(np.unique(pidx[sel])))
        if n:
            ft = np.median(f, axis=0).astype(np.float32)
            mad = float(np.median(np.linalg.norm(f - ft, axis=1)))
            tgt = hop2(ft.reshape(1, 1, 3)).reshape(3).astype(np.float32)
        else:
            ft, mad, tgt = cen, 99.0, cen
        big = n >= MIN_PAIRS and mad <= MAX_MAD
        small = n >= SMALL_PAIRS and panels >= MIN_PANELS and mad <= SMALL_MAD
        good = big or small
        conf = max(n / (n + N0), 1.0 - 1.0 / panels) if good else 0.0
        rows.append(
            dict(
                cen=cen,
                ft=ft,
                tgt=tgt,
                n=int(n),
                panels=panels,
                mad=mad,
                good=good,
                conf=conf,
                how="pairs" if big else ("panels" if small else "-"),
            )
        )
    return dict(rows=rows, pairs=len(pr), bg=np.median(np.stack(bgs), axis=0).astype(np.float32))


def corroborate(sess: dict) -> None:
    """A weak paint is trusted when other sessions say the same about the same colour."""
    for sid, S in sess.items():
        for r in S["rows"]:
            if r["good"] or r["n"] < 1 or r["mad"] > SMALL_MAD:
                continue
            others = [
                (o, q)
                for o, T in sess.items()
                if o != sid
                for q in T["rows"]
                if q["good"] and q["how"] != "sessions" and np.linalg.norm(q["cen"] - r["cen"]) <= NEAR_DE
            ]
            if len({o for o, _ in others}) < 2:
                continue
            w = np.array(
                [
                    q["n"] * q["conf"] * np.exp(-float(np.sum((q["cen"] - r["cen"]) ** 2)) / 72.0)
                    for _, q in others
                ]
            )
            To = (np.stack([q["tgt"] for _, q in others]) * w[:, None]).sum(axis=0) / w.sum()
            if np.linalg.norm(To - r["tgt"]) <= AGREE_DE:
                r.update(good=True, conf=0.8, how="sessions", tgt=(0.5 * (r["tgt"] + To)).astype(np.float32))


def session_field(S: dict):
    """The session's colour map: supported paints move (scaled by their confidence); unsupported paints and the
    background are zero-shift anchors, so a supported neighbour in colour space does not drag them along."""
    rows = S["rows"]
    cents = [r["cen"] for r in rows] + [S["bg"]]
    shifts = [r["conf"] * (r["tgt"] - r["cen"]) if r["good"] else np.zeros(3, np.float32) for r in rows] + [
        np.zeros(3, np.float32)
    ]
    return field(cents, shifts)


def local_refine(R1, F, hop2, tau=LOCAL_TAU):
    """Nudge each pixel toward the footage's colour at the same spot, in design colours (see the module notes)."""
    D = hop2(F) - R1
    mR, mF = fg_mask(R1), fg_mask(F)
    ok = erode(mR, 1) & erode(mF, 2) & (local_std(F, 5) < 6.0) & (local_std(R1, 5) < 8.0)
    m2 = (D * D).sum(axis=2)
    W = (ok & (m2 < (2 * tau) ** 2)) * np.exp(-m2 / (2 * tau * tau))
    H, Wd = W.shape
    p = LOCAL_RAD
    Rp = np.pad(R1, ((p, p), (p, p), (0, 0)), mode="edge")
    WDp = np.pad((W[..., None] * D).astype(np.float32), ((p, p), (p, p), (0, 0)))
    Wp = np.pad(W.astype(np.float32), p)
    num = np.zeros_like(D)
    den = np.zeros(W.shape, np.float32)
    for dy in range(-p, p + 1, 2):
        for dx in range(-p, p + 1, 2):
            ws = np.exp(-(dx * dx + dy * dy) / (2 * LOCAL_SS**2))
            Rs = Rp[p + dy : p + dy + H, p + dx : p + dx + Wd]
            wr = (ws * np.exp(-((Rs - R1) ** 2).sum(axis=2) / (2 * LOCAL_SR**2))).astype(np.float32)
            num += wr[..., None] * WDp[p + dy : p + dy + H, p + dx : p + dx + Wd]
            den += wr * Wp[p + dy : p + dy + H, p + dx : p + dx + Wd]
    corr = num / np.maximum(den, 1e-6)[..., None] * (den / (den + LOCAL_C0))[..., None]
    return R1 + corr * mR[..., None]


def sessions_of(man: dict) -> list:
    """[(sid, session)] in order"""
    return [(f"s{s['id']:02d}", s) for s in man["sessions"]]


def panel_names(run: Path, sid: str) -> list:
    d = Path(run) / sid / "outal"
    return sorted(p.name for p in d.glob("*.png")) if d.is_dir() else []


def first_frame(run: Path, man: dict) -> Path:
    """the footage panel of the clip's first planned frame (session 1, first cell)"""
    sid, s = sessions_of(man)[0]
    return next(
        p
        for p in sorted((Path(run) / sid / "in").glob("*.png"))
        if p.name.endswith(f"-c{s['cells'][0]:04d}.png")
    )


def fix_run(run, master, out, k=K, local=LOCAL_TAU, only=None, log=print) -> dict:
    """Colour-fix every registered session of a run: out/sNN/pNN-cXXXX.png, out/colour-fix.json,
    out/calibration-first-frame.png. Returns the report."""
    run, out = Path(run), Path(out)
    t0 = time.time()
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cal = calibrate(read_rgb(first_frame(run, man)), read_rgb(master), log)
    hop2 = cal["fn"]
    Image.fromarray(cal["overlay"]).save(out / "calibration-first-frame.png")
    report = dict(
        master=str(master),
        k=k,
        local=local,
        calibration=dict(scale=round(cal["scale"], 4), ncc=round(cal["ncc"], 3), soften=cal["soften"]),
        hop2=[
            dict(
                footage=hexs(r["c"]),
                master=hexs(r["t"]),
                n=r["n"],
                mad=round(r["mad"], 1),
                used=bool(r["used"]),
            )
            for r in cal["rows"]
        ],
        sessions={},
    )
    sess = {}
    for sid, _s in sessions_of(man):
        if only and sid not in only:
            continue
        names = panel_names(run, sid)
        if not names:
            log(f"{sid}: no registered panels (sNN/outal): left out")
            continue
        pairs = [(lab(read_rgb(run / sid / "outal" / n)), lab(read_rgb(run / sid / "in" / n))) for n in names]
        S = measure_session(pairs, hop2, k)
        S["names"] = names
        sess[sid] = S
    corroborate(sess)
    for sid, S in sess.items():
        fix = session_field(S)
        od = out / sid
        od.mkdir(parents=True, exist_ok=True)
        for n in S["names"]:
            R1 = fix(lab(read_rgb(run / sid / "outal" / n)))
            if local > 0:
                R1 = local_refine(R1, lab(read_rgb(run / sid / "in" / n)), hop2, local)
            Image.fromarray(to_rgb(R1)).save(od / n)
        rows = [
            dict(
                paint=hexs(r["cen"]),
                footage=hexs(r["ft"]),
                master=hexs(r["tgt"]),
                n=r["n"],
                panels=r["panels"],
                mad=round(r["mad"], 1),
                shift=round(float(np.linalg.norm(r["tgt"] - r["cen"])), 1),
                conf=round(r["conf"], 2),
                used=bool(r["good"]),
                how=r["how"],
            )
            for r in S["rows"]
        ]
        report["sessions"][sid] = rows
        log(
            f"{sid}: {S['pairs']} pairs, {sum(r['used'] for r in rows)}/{k} paints supported "
            f"({sum(r['how'] == 'panels' for r in rows)} small paints by panels, {sum(r['how'] == 'sessions' for r in rows)} by other sessions)"
        )
    report["seconds"] = round(time.time() - t0, 1)
    (out / "colour-fix.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
