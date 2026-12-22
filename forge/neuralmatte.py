"""Neuralmatte"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from .common import MODELS, write_json
from .defringe import clip_bg, drop_wisps
from .sidesprites import load_frames

MODEL = MODELS / "BiRefNet_dynamic"
MODULES = MODELS / ".modules"


class Segmenter:
    def __init__(self, size=1024):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_MODULES_CACHE"] = str(MODULES)
        import torch
        from transformers import AutoModelForImageSegmentation

        self.torch = torch
        self.size = size

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = (
            AutoModelForImageSegmentation.from_pretrained(
                str(MODEL),
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=self.dtype,
                use_safetensors=True,
            )
            .eval()
            .to(self.device)
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.dtype)[
            None, :, None, None
        ]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.dtype)[
            None, :, None, None
        ]

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Foreground probability [h, w] float32 for an RGB uint8 image."""
        torch = self.torch
        h, w = rgb.shape[:2]
        s = self.size / max(w, h)
        wh = tuple(max(256, int(round(n * s / 32)) * 32) for n in (w, h))
        x = cv2.resize(rgb, wh, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        t = (
            torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(self.device, dtype=self.dtype)
            / 255
        )
        with torch.inference_mode():
            p = self.model((t - self.mean) / self.std)[-1].float().sigmoid()
            p = torch.nn.functional.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        return p[0, 0].cpu().numpy()


def refine(src_rgb: np.ndarray, old_alpha: np.ndarray, prob: np.ndarray, bg, band_px=2.0):
    """New straight-alpha RGBA (RGB order) for one crop.
    src_rgb: video pixels (uint8 RGB); old_alpha: colour-matte alpha (uint8); prob: P(fg)."""
    S = src_rgb.astype(np.float32)
    B = np.asarray(bg, np.float32)[::-1]
    fg = prob >= 0.5
    k = np.ones((3, 3), np.uint8)
    core = cv2.erode(fg.astype(np.uint8), k, iterations=int(band_px)).astype(bool)
    near = cv2.dilate(fg.astype(np.uint8), k, iterations=int(band_px)).astype(bool)
    edge = near & ~core
    alpha = np.zeros(prob.shape, np.float32)
    col = S.copy()
    alpha[core] = 1.0

    lo = (np.clip(B - S, 0, None) / np.maximum(B, 1.0)).max(-1)
    hi = (np.clip(S - B, 0, None) / np.maximum(255.0 - B, 1.0)).max(-1)
    sat = S.max(-1) - S.min(-1)
    w = np.clip((sat - 40.0) / 60.0, 0.0, 1.0)
    a_edge = np.clip(np.maximum(lo, w * hi) * 1.08, 0.0, 1.0)
    a_edge = np.where(a_edge < 0.06, 0.0, a_edge)

    a_edge = np.where(fg, np.maximum(a_edge, np.clip((prob - 0.5) * 2.0, 0.0, 1.0)), a_edge)
    alpha[edge] = a_edge[edge]

    d = np.abs(S - B).max(-1)
    luma = S.mean(-1)
    thin = (~near) & (old_alpha > 127) & ((d > 45) | (luma < 0.6 * B.mean())) & (prob < 0.5)
    alpha[thin] = np.maximum(alpha[thin], a_edge[thin])

    mixed = (alpha > 0) & (alpha < 1)
    col[mixed] = np.clip(B + (S[mixed] - B) / np.maximum(alpha[mixed], 0.05)[:, None], 0, 255)
    rgba = np.dstack([np.clip(col, 0, 255), alpha * 255.0]).round().astype(np.uint8)
    return rgba


def rematte_clip(frames_root, name, seg: Segmenter, indices=None, margin=24, log=print):
    """Re-matte frames of one extracted clip in place. indices: frame numbers (default all)."""
    frames_root = Path(frames_root)
    meta = json.loads((frames_root / f"{name}.json").read_text(encoding="utf-8"))
    if meta.get("redraw"):
        log(f"{name}: a redraw is applied ({meta['redraw'].get('run', '')}): not re-matted from the video")
        return 0
    recs = meta["frames"]
    video = meta["clip"]
    bg = clip_bg(video)
    want = sorted(set(range(len(recs)) if indices is None else indices))
    want = [k for k in want if 0 <= k < len(recs) and recs[k]]
    if not want:
        return 0
    frames = load_frames(video, 0, max(want) + 1, scale=meta.get("scale", 0.5))
    H, W = frames.shape[1:3]
    restored = 0
    for k in want:
        r = recs[k]
        x0, y0, x1, y1 = r["box"]
        X0, Y0, X1, Y1 = max(0, x0 - margin), max(0, y0 - margin), min(W, x1 + margin), min(H, y1 + margin)
        src = frames[k, Y0:Y1, X0:X1]
        old = np.zeros(src.shape[:2], np.uint8)
        img = cv2.imread(str(frames_root / name / f"c{k:04d}.png"), cv2.IMREAD_UNCHANGED)
        old[y0 - Y0 : y0 - Y0 + img.shape[0], x0 - X0 : x0 - X0 + img.shape[1]] = img[..., 3]
        prob = seg(src)
        rgba = refine(src, old, prob, bg)
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        bgra = drop_wisps(bgra, bg)
        a = bgra[..., 3]
        restored += int(((a > 127) & (old <= 127)).sum())
        ys, xs = np.nonzero(a > 127)
        if len(xs) == 0:
            continue
        cx0, cx1 = max(0, xs.min() - 3), min(a.shape[1], xs.max() + 4)
        cy0, cy1 = max(0, ys.min() - 3), min(a.shape[0], ys.max() + 4)
        cv2.imwrite(str(frames_root / name / f"c{k:04d}.png"), bgra[cy0:cy1, cx0:cx1])
        r["box"] = [int(X0 + cx0), int(Y0 + cy0), int(X0 + cx1), int(Y0 + cy1)]
        r["top"], r["bottom"] = int(Y0 + ys.min()), int(Y0 + ys.max())
        r["width"], r["area"] = int(xs.max() - xs.min() + 1), int(len(xs))
    meta["neural"] = True
    write_json(frames_root / f"{name}.json", meta)
    log(name, "rematted", len(want), "frames; restored px", restored)
    return len(want)
