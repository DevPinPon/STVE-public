"""2-D body keypoints (COCO-17) with the locally stored ViTPose-Base model."""

from __future__ import annotations

import numpy as np
import torch

from .common import MODELS

COCO = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
INDEX = {name: i for i, name in enumerate(COCO)}

FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def subject_box(alpha, pad=0.04):
    ys, xs = np.nonzero(alpha > 127)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    p = pad * max(x1 - x0, y1 - y0)
    x0, y0 = max(0, x0 - p), max(0, y0 - p)
    x1, y1 = min(alpha.shape[1], x1 + p), min(alpha.shape[0], y1 + p)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


class PoseModel:
    def __init__(self, device="cuda"):
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        path = MODELS / "vitpose-base-simple"
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"ViTPose weights missing at {path}")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = VitPoseForPoseEstimation.from_pretrained(path).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, frames, alphas, batch=16, composite=None):
        """Keypoints [N,17,3] (x, y, confidence) in frame pixels. The subject is
        composited over a neutral grey so backdrop clutter cannot attract joints."""
        out = np.zeros((len(frames), 17, 3), np.float32)
        for start in range(0, len(frames), batch):
            images, boxes, rows = [], [], []
            for i in range(start, min(start + batch, len(frames))):
                box = subject_box(alphas[i])
                if box is None:
                    continue
                a = alphas[i][..., None].astype(np.float32) / 255
                grey = np.array(composite or (128, 128, 128), np.float32)
                images.append((frames[i] * a + grey * (1 - a)).astype(np.uint8))
                boxes.append([box])
                rows.append(i)
            if not rows:
                continue
            inputs = self.processor(images, boxes=boxes, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            results = self.processor.post_process_pose_estimation(outputs, boxes=boxes)
            for i, result in zip(rows, results):
                person = result[0]
                out[i, :, :2] = person["keypoints"].cpu().numpy()
                out[i, :, 2] = person["scores"].cpu().numpy()
        return out
