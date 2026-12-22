"""Offline workflow checks using synthetic geometry, with no design assets or model downloads."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import cv2
import numpy as np

from forge import flatclip, redraw
from stve import sprite_stages, video3d
from stve.__main__ import init


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "project"
        self.image = Path(temp.name) / "input.png"
        self.frame = np.full((240, 320, 3), 216, np.uint8)
        self.frame[30:210, 120:200] = (120, 90, 25)
        self.frame[50:140, 143:156] = (65, 185, 80)
        cv2.imwrite(str(self.image), self.frame)

    def video(self, filename):
        path = self.root / "clips" / filename
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 240))
        self.assertTrue(writer.isOpened())
        for i in range(96):
            frame = self.frame.copy()
            frame[140:180, 155 : 185 + i % 20] = (15, 45, 185)
            writer.write(frame)
        writer.release()
        return path

    def test_pack_and_redraw(self):
        init("2d", self.root, self.image, "sample")
        key = "01-sample"
        clip = self.video("main-" + key + ".mp4")
        frames = self.root / "frames"

        def pose(images, masks):
            points = np.zeros((len(images), 17, 3))
            points[:, :, 0] = 80
            points[:, :, 1] = np.arange(17) * 5 + 15
            points[:, :, 2] = 0.95
            points[:, 0, 0] = 90
            points[41:64, 0, 0] = 70
            return points

        flatclip.extract_clip(clip, key, frames, pose)
        sprite_stages.ranges(self.root, [key], True)
        with self.assertRaises(SystemExit) as result:
            sprite_stages.pack(self.root, [key])
        self.assertEqual(result.exception.code, 0)
        pack = self.root / "game/assets/heroes" / key
        self.assertIn("power", json.loads((pack / "hero.json").read_text())["animations"])
        plan = redraw.plan(frames / key, self.root / "redraw" / key, design=self.image, clip=key)
        self.assertEqual(plan["frames_total"], 48)
        self.assertEqual(plan["sessions"][1]["witness"], 22)
        self.assertEqual(plan["out_fps"], 12)

        run = self.root / "redraw" / key
        original = (frames / key / "c0000.png").read_bytes()
        for grid in run.glob("s*-in.png"):
            shutil.copyfile(grid, grid.with_name(grid.name.replace("-in", "-out")))
        report = redraw.fix(run, self.image)
        self.assertTrue(np.isfinite(report["checks"]["design_first_frame"]["dE"]["fixed"]))
        result = redraw.apply(run, frames)
        self.assertEqual((result["redrawn"], result["held"]), (48, 48))
        self.assertTrue(redraw.revert(run, frames))
        self.assertEqual((frames / key / "c0000.png").read_bytes(), original)

    def test_direction_plan(self):
        init("3d", self.root, self.image, "sample")
        result = video3d.plan(self.root)
        self.assertEqual(result["clips_to_make"][0]["name"], "turntable")
        self.assertEqual(len(result["filmed"]) + len(result["mirror"]), 8)
        self.video("turntable.mp4")
        video3d.sheet(self.root, turntable=True)
        self.assertTrue((self.root / ".stve/sheets/turntable.jpg").exists())
        config = self.root / ".stve/project.json"
        data = json.loads(config.read_text())
        data["turntable_frames"] = dict(zip(data["filmed"], range(0, 60, 12)))
        config.write_text(json.dumps(data))
        video3d.frames_from_turntable(self.root)
        self.assertEqual(len(list((self.root / "staged").glob("dir-*.png"))), 5)
        self.assertEqual(len(video3d.plan(self.root)["clips_to_make"]), 10)
