"""Create a local project from a full-body design on a flat background."""

import argparse
import re
from pathlib import Path

import cv2

from forge.common import write_json
from forge.heroimg import matte_flat, stage_frame


def init(kind, target, image, name):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("Use lowercase letters, digits and underscores for the name")
    source = cv2.imread(str(image))
    if source is None:
        raise ValueError(f"Cannot read design image {image}")
    cutout = matte_flat(source)
    start, _ = stage_frame(cutout, center_x=0.5 if kind == "3d" else 0.42)
    target.mkdir(parents=True, exist_ok=False)
    for folder in ("heroes", "clips", "staged", "frames", ".stve", "_gen"):
        (target / folder).mkdir()
    key = "01-" + name
    config = {"name": name, "character": key}
    if kind == "2d":
        config.update(kind="sprite", clip_prefix="main-")
        write_json(target / "heroes.json", {"heroes": [{"id": 1, "name": name}]})
        filename = key + "-start.png"
    else:
        config.update(
            kind="video3d",
            height_m=1.7,
            target_height=568,
            extract_scale=1.0,
            filmed=["s", "sw", "w", "nw", "n"],
            mirror={"se": "sw", "e": "w", "ne": "nw"},
            turntable_frames={},
        )
        filename = "turntable-start.png"
    for dest, picture in [
        (target / "heroes" / (key + ".png"), source),
        (target / "staged" / (key + "-cutout.png"), cutout),
        (target / "staged" / filename, start),
    ]:
        if not cv2.imwrite(str(dest), picture):
            raise OSError(dest)
    write_json(target / ".stve" / "project.json", config)
    return target / "staged" / filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["2d", "3d"])
    parser.add_argument("project", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--name", default="sample")
    args = parser.parse_args()
    try:
        print(init(args.kind, args.project, args.image, args.name))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
