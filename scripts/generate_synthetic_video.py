#!/usr/bin/env python3
"""Generate a small synthetic "gameplay" video for demos and reproducible tests.

This does NOT download or use any copyrighted gameplay footage. It draws
simple moving colored rectangles that stand in for a player and an enemy,
which is enough to exercise the full detection->tracking->events pipeline
with the bundled MockDetector (see scripts/run_demo.py). It does NOT look
like a real game, and running the real YOLODetector against it will not
produce meaningful gameplay-class detections -- see README "Demo Data" and
"Limitations" sections for how to supply real footage.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def generate(
    output_path: str,
    width: int = 320,
    height: int = 240,
    fps: int = 30,
    num_frames: int = 150,
) -> dict[int, list[tuple[str, float, tuple[int, int, int, int]]]]:
    """Write a synthetic video and return the ground-truth detection script
    that exactly matches it (usable directly with MockDetector)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    script: dict[int, list[tuple[str, float, tuple[int, int, int, int]]]] = {}

    for i in range(num_frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)

        # "Player": moves left -> right across the whole clip.
        px = 20 + int(i * (width - 60) / num_frames)
        player_box = (px, height // 2 - 10, px + 20, height // 2 + 10)
        cv2.rectangle(frame, player_box[:2], player_box[2:], (0, 255, 0), -1)

        entries = [("player", 0.95, player_box)]

        # "Enemy": present for the first 2/3 of the clip, moving toward the player.
        if i < int(num_frames * 0.66):
            ex = width - 40 - int(i * (width - 60) / num_frames)
            enemy_box = (ex, height // 2 - 10, ex + 20, height // 2 + 10)
            cv2.rectangle(frame, enemy_box[:2], enemy_box[2:], (0, 0, 255), -1)
            entries.append(("enemy", 0.90, enemy_box))

        # "Powerup": appears briefly in the middle of the clip.
        if int(num_frames * 0.4) <= i < int(num_frames * 0.5):
            powerup_box = (width // 2 - 8, 20, width // 2 + 8, 36)
            cv2.rectangle(frame, powerup_box[:2], powerup_box[2:], (255, 0, 255), -1)
            entries.append(("powerup", 0.85, powerup_box))

        script[i] = entries
        writer.write(frame)

    writer.release()
    return script


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/sample/synthetic_demo.mp4")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=150)
    args = parser.parse_args()

    generate(args.output, args.width, args.height, args.fps, args.frames)
    print(f"Wrote synthetic demo video: {args.output}")


if __name__ == "__main__":
    main()
