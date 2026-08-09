#!/usr/bin/env python3
"""Fine-tune a YOLO model on custom, game-specific annotated data.

This is infrastructure for a step GameVision deliberately does NOT take for
you: generic COCO-pretrained YOLO weights (yolov8n.pt, etc.) recognize
COCO's 80 everyday-object classes (person, car, sports ball, ...), not
game-specific concepts like "enemy", "powerup", or "projectile". Reliable
game-specific detection requires:

  1. Collecting representative gameplay footage (your own recordings,
     never scraped/copyrighted footage without a license).
  2. Annotating a few hundred to a few thousand frames with bounding boxes
     for your game_config.yaml classes (tools: CVAT, Label Studio, Roboflow).
  3. Exporting the annotations in YOLO format under a directory matching
     training/dataset.yaml (images/train, images/val, labels/train, labels/val).
  4. Running this script to fine-tune a pretrained YOLO checkpoint on that
     data.

Usage:
    python training/train.py \\
        --data training/dataset.yaml \\
        --model yolov8n.pt \\
        --epochs 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Path to a dataset.yaml (Ultralytics format).")
    parser.add_argument("--model", default="yolov8n.pt", help="Base checkpoint to fine-tune from.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--project", default="training/runs", help="Directory to write training runs into.")
    parser.add_argument("--name", default="gamevision_custom")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"ERROR: dataset config not found: {args.data}", file=sys.stderr)
        print(
            "Have you created an annotated dataset yet? See training/README.md -- "
            "this script cannot fabricate labeled game-object data.",
            file=sys.stderr,
        )
        return 2

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "ERROR: 'ultralytics' is not installed. Run `pip install ultralytics` "
            "(and a matching torch build) before training.",
            file=sys.stderr,
        )
        return 3

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from gamevision.utils.device import resolve_device  # noqa: E402

    device = resolve_device(args.device)
    print(f"Training on device: {device}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
    )
    print(f"Training complete. Weights saved under {args.project}/{args.name}/weights/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
