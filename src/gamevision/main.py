"""GameVision command-line interface.

Usage:
    python -m gamevision process --input video.mp4 --output out.mp4 --config configs/game_config.yaml
    python -m gamevision benchmark --input video.mp4
    python -m gamevision validate --config configs/game_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analytics.event_metrics import export_events_csv, export_events_json, render_timeline_text
from .analytics.metrics import evaluate_against_ground_truth
from .detection.base import Detector
from .detection.mock_detector import MockDetector
from .detection.yolo_detector import ModelLoadError, YOLODetector
from .pipeline.processor import (
    OutputWriterError,
    ProcessingOptions,
    VideoProcessor,
    VideoSourceError,
)
from .report.session_report import build_session_report, save_html_report, save_json_report
from .utils.config import ConfigError, GameVisionConfig, load_config
from .utils.logger import configure_logging
from .visualization.heatmap import HeatmapAccumulator

logger = configure_logging()


def _build_detector(config: GameVisionConfig, args: argparse.Namespace) -> Detector:
    confidence = args.confidence if args.confidence is not None else config.detection.confidence_threshold
    device = args.device if args.device else config.detection.device
    class_names = config.enabled_class_names()

    if getattr(args, "mock", False):
        logger.warning("Using MockDetector (--mock): no real detections will be produced.")
        return MockDetector(script={}, class_names=class_names, confidence_threshold=confidence)

    model_path = args.model or config.detection.model_path
    logger.info(f"Loading model: {model_path}")
    try:
        detector = YOLODetector(
            model_path=model_path,
            class_names=class_names,
            confidence_threshold=confidence,
            iou_threshold=config.detection.iou_threshold,
            input_resolution=config.detection.input_resolution,
            device=device,
        )
    except ModelLoadError as exc:
        logger.error(str(exc))
        raise
    return detector


def _add_common_process_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="Path to input video file (or webcam index).")
    parser.add_argument("--config", default="configs/game_config.yaml", help="Path to game_config.yaml.")
    parser.add_argument("--model", default=None, help="Override model_path from config.")
    parser.add_argument("--confidence", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "mps"], help="Compute device.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N processed frames.")
    parser.add_argument("--skip-frames", type=int, default=0, help="Process every (N+1)-th frame.")
    parser.add_argument("--mock", action="store_true", help="Use MockDetector instead of a real model (testing).")


def cmd_process(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error(f"Configuration error: {exc}")
        return 2

    try:
        detector = _build_detector(config, args)
    except ModelLoadError:
        return 3

    options = ProcessingOptions(
        input_path=args.input,
        output_path=args.output,
        display=args.display,
        debug=args.debug,
        skip_frames=args.skip_frames,
        max_frames=args.max_frames,
    )

    processor = VideoProcessor(config=config, detector=detector, options=options)

    try:
        result = processor.process()
    except VideoSourceError as exc:
        logger.error(str(exc))
        return 4
    except OutputWriterError as exc:
        logger.error(str(exc))
        return 5

    output_dir = Path(args.output).parent if args.output else Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.save_json:
        events_path = output_dir / "events.json"
        export_events_json(result.events, events_path)
        logger.info(f"Saved event log: {events_path}")

    if args.save_csv:
        events_path = output_dir / "events.csv"
        export_events_csv(result.events, events_path)
        logger.info(f"Saved event log: {events_path}")

    if args.save_report:
        report = build_session_report(
            video_info=result.video_info,
            performance=result.performance.__dict__,
            detections=result.analytics,
            tracking=result.analytics,
            events=result.events,
            game_state={"final_state": result.final_state.value},
        )
        save_json_report(report, output_dir / "session_report.json")
        save_html_report(report, result.events, output_dir / "session_report.html")
        logger.info(f"Saved session report: {output_dir / 'session_report.json'} / .html")

    if args.save_heatmap and processor.heatmap is not None:
        heatmap_path = output_dir / "player_heatmap.png"
        processor.heatmap.save_png(heatmap_path)
        logger.info(f"Saved heatmap ({processor.heatmap.sample_count} samples): {heatmap_path}")

    print("\n" + render_timeline_text(result.events) + "\n" if result.events else "\n(No events detected.)\n")
    print(f"Final game state: {result.final_state.value}")
    print(f"Effective FPS: {result.performance.effective_fps}")
    if args.output:
        print(f"Output video: {args.output}")

    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error(f"Configuration error: {exc}")
        return 2

    try:
        detector = _build_detector(config, args)
    except ModelLoadError:
        return 3

    options = ProcessingOptions(
        input_path=args.input,
        output_path=None,
        display=False,
        debug=False,
        skip_frames=args.skip_frames,
        max_frames=args.max_frames,
    )
    processor = VideoProcessor(config=config, detector=detector, options=options)

    try:
        result = processor.process()
    except VideoSourceError as exc:
        logger.error(str(exc))
        return 4

    from .utils.device import resolve_device

    device_label = getattr(detector, "device", args.device or config.detection.device)

    print("=" * 40)
    print("GameVision Benchmark")
    print("=" * 40)
    print(f"Video FPS:          {result.video_info['video_fps']}")
    print(f"Resolution:         {result.video_info['width']}x{result.video_info['height']}")
    print(f"Frames:             {result.video_info['processed_frames']}")
    print()
    print("Detection:")
    print(f"Average inference: {result.performance.avg_stage_ms.get('inference', 0.0):.1f} ms")
    print()
    print("Pipeline:")
    print(f"Average processing: {result.performance.avg_total_frame_ms:.1f} ms")
    print()
    print(f"Effective FPS:     {result.performance.effective_fps}")
    print()
    print("Device:")
    print(f"{device_label}")
    print("=" * 40)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        logger.error(f"Configuration error: {exc}")
        return 2

    print(f"Config OK: {args.config}")
    print(f"Game: {config.game_name}")
    print(f"Enabled classes: {', '.join(config.enabled_class_names())}")
    print(f"Detection: conf={config.detection.confidence_threshold} iou={config.detection.iou_threshold}")
    print(f"Tracking: max_age={config.tracking.max_age} min_hits={config.tracking.min_hits}")
    print(f"Regions defined: {len(config.regions)}")

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            logger.error(f"Input video not found: {args.input}")
            return 4
        print(f"Input video found: {args.input}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gamevision",
        description="GameVision: real-time gameplay object detection, tracking & event analytics.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    process_parser = subparsers.add_parser("process", help="Process a gameplay video end-to-end.")
    _add_common_process_args(process_parser)
    process_parser.add_argument("--output", default=None, help="Path to write the processed output video.")
    process_parser.add_argument("--display", action="store_true", help="Show a live preview window.")
    process_parser.add_argument("--debug", action="store_true", help="Enable debug overlays (raw detections, velocity vectors).")
    process_parser.add_argument("--save-json", action="store_true", help="Export outputs/events.json.")
    process_parser.add_argument("--save-csv", action="store_true", help="Export outputs/events.csv.")
    process_parser.add_argument("--save-report", action="store_true", help="Export session_report.json/.html.")
    process_parser.add_argument("--save-heatmap", action="store_true", help="Export player_heatmap.png.")
    process_parser.set_defaults(func=cmd_process)

    benchmark_parser = subparsers.add_parser("benchmark", help="Measure real pipeline performance.")
    _add_common_process_args(benchmark_parser)
    benchmark_parser.set_defaults(func=cmd_benchmark)

    validate_parser = subparsers.add_parser("validate", help="Validate a config file (and optionally an input video).")
    validate_parser.add_argument("--config", default="configs/game_config.yaml")
    validate_parser.add_argument("--input", default=None)
    validate_parser.set_defaults(func=cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level safety net with a clear message
        logger.error(f"Unhandled error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
