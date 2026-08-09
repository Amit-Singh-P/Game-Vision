#!/usr/bin/env python3
"""Reproducible end-to-end demo: synthetic video -> full GameVision pipeline.

This script exists so anyone cloning the repo can see the entire pipeline
run successfully in under a minute, with zero external dependencies on a
trained model or real gameplay footage:

    python scripts/run_demo.py

It generates a small synthetic video, replays a matching ground-truth
detection script through MockDetector, and runs it through the full
VideoProcessor (tracking, game-state inference, event detection,
analytics, HUD rendering, heatmap, session report).

To run the *real* detector against real footage instead, use the CLI
directly: `python -m gamevision process --input your_video.mp4 ...`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gamevision.analytics.event_metrics import export_events_csv, export_events_json, render_timeline_text
from gamevision.detection.mock_detector import MockDetector
from gamevision.pipeline.processor import ProcessingOptions, VideoProcessor
from gamevision.report.session_report import build_session_report, save_html_report, save_json_report
from gamevision.utils.config import load_config
from gamevision.utils.logger import configure_logging

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_synthetic_video import generate  # noqa: E402

logger = configure_logging()


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    video_path = repo_root / "data" / "sample" / "synthetic_demo.mp4"
    output_dir = repo_root / "outputs"
    config_path = repo_root / "configs" / "game_config.yaml"

    logger.info("Generating synthetic demo footage (not real gameplay -- see README).")
    script = generate(str(video_path))

    config = load_config(config_path)
    detector = MockDetector(script=script, class_names=config.enabled_class_names(), confidence_threshold=0.0)

    options = ProcessingOptions(
        input_path=str(video_path),
        output_path=str(output_dir / "processed_gameplay.mp4"),
        debug=True,
    )
    processor = VideoProcessor(config=config, detector=detector, options=options)
    result = processor.process()

    export_events_json(result.events, output_dir / "events.json")
    export_events_csv(result.events, output_dir / "events.csv")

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

    if processor.heatmap is not None:
        processor.heatmap.save_png(output_dir / "player_heatmap.png")

    print("\nEvent timeline:")
    print(render_timeline_text(result.events) or "(no events)")
    print(f"\nFinal state: {result.final_state.value}")
    print(f"Effective FPS: {result.performance.effective_fps}")
    print(f"\nOutputs written to: {output_dir}")


if __name__ == "__main__":
    main()
