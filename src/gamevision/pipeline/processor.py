"""End-to-end video processing pipeline orchestration.

Wires together capture, detection, tracking, game-state inference, event
detection, analytics, HUD rendering, and output writing into a single
``VideoProcessor``. Each stage is timed via ``PerformanceProfiler`` so
benchmark numbers are always measured from a real run, never fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..analytics.event_metrics import event_counts_by_type
from ..analytics.metrics import AnalyticsEngine
from ..analytics.performance import PerformanceProfiler, PerformanceSummary
from ..detection.base import Detection, Detector
from ..events.detector import EventDetector
from ..events.event import GameEvent
from ..game_state.state_engine import GameState, GameStateEngine
from .preprocessing import apply_hud_mask
from ..tracking.iou_tracker import IoUTracker
from ..tracking.track import Track
from ..utils.config import GameVisionConfig
from ..utils.logger import get_logger
from ..visualization.heatmap import HeatmapAccumulator
from ..visualization.overlay import (
    draw_hud,
    draw_hud_mask_regions,
    draw_raw_detections,
    draw_regions,
    draw_tracks,
    draw_velocity_vectors,
)
from ..visualization.trajectories import draw_trajectories

logger = get_logger()

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


class VideoSourceError(RuntimeError):
    """Raised for missing, corrupt, or unreadable video sources."""


class OutputWriterError(RuntimeError):
    """Raised when the output video writer fails to initialize or write."""


@dataclass
class ProcessingOptions:
    input_path: str
    output_path: str | None = None
    display: bool = False
    debug: bool = False
    skip_frames: int = 0
    max_frames: int | None = None
    trail_length: int = 30
    heatmap_class: str = "player"


@dataclass
class ProcessingResult:
    video_info: dict
    performance: PerformanceSummary
    events: list[GameEvent]
    analytics: dict
    final_state: GameState
    output_path: str | None
    heatmap_sample_count: int


class VideoProcessor:
    def __init__(
        self,
        config: GameVisionConfig,
        detector: Detector,
        options: ProcessingOptions,
    ) -> None:
        self.config = config
        self.detector = detector
        self.options = options

        self.tracker = IoUTracker(
            max_age=config.tracking.max_age,
            min_hits=config.tracking.min_hits,
            iou_threshold=config.tracking.iou_threshold,
            trail_length=max(options.trail_length, config.tracking.trail_length),
        )
        self.event_detector = EventDetector(
            player_missing_frames_for_game_over=config.game_state.player_missing_frames_for_game_over,
            state_confirmation_frames=config.game_state.state_confirmation_frames,
            regions=config.regions,
        )
        self.state_engine = GameStateEngine(
            player_missing_frames_for_game_over=config.game_state.player_missing_frames_for_game_over,
            static_scene_frames_for_pause=config.game_state.static_scene_frames_for_pause,
            state_confirmation_frames=config.game_state.state_confirmation_frames,
        )
        self.analytics = AnalyticsEngine()
        self.profiler = PerformanceProfiler()

        self.all_events: list[GameEvent] = []
        self.heatmap: HeatmapAccumulator | None = None

    def _open_capture(self, input_path: str) -> cv2.VideoCapture:
        path = Path(input_path)
        if not path.exists():
            raise VideoSourceError(f"Input video not found: {input_path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS and not input_path.isdigit():
            logger.warning(
                f"Extension '{path.suffix}' is not in the officially supported list "
                f"{sorted(SUPPORTED_EXTENSIONS)}; attempting to open anyway."
            )

        source: str | int = int(input_path) if input_path.isdigit() else str(path)
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise VideoSourceError(
                f"Failed to open video source '{input_path}'. The file may be corrupt, "
                "use an unsupported codec, or the webcam index may be invalid."
            )
        return capture

    def _make_writer(self, output_path: str, width: int, height: int, fps: float) -> cv2.VideoWriter:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, max(fps, 1.0), (width, height))
        if not writer.isOpened():
            raise OutputWriterError(f"Failed to open output video writer at '{output_path}'.")
        return writer

    def process(self) -> ProcessingResult:
        opts = self.options
        capture = self._open_capture(opts.input_path)

        try:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            logger.info(f"Video: {width}x{height} @ {video_fps:.1f} FPS")
            self.analytics.total_frames = total_frames

            writer: cv2.VideoWriter | None = None
            if opts.output_path:
                writer = self._make_writer(opts.output_path, width, height, video_fps)

            self.heatmap = HeatmapAccumulator(frame_width=width, frame_height=height)

            self.detector.warmup()
            self.profiler.start_run()

            frame_id = 0
            processed_count = 0
            last_state = GameState.UNKNOWN

            logger.info("Processing started")

            while True:
                if opts.max_frames is not None and processed_count >= opts.max_frames:
                    break

                with self.profiler.stage("capture"):
                    ret, frame = capture.read()
                if not ret or frame is None:
                    break

                if frame.size == 0:
                    logger.warning(f"Skipping empty frame at index {frame_id}.")
                    frame_id += 1
                    continue

                if opts.skip_frames > 0 and (frame_id % (opts.skip_frames + 1) != 0):
                    frame_id += 1
                    continue

                timestamp = frame_id / video_fps if video_fps > 0 else frame_id / 30.0

                with self.profiler.stage("preprocess"):
                    if self.config.preprocessing.hud_mask_enabled:
                        processed_frame = apply_hud_mask(
                            frame, self.config.preprocessing.hud_mask_regions
                        )
                    else:
                        processed_frame = frame

                with self.profiler.stage("inference"):
                    detections = self.detector.detect(processed_frame, frame_id, timestamp)

                with self.profiler.stage("tracking"):
                    tracks = self.tracker.update(detections, frame_id, timestamp)

                state_result = self.state_engine.update(tracks, frame_id, timestamp)
                frame_events = self.event_detector.update(tracks, frame_id, timestamp)
                self.all_events.extend(frame_events)

                self.analytics.record_frame(frame_id, detections, tracks)
                if frame_events:
                    self.analytics.record_events(event_counts_by_type(frame_events))

                for track in tracks:
                    if track.active and track.confirmed and track.class_name == opts.heatmap_class:
                        cx, cy = track.center
                        self.heatmap.add_point(cx, cy)

                with self.profiler.stage("rendering"):
                    render_frame = frame.copy() if (writer is not None or opts.display) else None
                    if render_frame is not None:
                        if opts.debug:
                            draw_raw_detections(render_frame, detections)
                            draw_velocity_vectors(render_frame, tracks)
                            if self.config.preprocessing.hud_mask_enabled:
                                draw_hud_mask_regions(render_frame, self.config.preprocessing.hud_mask_regions)
                        draw_trajectories(render_frame, tracks, self.config, max_points=self.config.tracking.trail_length)
                        draw_tracks(render_frame, tracks, self.config)
                        if self.config.regions:
                            draw_regions(render_frame, self.config.regions)
                        draw_hud(
                            render_frame,
                            fps=self._current_fps(),
                            inference_ms=self.profiler.average_stage_ms("inference"),
                            track_count=len([t for t in tracks if t.active and t.confirmed]),
                            detection_count=len(detections),
                            state=state_result.state,
                            event_count=len(self.all_events),
                        )

                if writer is not None and render_frame is not None:
                    writer.write(render_frame)

                if opts.display and render_frame is not None:
                    cv2.imshow("GameVision", render_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Display window closed by user (q pressed).")
                        break

                self.profiler.end_frame()

                last_state = state_result.state
                frame_id += 1
                processed_count += 1

                if processed_count % 100 == 0:
                    logger.info(f"Frame {frame_id}/{total_frames or '?'}")

            self.profiler.end_run()
            logger.info("Processing completed")

        finally:
            capture.release()
            if opts.display:
                cv2.destroyAllWindows()
            if 'writer' in dir() and writer is not None:
                writer.release()

        perf_summary = self.profiler.summary()
        logger.info(f"Average inference: {perf_summary.avg_stage_ms.get('inference', 0.0):.1f} ms")

        analytics_summary = self.analytics.summary(
            video_fps=video_fps,
            processing_fps=perf_summary.effective_fps,
            avg_inference_ms=perf_summary.avg_stage_ms.get("inference", 0.0),
        )

        video_info = {
            "source": opts.input_path,
            "game_name": self.config.game_name,
            "width": width,
            "height": height,
            "video_fps": round(video_fps, 2),
            "total_frames": total_frames,
            "processed_frames": processed_count,
        }

        return ProcessingResult(
            video_info=video_info,
            performance=perf_summary,
            events=self.all_events,
            analytics=analytics_summary,
            final_state=last_state,
            output_path=opts.output_path,
            heatmap_sample_count=self.heatmap.sample_count if self.heatmap else 0,
        )

    def _current_fps(self) -> float:
        summary = self.profiler.summary()
        return summary.effective_fps if summary.effective_fps > 0 else 0.0
