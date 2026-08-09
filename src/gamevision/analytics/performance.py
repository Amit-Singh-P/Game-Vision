"""Frame-level performance profiling.

Tracks per-stage wall-clock time (capture, preprocess, inference, tracking,
rendering) so bottlenecks can be identified and reported honestly in
benchmark output. All numbers here are measured, never fabricated.
"""

from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class PerformanceSummary:
    frames_measured: int
    avg_stage_ms: dict[str, float]
    avg_total_frame_ms: float
    effective_fps: float


class PerformanceProfiler:
    """Accumulates per-stage timings across frames using simple context managers."""

    def __init__(self) -> None:
        self._stage_totals_ms: dict[str, float] = defaultdict(float)
        self._stage_counts: dict[str, int] = defaultdict(int)
        self._frame_totals_ms: list[float] = []
        self._current_frame_total_ms: float = 0.0
        self._run_start: float | None = None
        self._run_end: float | None = None

    def start_run(self) -> None:
        self._run_start = time.perf_counter()

    def end_run(self) -> None:
        self._run_end = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._stage_totals_ms[name] += elapsed_ms
            self._stage_counts[name] += 1
            self._current_frame_total_ms += elapsed_ms

    def end_frame(self) -> None:
        self._frame_totals_ms.append(self._current_frame_total_ms)
        self._current_frame_total_ms = 0.0

    def average_stage_ms(self, name: str) -> float:
        count = self._stage_counts.get(name, 0)
        if count == 0:
            return 0.0
        return self._stage_totals_ms[name] / count

    def summary(self) -> PerformanceSummary:
        avg_stage_ms = {
            name: round(self._stage_totals_ms[name] / max(self._stage_counts[name], 1), 3)
            for name in self._stage_totals_ms
        }
        avg_total_frame_ms = (
            sum(self._frame_totals_ms) / len(self._frame_totals_ms)
            if self._frame_totals_ms
            else 0.0
        )
        effective_fps = 1000.0 / avg_total_frame_ms if avg_total_frame_ms > 0 else 0.0
        return PerformanceSummary(
            frames_measured=len(self._frame_totals_ms),
            avg_stage_ms=avg_stage_ms,
            avg_total_frame_ms=round(avg_total_frame_ms, 3),
            effective_fps=round(effective_fps, 2),
        )

    @property
    def wall_clock_seconds(self) -> float:
        if self._run_start is None:
            return 0.0
        end = self._run_end if self._run_end is not None else time.perf_counter()
        return end - self._run_start
