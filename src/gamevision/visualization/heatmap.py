"""Gameplay movement heatmap generation (optional advanced feature).

Accumulates a 2D histogram of player (or any class) center positions over
the whole session and renders it as a PNG heatmap overlaid conceptually on
the frame resolution.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering, no display required
import matplotlib.pyplot as plt
import numpy as np


class HeatmapAccumulator:
    def __init__(self, frame_width: int, frame_height: int, bin_size: int = 20) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.bin_size = max(1, bin_size)
        self.n_bins_x = max(1, frame_width // self.bin_size)
        self.n_bins_y = max(1, frame_height // self.bin_size)
        self.grid = np.zeros((self.n_bins_y, self.n_bins_x), dtype=np.float64)
        self._sample_count = 0

    def add_point(self, x: float, y: float) -> None:
        bin_x = min(self.n_bins_x - 1, max(0, int(x // self.bin_size)))
        bin_y = min(self.n_bins_y - 1, max(0, int(y // self.bin_size)))
        self.grid[bin_y, bin_x] += 1.0
        self._sample_count += 1

    @property
    def sample_count(self) -> int:
        return self._sample_count

    def save_png(self, path: str | Path, title: str = "Player Movement Heatmap") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 8 * self.frame_height / max(self.frame_width, 1)))
        if self._sample_count > 0:
            ax.imshow(
                self.grid,
                cmap="inferno",
                interpolation="bilinear",
                extent=[0, self.frame_width, self.frame_height, 0],
                aspect="auto",
            )
        else:
            ax.text(0.5, 0.5, "No trajectory samples recorded", ha="center", va="center")
        ax.set_title(title)
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
