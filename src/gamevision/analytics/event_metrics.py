"""Event-timeline aggregation and export helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..events.event import GameEvent


def event_counts_by_type(events: list[GameEvent]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        counts[e.event_type.value] = counts.get(e.event_type.value, 0) + 1
    return counts


def format_timestamp(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes:02d}:{secs:05.2f}"


def export_events_json(events: list[GameEvent], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump([e.to_dict() for e in events], f, indent=2)


def export_events_csv(events: list[GameEvent], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["timestamp", "formatted_time", "event_type", "frame_id", "related_track_ids", "confidence", "metadata"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in events:
            writer.writerow(
                {
                    "timestamp": round(e.timestamp, 3),
                    "formatted_time": format_timestamp(e.timestamp),
                    "event_type": e.event_type.value,
                    "frame_id": e.frame_id,
                    "related_track_ids": ";".join(str(t) for t in e.related_track_ids),
                    "confidence": round(e.confidence, 3),
                    "metadata": json.dumps(e.metadata),
                }
            )


def render_timeline_text(events: list[GameEvent]) -> str:
    """Render a human-readable timeline, e.g. '00:03.21  GAME_STARTED'."""
    lines = []
    for e in sorted(events, key=lambda ev: ev.timestamp):
        track_suffix = f" #{e.related_track_ids[0]}" if e.related_track_ids else ""
        lines.append(f"{format_timestamp(e.timestamp)}  {e.event_type.value}{track_suffix}")
    return "\n".join(lines)
