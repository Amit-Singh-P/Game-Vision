"""Session report generation (optional advanced feature).

Produces ``session_report.json`` (machine-readable) and
``session_report.html`` (human-readable, with an embedded event timeline
and a simple bar chart of event counts) from data collected during a
pipeline run. No number in this report is fabricated -- everything comes
from the AnalyticsEngine / PerformanceProfiler / EventDetector state
accumulated over the actual run.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..analytics.event_metrics import format_timestamp
from ..events.event import GameEvent


def build_session_report(
    video_info: dict,
    performance: dict,
    detections: dict,
    tracking: dict,
    events: list[GameEvent],
    game_state: dict,
) -> dict:
    return {
        "video": video_info,
        "performance": performance,
        "detections": detections,
        "tracking": tracking,
        "events": {
            "total": len(events),
            "by_type": _counts_by_type(events),
            "timeline": [e.to_dict() for e in events],
        },
        "game_state": game_state,
    }


def _counts_by_type(events: list[GameEvent]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in events:
        counts[e.event_type.value] = counts.get(e.event_type.value, 0) + 1
    return counts


def save_json_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def _event_chart_base64(events: list[GameEvent]) -> str:
    counts = _counts_by_type(events)
    if not counts:
        return ""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = list(counts.keys())
    values = [counts[n] for n in names]
    ax.bar(names, values, color="#4c8bf5")
    ax.set_ylabel("Count")
    ax.set_title("Event Counts")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def save_html_report(report: dict, events: list[GameEvent], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    chart_b64 = _event_chart_base64(events)
    chart_html = (
        f'<img alt="event counts chart" src="data:image/png;base64,{chart_b64}" style="max-width:100%;"/>'
        if chart_b64
        else "<p>No events recorded.</p>"
    )

    timeline_rows = "\n".join(
        f"<tr><td>{format_timestamp(e.timestamp)}</td><td>{e.event_type.value}</td>"
        f"<td>{', '.join(str(t) for t in e.related_track_ids) or '-'}</td>"
        f"<td>{e.confidence:.2f}</td></tr>"
        for e in sorted(events, key=lambda ev: ev.timestamp)
    )

    perf = report.get("performance", {})
    det = report.get("detections", {})
    trk = report.get("tracking", {})
    vid = report.get("video", {})
    gs = report.get("game_state", {})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>GameVision Session Report</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 32px; background:#0e0e12; color:#e8e8ee; }}
  h1 {{ color:#4c8bf5; }}
  h2 {{ border-bottom: 1px solid #333; padding-bottom: 6px; margin-top: 36px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
  th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid #2a2a30; font-size: 14px; }}
  th {{ color:#9fb7ff; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap:12px; margin-top:12px;}}
  .card {{ background:#17171d; border:1px solid #2a2a30; border-radius:8px; padding:14px; }}
  .card .label {{ color:#9aa0b4; font-size:12px; text-transform:uppercase; letter-spacing:.04em;}}
  .card .value {{ font-size:22px; font-weight:600; margin-top:4px;}}
</style>
</head>
<body>
  <h1>GameVision Session Report</h1>
  <p>Game: <strong>{vid.get('game_name', 'unknown')}</strong> &middot; Source: <code>{vid.get('source', 'n/a')}</code></p>

  <h2>Processing Summary</h2>
  <div class="grid">
    <div class="card"><div class="label">Total Frames</div><div class="value">{vid.get('total_frames', 0)}</div></div>
    <div class="card"><div class="label">Processed Frames</div><div class="value">{vid.get('processed_frames', 0)}</div></div>
    <div class="card"><div class="label">Video FPS</div><div class="value">{vid.get('video_fps', 0)}</div></div>
    <div class="card"><div class="label">Effective FPS</div><div class="value">{perf.get('effective_fps', 0)}</div></div>
  </div>

  <h2>Performance Metrics</h2>
  <div class="grid">
    <div class="card"><div class="label">Avg Frame Time (ms)</div><div class="value">{perf.get('avg_total_frame_ms', 0)}</div></div>
    <div class="card"><div class="label">Avg Inference (ms)</div><div class="value">{perf.get('avg_stage_ms', {}).get('inference', 0)}</div></div>
    <div class="card"><div class="label">Avg Tracking (ms)</div><div class="value">{perf.get('avg_stage_ms', {}).get('tracking', 0)}</div></div>
    <div class="card"><div class="label">Avg Rendering (ms)</div><div class="value">{perf.get('avg_stage_ms', {}).get('rendering', 0)}</div></div>
  </div>

  <h2>Detection Statistics</h2>
  <div class="grid">
    <div class="card"><div class="label">Total Detections</div><div class="value">{det.get('total_detections', 0)}</div></div>
    <div class="card"><div class="label">Mean Confidence</div><div class="value">{det.get('confidence_stats', {}).get('mean', 0)}</div></div>
  </div>

  <h2>Object Statistics</h2>
  <div class="grid">
    <div class="card"><div class="label">Unique Tracked Objects</div><div class="value">{trk.get('unique_tracked_objects', 0)}</div></div>
    <div class="card"><div class="label">Avg Object Lifetime (s)</div><div class="value">{trk.get('average_object_lifetime_sec', 0)}</div></div>
    <div class="card"><div class="label">Avg Object Speed (px/s)</div><div class="value">{trk.get('average_object_speed_px_per_sec', 0)}</div></div>
    <div class="card"><div class="label">Player Visibility %</div><div class="value">{trk.get('player_visibility_percentage', 0)}</div></div>
  </div>

  <h2>Game State</h2>
  <p>Final state: <strong>{gs.get('final_state', 'UNKNOWN')}</strong></p>

  <h2>Events</h2>
  {chart_html}
  <table>
    <thead><tr><th>Time</th><th>Event</th><th>Track IDs</th><th>Confidence</th></tr></thead>
    <tbody>
    {timeline_rows}
    </tbody>
  </table>
</body>
</html>
"""
    with path.open("w", encoding="utf-8") as f:
        f.write(html)
