"""Self-contained HTML quality report.

The report is intentionally dependency-free: it embeds a small SVG timeline,
per-channel summary badges, inline SVG waveform sparklines for flagged
channels, summary counts, and the full label table, so it can be opened or
archived without a plotting stack. A batch index helper links per-recording
reports together. Labels remain descriptive; the report does not clean or
modify the recording.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from nix.labels import FAMILIES, ArtifactLabel
from nix.recording import Recording

_COLORS = {
    "eye": "#7c3aed",
    "muscle": "#0891b2",
    "motion": "#d97706",
    "fault": "#dc2626",
}
_SVG_WIDTH = 1000
_ROW_HEIGHT = 30
_LEFT = 70
_RIGHT = 20

_SPARK_WIDTH = 900
_SPARK_HEIGHT = 56
_SPARK_PAD_Y = 4
_SPARK_BUCKETS = 200


def _timeline_svg(labels: list[ArtifactLabel], duration: float) -> str:
    rows = [family for family in FAMILIES if any(lab.family == family for lab in labels)]
    if not rows:
        return '<p class="empty">No artifacts detected.</p>'
    height = len(rows) * _ROW_HEIGHT + 30
    plot_width = _SVG_WIDTH - _LEFT - _RIGHT
    parts = [
        f'<svg role="img" aria-label="Artifact timeline" viewBox="0 0 {_SVG_WIDTH} {height}" '
        'xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{_SVG_WIDTH}" height="{height}" fill="#0f172a"/>',
    ]
    ticks = 6
    for index in range(ticks + 1):
        seconds = duration * index / ticks
        x = _LEFT + plot_width * index / ticks
        parts.append(
            f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{height - 8}" '
            'stroke="#334155" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="13" fill="#94a3b8" font-size="10" '
            f'text-anchor="middle">{seconds:.1f}s</text>'
        )
    for row, family in enumerate(rows):
        y = 24 + row * _ROW_HEIGHT
        parts.append(
            f'<text x="{_LEFT - 8}" y="{y + 13}" fill="#cbd5e1" font-size="11" '
            f'text-anchor="end">{html.escape(family)}</text>'
        )
        for label in labels:
            if label.family != family:
                continue
            x = _LEFT + plot_width * label.start / duration
            width = max(2.0, plot_width * label.duration / duration)
            tooltip = html.escape(
                f"{label.kind} {label.start:.2f}-{label.end:.2f}s "
                f"channels={','.join(label.channels)} conf={label.confidence:.2f}"
            )
            parts.append(
                f'<rect x="{x:.1f}" y="{y + 3}" width="{width:.1f}" height="14" rx="2" '
                f'fill="{_COLORS[family]}" opacity="0.85"><title>{tooltip}</title></rect>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _channel_stats(labels: list[ArtifactLabel]) -> list[tuple[str, int, dict[str, int]]]:
    """Return ``(channel, total, family_counts)`` sorted by descending count."""
    per_channel: dict[str, dict[str, int]] = {}
    for label in labels:
        for channel in dict.fromkeys(label.channels):
            counts = per_channel.setdefault(channel, {})
            counts[label.family] = counts.get(label.family, 0) + 1
    ranked = [(channel, sum(counts.values()), counts) for channel, counts in per_channel.items()]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def _family_badges(counts: dict[str, int]) -> str:
    badges = []
    for family in FAMILIES:
        count = counts.get(family, 0)
        if not count:
            continue
        color = _COLORS.get(family, "#64748b")
        badges.append(
            f'<span class="badge" style="--badge-color:{color}">'
            f'<span class="dot"></span>{html.escape(family)}: {count}</span>'
        )
    for family, count in sorted(counts.items()):
        if family in FAMILIES or not count:
            continue
        badges.append(
            f'<span class="badge" style="--badge-color:#64748b">'
            f'<span class="dot"></span>{html.escape(family)}: {count}</span>'
        )
    return " ".join(badges) if badges else '<span class="muted">none</span>'


def _channel_summary_section(stats: list[tuple[str, int, dict[str, int]]]) -> str:
    if not stats:
        return ""
    rows = [
        "<tr>"
        f"<td>{html.escape(channel)}</td>"
        f"<td class='num'>{total}</td>"
        f"<td>{_family_badges(counts)}</td>"
        "</tr>"
        for channel, total, counts in stats
    ]
    return (
        "<h2>Per-Channel Summary</h2>\n"
        '<table class="channel-summary">\n'
        "<thead><tr><th>Channel</th><th class='num'>Labels</th><th>Families</th></tr></thead>\n"
        "<tbody>\n" + "\n".join(rows) + "\n</tbody>\n</table>"
    )


def _downsample_minmax(
    values: np.ndarray, n_buckets: int = _SPARK_BUCKETS
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample a 1-D signal into min/max envelope buckets."""
    n = int(values.size)
    count = max(1, min(int(n_buckets), n))
    q, r = divmod(n, count)
    if r == 0:
        reshaped = values.reshape(count, q)
        return reshaped.min(axis=1).astype(np.float64), reshaped.max(axis=1).astype(np.float64)
    split = r * (q + 1)
    first = values[:split].reshape(r, q + 1)
    rest = values[split:].reshape(count - r, q)
    mins = np.concatenate((first.min(axis=1), rest.min(axis=1))).astype(np.float64)
    maxs = np.concatenate((first.max(axis=1), rest.max(axis=1))).astype(np.float64)
    return mins, maxs


def _sparkline_svg(
    signal: np.ndarray,
    channel_name: str,
    channel_labels: list[ArtifactLabel],
    duration: float,
) -> str:
    mins, maxs = _downsample_minmax(signal, _SPARK_BUCKETS)
    lo = float(mins.min())
    hi = float(maxs.max())
    span = hi - lo
    mid = _SPARK_HEIGHT / 2.0
    usable_h = _SPARK_HEIGHT - 2 * _SPARK_PAD_Y
    aria = html.escape(f"Waveform preview for {channel_name}", quote=True)
    parts = [
        f'<svg class="sparkline" role="img" aria-label="{aria}" '
        f'viewBox="0 0 {_SPARK_WIDTH} {_SPARK_HEIGHT}" '
        'preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{_SPARK_WIDTH}" height="{_SPARK_HEIGHT}" fill="#0f172a"/>',
    ]
    if duration > 0:
        for label in channel_labels:
            start = max(0.0, min(label.start, duration))
            end = max(start, min(label.end, duration))
            x = _SPARK_WIDTH * start / duration
            width = max(2.0, _SPARK_WIDTH * (end - start) / duration)
            color = _COLORS.get(label.family, "#64748b")
            tooltip = html.escape(
                f"{label.family} ({label.kind}) {label.start:.2f}-{label.end:.2f}s "
                f"conf={label.confidence:.2f}"
            )
            parts.append(
                f'<rect x="{x:.1f}" y="0" width="{width:.1f}" height="{_SPARK_HEIGHT}" '
                f'fill="{color}" opacity="0.28"><title>{tooltip}</title></rect>'
            )
    parts.append(
        f'<line x1="0" y1="{mid:.1f}" x2="{_SPARK_WIDTH}" y2="{mid:.1f}" '
        'stroke="#1e293b" stroke-width="1"/>'
    )
    if span <= 1e-12:
        parts.append(
            f'<line x1="0" y1="{mid:.1f}" x2="{_SPARK_WIDTH}" y2="{mid:.1f}" '
            'stroke="#cbd5e1" stroke-width="1.2"/>'
        )
    else:
        n = mins.size
        if n == 1:
            xs = np.array([0.0, float(_SPARK_WIDTH)])
            y_top = _SPARK_PAD_Y + usable_h * (1.0 - (float(maxs[0]) - lo) / span)
            y_bot = _SPARK_PAD_Y + usable_h * (1.0 - (float(mins[0]) - lo) / span)
            d = (
                f"M{xs[0]:.1f},{y_top:.1f}L{xs[1]:.1f},{y_top:.1f}"
                f"L{xs[1]:.1f},{y_bot:.1f}L{xs[0]:.1f},{y_bot:.1f}Z"
            )
        else:
            xs = np.linspace(0.0, float(_SPARK_WIDTH), n)
            ys_top = _SPARK_PAD_Y + usable_h * (1.0 - (maxs - lo) / span)
            ys_bot = _SPARK_PAD_Y + usable_h * (1.0 - (mins - lo) / span)
            top = "L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys_top, strict=True))
            bottom = "L".join(
                f"{x:.1f},{y:.1f}" for x, y in zip(xs[::-1], ys_bot[::-1], strict=True)
            )
            d = f"M{top}L{bottom}Z"
        parts.append(
            f'<path d="{d}" fill="#94a3b8" fill-opacity="0.32" '
            'stroke="#cbd5e1" stroke-width="0.9"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _sparklines_section(
    rec: Recording,
    labels: list[ArtifactLabel],
    stats: list[tuple[str, int, dict[str, int]]],
    *,
    max_sparklines: int,
) -> str:
    if not stats or max_sparklines <= 0:
        return ""
    name_to_idx = {name: idx for idx, name in enumerate(rec.channel_names)}
    available = [entry for entry in stats if entry[0] in name_to_idx]
    if not available:
        return ""
    shown = available[:max_sparklines]
    labels_by_channel: dict[str, list[ArtifactLabel]] = {}
    for label in labels:
        for channel in dict.fromkeys(label.channels):
            if channel in name_to_idx:
                labels_by_channel.setdefault(channel, []).append(label)

    cards = []
    for channel, total, counts in shown:
        signal = rec.data[name_to_idx[channel]]
        lo, hi = float(signal.min()), float(signal.max())
        svg = _sparkline_svg(signal, channel, labels_by_channel.get(channel, []), rec.duration)
        cards.append(
            '<div class="spark-card">\n'
            '<div class="spark-head">'
            f'<span class="spark-ch">{html.escape(channel)}</span>'
            f'<span class="spark-badges">{_family_badges(counts)}</span>'
            f'<span class="spark-meta">{total} label(s) · '
            f"{lo:.1f} to {hi:.1f} {html.escape(rec.unit)}</span>"
            "</div>\n"
            f"{svg}\n"
            "</div>"
        )
    note = ""
    if len(available) > max_sparklines:
        note = (
            f'<p class="meta">Showing top {len(shown)} of {len(available)} '
            "flagged channels (ordered by label count).</p>\n"
        )
    return (
        "<h2>Flagged Channel Previews</h2>\n"
        f"{note}"
        '<div class="spark-grid">\n' + "\n".join(cards) + "\n</div>"
    )


def _label_rows(labels: list[ArtifactLabel]) -> str:
    rows = []
    for label in labels:
        rows.append(
            "<tr>"
            f"<td>{html.escape(label.family)}</td>"
            f"<td>{html.escape(label.kind)}</td>"
            f"<td class='num'>{label.start:.3f}</td>"
            f"<td class='num'>{label.end:.3f}</td>"
            f"<td>{html.escape(', '.join(label.channels))}</td>"
            f"<td class='num'>{label.confidence:.2f}</td>"
            f"<td>{html.escape(label.detector)}</td>"
            "</tr>"
        )
    if not rows:
        return '<tr><td colspan="7">No labels.</td></tr>'
    return "\n".join(rows)


def render_report(
    rec: Recording,
    labels: list[ArtifactLabel],
    output: str | Path,
    *,
    title: str = "NiX artifact report",
    max_sparklines: int = 12,
) -> Path:
    """Write a self-contained HTML report and return its path."""
    output = Path(output)
    counts = {family: sum(1 for lab in labels if lab.family == family) for family in FAMILIES}
    summary = " · ".join(f"{family}: {count}" for family, count in counts.items() if count)
    summary = summary or "no artifacts detected"
    stats = _channel_stats(labels)
    channel_summary = _channel_summary_section(stats)
    sparklines = _sparklines_section(rec, labels, stats, max_sparklines=max_sparklines)
    extra_sections = "\n".join(section for section in (channel_summary, sparklines) if section)
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 32px; background: #0b1220; color: #e2e8f0;
         font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 15px; margin: 28px 0 10px; color: #cbd5e1; }}
  .meta {{ color: #94a3b8; }}
  .summary {{ margin-top: 10px; padding: 10px 14px; background: #111c30;
              border: 1px solid #1e293b; border-radius: 8px; }}
  svg {{ width: 100%; height: auto; border-radius: 8px; }}
  .spark-grid {{ display: grid; gap: 10px; }}
  .spark-card {{ padding: 8px 10px; background: #111c30;
                 border: 1px solid #1e293b; border-radius: 8px; }}
  .spark-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
                 margin-bottom: 6px; font-size: 12px; }}
  .spark-ch {{ font-weight: 600; color: #f1f5f9; min-width: 56px; }}
  .spark-badges {{ display: inline-flex; flex-wrap: wrap; gap: 6px; }}
  .spark-meta {{ margin-left: auto; color: #94a3b8; font-variant-numeric: tabular-nums; }}
  .sparkline {{ display: block; height: 56px; border-radius: 6px; }}
  .badge {{ display: inline-flex; align-items: center; gap: 5px; padding: 1px 8px;
            border-radius: 999px; background: #0f172a; border: 1px solid #1e293b;
            font-size: 12px; color: #cbd5e1; white-space: nowrap; }}
  .badge .dot {{ width: 7px; height: 7px; border-radius: 50%;
                 background: var(--badge-color, #64748b); }}
  .muted {{ color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #1e293b; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  td.num, th.num {{ font-variant-numeric: tabular-nums; text-align: right; }}
  .empty {{ color: #94a3b8; }}
  footer {{ margin-top: 32px; color: #64748b; font-size: 12px; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p class="meta">{rec.n_channels} channels · {rec.n_samples} samples ·
{rec.sfreq:g} Hz · {rec.duration:.2f} s · unit {html.escape(rec.unit)}</p>
<div class="summary"><strong>{len(labels)}</strong> label(s) — {html.escape(summary)}</div>
<h2>Timeline</h2>
{_timeline_svg(labels, rec.duration)}
{extra_sections}
<h2>Labels</h2>
<table>
<thead><tr><th>Family</th><th>Kind</th><th>Start (s)</th><th>End (s)</th>
<th>Channels</th><th>Confidence</th><th>Detector</th></tr></thead>
<tbody>
{_label_rows(labels)}
</tbody>
</table>
<footer>Generated by NiX. Labels are heuristic observations, not a clinical
interpretation; the recording itself is unchanged.</footer>
</body>
</html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output


def render_batch_report(
    entries: list[dict[str, Any]],
    output: str | Path,
    *,
    title: str = "NiX batch quality report",
) -> Path:
    """Write a self-contained HTML batch index page and return its path."""
    output = Path(output)
    ordered = sorted(entries, key=lambda entry: str(entry.get("name", "")))

    total_recordings = len(ordered)
    total_duration = 0.0
    total_labels = 0
    agg_counts: dict[str, int] = {family: 0 for family in FAMILIES}
    rows: list[str] = []

    for entry in ordered:
        name = str(entry.get("name", ""))
        n_channels = int(entry.get("n_channels", 0))
        sfreq = float(entry.get("sfreq", 0.0))
        duration = float(entry.get("duration", 0.0))
        raw_counts = entry.get("counts") or {}
        counts = {str(k): int(v) for k, v in raw_counts.items()}
        entry_total = int(entry.get("total_labels", sum(counts.values())))
        report_href = entry.get("report_href")

        total_duration += duration
        total_labels += entry_total
        for family, count in counts.items():
            agg_counts[family] = agg_counts.get(family, 0) + count

        escaped_name = html.escape(name)
        if report_href:
            href = html.escape(quote(str(report_href), safe="/:@-._~"), quote=True)
            name_cell = f'<a href="{href}">{escaped_name}</a>'
        else:
            name_cell = escaped_name

        family_cells = "".join(
            f"<td class='num'>{counts.get(family, 0)}</td>" for family in FAMILIES
        )
        rows.append(
            "<tr>"
            f"<td>{name_cell}</td>"
            f"<td class='num'>{n_channels}</td>"
            f"<td class='num'>{sfreq:g}</td>"
            f"<td class='num'>{duration:.2f}</td>"
            f"{family_cells}"
            f"<td class='num'><strong>{entry_total}</strong></td>"
            "</tr>"
        )

    if rows:
        table_body = "\n".join(rows)
    else:
        colspan = 5 + len(FAMILIES)
        table_body = f'<tr><td colspan="{colspan}" class="empty">No recordings.</td></tr>'

    family_headers = "".join(
        f"<th class='num'>{html.escape(family.capitalize())}</th>" for family in FAMILIES
    )
    summary_text = " · ".join(
        f"{family}: {agg_counts[family]}" for family in FAMILIES if agg_counts.get(family)
    )
    summary_text = summary_text or "no artifacts detected"
    badges_html = _family_badges(agg_counts)

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 32px; background: #0b1220; color: #e2e8f0;
         font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 15px; margin: 28px 0 10px; color: #cbd5e1; }}
  .meta {{ color: #94a3b8; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 10px; margin-top: 14px; }}
  .card {{ padding: 12px 14px; background: #111c30; border: 1px solid #1e293b;
           border-radius: 8px; }}
  .card-label {{ font-size: 12px; color: #94a3b8; }}
  .card-value {{ font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums;
                 margin-top: 2px; }}
  .summary {{ margin-top: 12px; padding: 10px 14px; background: #111c30;
              border: 1px solid #1e293b; border-radius: 8px;
              display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .badge {{ display: inline-flex; align-items: center; gap: 5px; padding: 1px 8px;
            border-radius: 999px; background: #0f172a; border: 1px solid #1e293b;
            font-size: 12px; color: #cbd5e1; white-space: nowrap; }}
  .badge .dot {{ width: 7px; height: 7px; border-radius: 50%;
                 background: var(--badge-color, #64748b); }}
  .muted {{ color: #64748b; }}
  a {{ color: #38bdf8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #1e293b; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  td.num, th.num {{ font-variant-numeric: tabular-nums; text-align: right; }}
  .empty {{ color: #94a3b8; }}
  footer {{ margin-top: 32px; color: #64748b; font-size: 12px; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p class="meta">{total_recordings} recording(s) · {total_duration:.2f} s total</p>
<div class="cards">
  <div class="card"><div class="card-label">Recordings</div>
    <div class="card-value">{total_recordings}</div></div>
  <div class="card"><div class="card-label">Total Duration (s)</div>
    <div class="card-value">{total_duration:.2f}</div></div>
  <div class="card"><div class="card-label">Total Labels</div>
    <div class="card-value">{total_labels}</div></div>
</div>
<div class="summary"><strong>{total_labels}</strong> label(s) — {html.escape(summary_text)}
{badges_html}</div>
<h2>Recordings</h2>
<table>
<thead><tr><th>Recording</th><th class='num'>Channels</th><th class='num'>Rate (Hz)</th>
<th class='num'>Duration (s)</th>{family_headers}<th class='num'>Total</th></tr></thead>
<tbody>
{table_body}
</tbody>
</table>
<footer>Generated by NiX. Labels are heuristic observations, not a clinical
interpretation; the recordings themselves are unchanged.</footer>
</body>
</html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")
    return output


__all__ = ["render_batch_report", "render_report"]
