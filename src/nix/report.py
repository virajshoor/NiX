"""Self-contained HTML quality report.

The report is intentionally dependency-free: it embeds a small SVG timeline,
summary counts, and the full label table, so it can be opened or archived
without a plotting stack. Labels remain descriptive; the report does not clean
or modify the recording.
"""

from __future__ import annotations

import html
from pathlib import Path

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
            f'text-anchor="end">{family}</text>'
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
) -> Path:
    """Write a self-contained HTML report and return its path."""
    output = Path(output)
    counts = {family: sum(1 for lab in labels if lab.family == family) for family in FAMILIES}
    summary = " · ".join(f"{family}: {count}" for family, count in counts.items() if count)
    summary = summary or "no artifacts detected"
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
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #1e293b; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  td.num {{ font-variant-numeric: tabular-nums; text-align: right; }}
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


__all__ = ["render_report"]
