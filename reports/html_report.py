"""HTML report generator with Pareto plot, regression gate table, and per-class summary."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from jinja2 import Template

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>SANKOCH Compression & Verification Report</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2937; }
    h1, h2 { color: #111827; }
    table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
    th, td { border: 1px solid #d1d5db; padding: 0.5rem 0.75rem; text-align: left; }
    th { background: #f3f4f6; }
    .pass { color: #065f46; background: #d1fae5; padding: 2px 8px;
            border-radius: 4px; font-weight: 600; }
    .fail { color: #991b1b; background: #fee2e2; padding: 2px 8px;
            border-radius: 4px; font-weight: 600; }
    img { max-width: 720px; border: 1px solid #e5e7eb; border-radius: 6px; }
  </style>
</head>
<body>
  <h1>SANKOCH Report — {{ task }} on {{ device }}</h1>
  {% if plot_b64 %}
  <h2>Pareto Front</h2>
  <img src="data:image/png;base64,{{ plot_b64 }}" alt="Pareto Plot" />
  {% endif %}
  <h2>Verification &amp; Release Gates</h2>
  <table>
    <thead>
      <tr>
        <th>Candidate</th>
        <th>Top-1 Acc</th>
        <th>Overall Drop</th>
        <th>Worst-Class Drop</th>
        <th>ECE</th>
        <th>Robustness Ratio</th>
        <th>Status</th>
        <th>Reasons</th>
      </tr>
    </thead>
    <tbody>
      {% for r in reports %}
      <tr>
        <td>{{ r.candidate_id }}</td>
        <td>{{ "%.2f%%"|format(r.accuracy * 100) }}</td>
        <td>{{ "%.2f%%"|format(r.overall_drop * 100) }}</td>
        <td>{{ "%.2f%%"|format(r.worst_class_drop * 100) }}</td>
        <td>{{ "%.4f"|format(r.ece) }}</td>
        <td>{{ "%.3f"|format(r.robustness_ratio) }}</td>
        <td>
          {% if r.passed %}<span class="pass">PASS</span>
          {% else %}<span class="fail">REJECT</span>{% endif %}
        </td>
        <td>{{ r.rejection_reasons|join("; ") if r.rejection_reasons else "—" }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
"""
)


def generate_html_report(
    task: str,
    device: str,
    reports: list[dict[str, Any]],
    out_path: Path,
    pareto_plot_path: Path | None = None,
) -> Path:
    """Render a self-contained HTML report."""
    plot_b64 = ""
    if pareto_plot_path is not None and pareto_plot_path.is_file():
        plot_b64 = base64.b64encode(pareto_plot_path.read_bytes()).decode("ascii")
    html = _HTML_TEMPLATE.render(
        task=task, device=device, reports=reports, plot_b64=plot_b64
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
