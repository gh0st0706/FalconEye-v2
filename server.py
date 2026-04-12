from __future__ import annotations

import base64
import html

import pandas as pd
import plotly.graph_objects as go
from flask import Flask, Response, jsonify, request
from plotly.io import to_html
from plotly.subplots import make_subplots

from falconeye_core import (
    build_live_features,
    build_processed_export_name,
    dataframe_to_csv_bytes,
    format_quality_badge,
    generate_synthetic_telemetry,
    process_uploaded_telemetry,
    system_interpretation,
)

app = Flask(__name__)

DEFAULT_NUM_POINTS = 500
DEFAULT_ANOMALY_THRESHOLD = 3.0
DEFAULT_BASE_THROTTLE = 0.55
DEFAULT_THROTTLE_VARIATION = 0.03
DEFAULT_STREAM_CHUNK = 40
MAX_EMBEDDED_DOWNLOAD_BYTES = 900_000
TABLE_COLUMNS = [
    "time",
    "rpm",
    "engine_temp",
    "vibration",
    "efficiency",
    "rpm_rate_of_change",
    "egt_rolling_mean",
    "vibration_rolling_std",
    "degradation_trend",
    "anomaly_score",
    "anomaly_confidence",
    "primary_reason",
    "reason_codes",
    "risk_level",
]


def _coerce_int(value: str | None, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value) if value is not None else default
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _coerce_float(value: str | None, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value) if value is not None else default
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _tone_for_risk(risk_level: str) -> str:
    if risk_level == "Critical":
        return "critical"
    if risk_level == "Warning":
        return "warning"
    return "good"


def _metric_card(label: str, value: str, tone: str = "neutral") -> str:
    return (
        f"<article class='metric-card {tone}'>"
        f"<div class='metric-label'>{html.escape(label)}</div>"
        f"<div class='metric-value'>{html.escape(value)}</div>"
        "</article>"
    )


def _build_thermal_figure(data: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["time"],
            y=data["engine_temp"],
            mode="lines",
            name="Engine Temp",
            line=dict(color="#ff8a4c", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["time"],
            y=data["egt_rolling_mean"],
            mode="lines",
            name="Rolling Mean",
            line=dict(color="#8fb3c9", width=2, dash="dot"),
        )
    )
    fig.update_layout(
        title="Thermal Envelope",
        paper_bgcolor="#11161c",
        plot_bgcolor="#11161c",
        font=dict(color="#e6e9ee", family="IBM Plex Mono"),
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", y=1.08, x=0.0),
        xaxis_title="Time",
        yaxis_title="EGT (C)",
    )
    return fig


def _build_diagnostics_figure(data: pd.DataFrame, anomaly_threshold: float) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=data["time"],
            y=data["anomaly_score"],
            mode="lines",
            name="Anomaly Score",
            line=dict(color="#ffd166", width=3),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=data["time"],
            y=[anomaly_threshold] * len(data),
            mode="lines",
            name="Threshold",
            line=dict(color="#ff5c5c", width=2, dash="dash"),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=data["time"],
            y=data["rpm"],
            mode="lines",
            name="RPM",
            line=dict(color="#67e8f9", width=2),
            opacity=0.65,
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Diagnostics and Load",
        paper_bgcolor="#11161c",
        plot_bgcolor="#11161c",
        font=dict(color="#e6e9ee", family="IBM Plex Mono"),
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", y=1.08, x=0.0),
        xaxis_title="Time",
    )
    fig.update_yaxes(title_text="Anomaly Score", secondary_y=False)
    fig.update_yaxes(title_text="RPM", secondary_y=True)
    return fig


def _render_page(
    *,
    metrics_html: str,
    details_html: str,
    thermal_chart_html: str,
    diagnostics_chart_html: str,
    table_html: str,
    interpretation: str,
    status_label: str,
    status_tone: str,
    source_label: str,
    upload_note: str,
    error_message: str | None,
    download_html: str,
    num_points: int,
    anomaly_threshold: float,
    base_throttle: float,
    throttle_variation: float,
    stream_chunk: int,
) -> str:
    error_block = ""
    if error_message:
        error_block = f"<div class='notice error'>{html.escape(error_message)}</div>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FalconEye Vercel Diagnostics</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Saira+Condensed:wght@500;600&display=swap');

    :root {{
      --bg: #091018;
      --bg-2: #0f1a23;
      --panel: rgba(17, 22, 28, 0.88);
      --panel-soft: rgba(20, 27, 35, 0.72);
      --text: #e6e9ee;
      --muted: #99a6b3;
      --line: rgba(112, 140, 167, 0.22);
      --accent: #8fb3c9;
      --accent-2: #67e8f9;
      --warn: #ffd166;
      --crit: #ff6b6b;
      --good: #41d392;
      --shadow: 0 24px 60px rgba(0, 0, 0, 0.32);
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      color: var(--text);
      font-family: 'IBM Plex Mono', 'Segoe UI', sans-serif;
      background:
        radial-gradient(circle at top left, rgba(103, 232, 249, 0.14), transparent 28%),
        radial-gradient(circle at top right, rgba(255, 209, 102, 0.10), transparent 22%),
        linear-gradient(180deg, var(--bg), #05080c 72%);
      min-height: 100vh;
    }}

    .shell {{
      width: min(1280px, calc(100% - 32px));
      margin: 0 auto;
      padding: 28px 0 40px;
    }}

    .hero {{
      display: grid;
      grid-template-columns: minmax(0, 1.7fr) minmax(280px, 1fr);
      gap: 18px;
      margin-bottom: 20px;
    }}

    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(16px);
    }}

    .hero-copy {{
      padding: 28px;
      position: relative;
      overflow: hidden;
    }}

    .hero-copy::after {{
      content: "";
      position: absolute;
      inset: auto -18% -32% auto;
      width: 320px;
      height: 320px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(143, 179, 201, 0.18), transparent 68%);
      pointer-events: none;
    }}

    .eyebrow {{
      color: var(--accent-2);
      letter-spacing: 0.18em;
      font-size: 0.78rem;
      text-transform: uppercase;
      margin-bottom: 12px;
    }}

    h1, h2, h3 {{
      margin: 0;
      font-family: 'Saira Condensed', 'IBM Plex Mono', sans-serif;
      letter-spacing: 0.04em;
    }}

    h1 {{
      font-size: clamp(2.2rem, 3vw, 3.8rem);
      line-height: 0.95;
      margin-bottom: 12px;
    }}

    .hero-copy p {{
      max-width: 60ch;
      color: var(--muted);
      line-height: 1.7;
      margin: 0;
    }}

    .hero-aside {{
      padding: 24px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 16px;
    }}

    .status-pill {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
      padding: 10px 14px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
      font-size: 0.84rem;
      text-transform: uppercase;
      letter-spacing: 0.1em;
    }}

    .status-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 18px currentColor;
    }}

    .status-pill.good .status-dot {{
      color: var(--good);
      background: var(--good);
    }}

    .status-pill.warning .status-dot {{
      color: var(--warn);
      background: var(--warn);
    }}

    .status-pill.critical .status-dot {{
      color: var(--crit);
      background: var(--crit);
    }}

    .form-panel {{
      padding: 22px;
      margin-bottom: 18px;
    }}

    form {{
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      gap: 14px;
    }}

    label {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      color: var(--muted);
      font-size: 0.84rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}

    input, button {{
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: rgba(9, 16, 24, 0.92);
      color: var(--text);
      font: inherit;
      padding: 12px 14px;
    }}

    input[type="file"] {{
      padding: 10px 12px;
    }}

    .actions {{
      display: flex;
      align-items: end;
      gap: 12px;
    }}

    button {{
      cursor: pointer;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      background: linear-gradient(135deg, rgba(143, 179, 201, 0.18), rgba(103, 232, 249, 0.12));
    }}

    .ghost-link, .download-link {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-height: 46px;
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid var(--line);
      color: var(--text);
      text-decoration: none;
      background: rgba(255, 255, 255, 0.03);
    }}

    .download-link {{
      width: 100%;
      margin-top: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 0.82rem;
    }}

    .notice {{
      margin-bottom: 16px;
      border-radius: 16px;
      padding: 14px 16px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.03);
      color: var(--muted);
    }}

    .notice.error {{
      border-color: rgba(255, 107, 107, 0.28);
      background: rgba(255, 107, 107, 0.10);
      color: #ffd9d9;
    }}

    .metric-grid, .detail-grid, .chart-grid {{
      display: grid;
      gap: 16px;
      margin-bottom: 18px;
    }}

    .metric-grid {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }}

    .detail-grid {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }}

    .metric-card {{
      padding: 18px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: var(--panel-soft);
    }}

    .metric-card.good {{
      border-color: rgba(65, 211, 146, 0.24);
      box-shadow: inset 0 0 0 1px rgba(65, 211, 146, 0.08);
    }}

    .metric-card.warning {{
      border-color: rgba(255, 209, 102, 0.24);
      box-shadow: inset 0 0 0 1px rgba(255, 209, 102, 0.08);
    }}

    .metric-card.critical {{
      border-color: rgba(255, 107, 107, 0.30);
      box-shadow: inset 0 0 0 1px rgba(255, 107, 107, 0.08);
    }}

    .metric-label {{
      color: var(--muted);
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      margin-bottom: 12px;
    }}

    .metric-value {{
      font-size: clamp(1.1rem, 1.5vw, 1.7rem);
      line-height: 1.15;
      word-break: break-word;
    }}

    .interpretation {{
      padding: 18px 20px;
      margin-bottom: 18px;
    }}

    .interpretation p {{
      margin: 10px 0 0;
      color: var(--text);
      line-height: 1.7;
    }}

    .chart-grid {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}

    .chart-panel {{
      padding: 16px;
    }}

    .chart-panel h3, .table-panel h3 {{
      margin-bottom: 12px;
      font-size: 1.25rem;
    }}

    .table-panel {{
      padding: 18px;
    }}

    .table-wrap {{
      overflow: auto;
      border-radius: 16px;
      border: 1px solid var(--line);
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      background: rgba(7, 11, 15, 0.94);
      font-size: 0.88rem;
    }}

    thead {{
      background: rgba(143, 179, 201, 0.08);
    }}

    th, td {{
      padding: 12px 10px;
      border-bottom: 1px solid rgba(112, 140, 167, 0.14);
      text-align: left;
      white-space: nowrap;
    }}

    tbody tr:nth-child(even) {{
      background: rgba(255, 255, 255, 0.02);
    }}

    .footer-note {{
      margin-top: 14px;
      color: var(--muted);
      line-height: 1.7;
      font-size: 0.92rem;
    }}

    @media (max-width: 1080px) {{
      .hero,
      .chart-grid,
      form,
      .metric-grid,
      .detail-grid {{
        grid-template-columns: 1fr 1fr;
      }}
    }}

    @media (max-width: 760px) {{
      .shell {{
        width: min(100% - 20px, 100%);
        padding-top: 18px;
      }}

      .hero,
      .chart-grid,
      form,
      .metric-grid,
      .detail-grid {{
        grid-template-columns: 1fr;
      }}

      .hero-copy,
      .hero-aside,
      .form-panel,
      .table-panel,
      .interpretation {{
        padding: 18px;
      }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <div class="panel hero-copy">
        <div class="eyebrow">FalconEye // Vercel Flight Diagnostics</div>
        <h1>Tactical Engine Analytics, now with a real Vercel route.</h1>
        <p>
          This deployment keeps the engine-modeling and anomaly pipeline from FalconEye,
          but renders it through a Flask endpoint that Vercel can actually serve at <code>/</code>.
        </p>
      </div>
      <aside class="panel hero-aside">
        <div class="status-pill {status_tone}">
          <span class="status-dot"></span>
          <span>{html.escape(status_label)}</span>
        </div>
        <div>
          <div class="eyebrow">Source</div>
          <div>{html.escape(source_label)}</div>
        </div>
        <div>
          <div class="eyebrow">Upload State</div>
          <div>{html.escape(upload_note)}</div>
        </div>
      </aside>
    </section>

    <section class="panel form-panel">
      <h2 style="margin-bottom: 18px;">Mission Controls</h2>
      {error_block}
      <form method="post" enctype="multipart/form-data">
        <label>Telemetry CSV
          <input type="file" name="telemetry_csv" accept=".csv">
        </label>
        <label>Telemetry Samples
          <input type="number" name="num_points" min="200" max="2000" value="{num_points}">
        </label>
        <label>Anomaly Threshold
          <input type="number" name="anomaly_threshold" min="2.0" max="5.0" step="0.1" value="{anomaly_threshold:.1f}">
        </label>
        <label>Base Throttle
          <input type="number" name="base_throttle" min="0.10" max="0.95" step="0.01" value="{base_throttle:.2f}">
        </label>
        <label>Throttle Variation
          <input type="number" name="throttle_variation" min="0.01" max="0.40" step="0.01" value="{throttle_variation:.2f}">
        </label>
        <label>Streaming Chunk
          <input type="number" name="stream_chunk" min="10" max="250" value="{stream_chunk}">
        </label>
        <div class="actions">
          <button type="submit">Run Diagnostics</button>
          <a class="ghost-link" href="/">Reset</a>
        </div>
      </form>
      <div class="footer-note">
        Uploading a CSV overrides the synthetic controls for that request. The Streamlit-only 3D digital twin is intentionally left out here so the Vercel deployment stays routable and lightweight.
      </div>
      {download_html}
    </section>

    <section class="metric-grid">
      {metrics_html}
    </section>

    <section class="detail-grid">
      {details_html}
    </section>

    <section class="panel interpretation">
      <div class="eyebrow">System Interpretation</div>
      <p>{html.escape(interpretation)}</p>
    </section>

    <section class="chart-grid">
      <article class="panel chart-panel">
        <h3>Thermal Envelope</h3>
        {thermal_chart_html}
      </article>
      <article class="panel chart-panel">
        <h3>Diagnostics and Load</h3>
        {diagnostics_chart_html}
      </article>
    </section>

    <section class="panel table-panel">
      <h3>Processed Telemetry</h3>
      <div class="table-wrap">
        {table_html}
      </div>
      <div class="footer-note">
        The table shows the latest 60 rows after normalization, chunk processing, and derived anomaly feature generation.
      </div>
    </section>
  </main>
</body>
</html>"""


@app.get("/api/health")
def health() -> Response:
    return jsonify({"status": "ok", "app": "falconeye-vercel", "runtime": "flask"})


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status=204)


@app.route("/", methods=["GET", "POST"])
def index() -> Response:
    num_points = _coerce_int(request.values.get("num_points"), DEFAULT_NUM_POINTS, 200, 2000)
    anomaly_threshold = _coerce_float(request.values.get("anomaly_threshold"), DEFAULT_ANOMALY_THRESHOLD, 2.0, 5.0)
    base_throttle = _coerce_float(request.values.get("base_throttle"), DEFAULT_BASE_THROTTLE, 0.10, 0.95)
    throttle_variation = _coerce_float(request.values.get("throttle_variation"), DEFAULT_THROTTLE_VARIATION, 0.01, 0.40)
    stream_chunk = _coerce_int(request.values.get("stream_chunk"), DEFAULT_STREAM_CHUNK, 10, 250)

    upload = request.files.get("telemetry_csv")
    upload_name = ""
    if upload is not None and upload.filename:
        upload_name = upload.filename.strip()

    error_message = None

    try:
        if upload_name:
            raw_data = pd.read_csv(upload)
            data, data_quality = process_uploaded_telemetry(raw_data, stream_chunk=stream_chunk)
            source_label = "UPLOADED CSV"
            upload_note = upload_name
            export_name = build_processed_export_name(upload_name)
        else:
            data, data_quality = generate_synthetic_telemetry(num_points, base_throttle, throttle_variation)
            source_label = "ENGINE MODEL"
            upload_note = "Synthetic profile"
            export_name = build_processed_export_name(None)
    except Exception as exc:
        error_message = f"CSV upload could not be processed: {exc}"
        data, data_quality = generate_synthetic_telemetry(num_points, base_throttle, throttle_variation)
        source_label = "ENGINE MODEL (FALLBACK)"
        upload_note = "Synthetic fallback"
        export_name = build_processed_export_name(None)

    data = build_live_features(data, anomaly_threshold=anomaly_threshold)
    anomalies = data[data["anomaly_score"] > anomaly_threshold]
    latest = data.iloc[-1]
    quality_label, sample_rate_label, missing_label, inferred_label = format_quality_badge(data_quality)
    interpretation = system_interpretation(latest)

    status_label = "CRITICAL ALERT" if latest["risk_level"] == "Critical" else "WARNING WATCH" if latest["risk_level"] == "Warning" else "STABLE TRACK"
    status_tone = _tone_for_risk(str(latest["risk_level"]))

    metrics_html = "".join(
        [
            _metric_card("Total Samples", str(len(data))),
            _metric_card("Total Anomalies", str(len(anomalies)), "warning" if len(anomalies) else "good"),
            _metric_card("System Status", "WARNING" if len(anomalies) >= len(data) * 0.1 else "STABLE", status_tone if len(anomalies) else "good"),
            _metric_card("Data Source", source_label),
            _metric_card("Risk Level", str(latest["risk_level"]).upper(), status_tone),
            _metric_card("Model Confidence", f"{latest['model_confidence_pct']:.1f}%", "good"),
            _metric_card("Primary Reason", str(latest["primary_reason"]).replace("_", " ").upper()),
            _metric_card("Reason Codes", str(latest["reason_codes"])),
        ]
    )

    details_html = "".join(
        [
            _metric_card("Data Quality", quality_label, "warning" if quality_label in {"WARNING", "POOR"} else "good"),
            _metric_card("Sample Rate", sample_rate_label),
            _metric_card("Missing Fields", missing_label),
            _metric_card("Inferred Fields", inferred_label),
            _metric_card("RPM", f"{latest['rpm']:.0f}"),
            _metric_card("EGT", f"{latest['engine_temp']:.1f} C", status_tone),
            _metric_card("Vibration", f"{latest['vibration']:.3f}"),
            _metric_card("Efficiency", f"{latest['efficiency']:.1f}%", "good"),
        ]
    )

    thermal_chart_html = to_html(
        _build_thermal_figure(data),
        include_plotlyjs="cdn",
        full_html=False,
        config={"displayModeBar": False, "responsive": True},
    )
    diagnostics_chart_html = to_html(
        _build_diagnostics_figure(data, anomaly_threshold=anomaly_threshold),
        include_plotlyjs=False,
        full_html=False,
        config={"displayModeBar": False, "responsive": True},
    )
    table_html = data[TABLE_COLUMNS].tail(60).to_html(index=False, border=0, classes="telemetry-table")

    csv_bytes = dataframe_to_csv_bytes(data)
    if len(csv_bytes) <= MAX_EMBEDDED_DOWNLOAD_BYTES:
        download_b64 = base64.b64encode(csv_bytes).decode("ascii")
        download_html = (
            f"<a class='download-link' href='data:text/csv;base64,{download_b64}' "
            f"download='{html.escape(export_name, quote=True)}'>Download Processed CSV</a>"
        )
    else:
        download_html = (
            "<div class='notice'>Processed CSV is too large to embed directly in stateless Vercel mode. "
            "Reduce the sample count or upload a smaller file to enable browser download.</div>"
        )

    return Response(
        _render_page(
            metrics_html=metrics_html,
            details_html=details_html,
            thermal_chart_html=thermal_chart_html,
            diagnostics_chart_html=diagnostics_chart_html,
            table_html=table_html,
            interpretation=interpretation,
            status_label=status_label,
            status_tone=status_tone,
            source_label=source_label,
            upload_note=upload_note,
            error_message=error_message,
            download_html=download_html,
            num_points=num_points,
            anomaly_threshold=anomaly_threshold,
            base_throttle=base_throttle,
            throttle_variation=throttle_variation,
            stream_chunk=stream_chunk,
        ),
        mimetype="text/html",
    )
