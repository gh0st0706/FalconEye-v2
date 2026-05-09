import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

try:
    from sklearn.ensemble import IsolationForest

    SKLEARN_AVAILABLE = True
except ImportError:
    IsolationForest = None
    SKLEARN_AVAILABLE = False


HUD_BG = "#020402"
HUD_PANEL = "#07110A"
HUD_GREEN = "#7CFF6B"
HUD_GRID = "#16391A"
HUD_CYAN = "#71E6FF"
HUD_AMBER = "#FFB347"
HUD_RED = "#FF5A36"
RESERVED_COLUMNS = {
    "anomaly_score",
    "is_anomaly",
    "anomaly_label",
    "event_tag",
    "maintenance_score",
}


st.set_page_config(page_title="FalconEye Telemetry Console", layout="wide")


st.markdown(
    f"""
<style>
:root {{
    --hud-bg: {HUD_BG};
    --hud-panel: {HUD_PANEL};
    --hud-green: {HUD_GREEN};
    --hud-grid: {HUD_GRID};
    --hud-cyan: {HUD_CYAN};
    --hud-amber: {HUD_AMBER};
    --hud-red: {HUD_RED};
}}

.stApp {{
    background:
        radial-gradient(circle at top left, rgba(124, 255, 107, 0.08), transparent 32%),
        linear-gradient(180deg, #020402 0%, #010201 100%);
    color: var(--hud-green);
}}

html, body, [class*="css"] {{
    font-family: Consolas, "Lucida Console", monospace;
    color: var(--hud-green);
}}

h1, h2, h3 {{
    color: var(--hud-green);
    letter-spacing: 0.14rem;
}}

section[data-testid="stSidebar"] {{
    background:
        linear-gradient(180deg, rgba(8, 18, 10, 0.98), rgba(3, 8, 5, 0.98));
    border-right: 1px solid rgba(124, 255, 107, 0.35);
}}

div[data-testid="metric-container"] {{
    background: rgba(6, 14, 8, 0.92);
    border: 1px solid rgba(124, 255, 107, 0.28);
    padding: 12px 14px;
}}

div[data-testid="metric-container"] label {{
    color: rgba(124, 255, 107, 0.78);
}}

.stButton > button,
.stDownloadButton > button {{
    background-color: transparent;
    color: var(--hud-green);
    border: 1px solid rgba(124, 255, 107, 0.45);
    border-radius: 0;
}}

div, button {{
    border-radius: 0 !important;
}}

.block-container {{
    padding-top: 1.5rem;
}}

.hud-panel {{
    background: linear-gradient(180deg, rgba(7, 17, 10, 0.95), rgba(2, 6, 4, 0.95));
    border: 1px solid rgba(124, 255, 107, 0.22);
    padding: 0.9rem 1rem;
    margin-bottom: 1rem;
}}

.hud-kicker {{
    color: rgba(124, 255, 107, 0.76);
    font-size: 0.78rem;
    letter-spacing: 0.18rem;
    text-transform: uppercase;
}}

.hud-title {{
    margin-top: 0.2rem;
    margin-bottom: 0.3rem;
    font-size: 2rem;
}}

.hud-muted {{
    color: rgba(124, 255, 107, 0.72);
}}

.hud-badge {{
    display: inline-block;
    margin-right: 0.5rem;
    margin-top: 0.3rem;
    padding: 0.2rem 0.5rem;
    border: 1px solid rgba(124, 255, 107, 0.3);
}}

hr {{
    border: 1px solid rgba(124, 255, 107, 0.25);
}}

[data-testid="stDataFrame"] {{
    border: 1px solid rgba(124, 255, 107, 0.22);
}}
</style>
""",
    unsafe_allow_html=True,
)


def format_signal_name(column_name: str) -> str:
    return column_name.replace("_", " ").upper()


def format_signal_title(column_name: str) -> str:
    return column_name.replace("_", " ").title()


@st.cache_data(show_spinner=False)
def generate_sample_telemetry(num_points: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time = np.arange(num_points)

    altitude = 28000 + np.sin(time / 42) * 1100 + rng.normal(0, 120, num_points)
    airspeed = 440 + np.sin(time / 28) * 16 + rng.normal(0, 3.8, num_points)
    engine_temp = 612 + np.sin(time / 18) * 9 + (airspeed - 440) * 0.08 + rng.normal(0, 3, num_points)
    fuel_flow = 2750 + np.sin(time / 22) * 90 + (engine_temp - 610) * 2.4 + rng.normal(0, 30, num_points)
    vibration = 1.85 + np.sin(time / 14) * 0.08 + rng.normal(0, 0.035, num_points)
    oil_pressure = 72 - np.sin(time / 21) * 2.2 + rng.normal(0, 0.75, num_points)

    event_tag = np.array(["nominal"] * num_points, dtype=object)
    event_count = max(5, num_points // 130)

    for _ in range(event_count):
        start = int(rng.integers(10, max(20, num_points - 10)))
        end = min(num_points, start + int(rng.integers(3, 8)))
        segment = slice(start, end)
        event_type = rng.choice(["thermal", "compressor", "lubrication", "energy"])

        if event_type == "thermal":
            engine_temp[segment] += rng.uniform(18, 34)
            fuel_flow[segment] += rng.uniform(120, 220)
            vibration[segment] += rng.uniform(0.12, 0.24)
            oil_pressure[segment] -= rng.uniform(4, 8)
        elif event_type == "compressor":
            airspeed[segment] -= rng.uniform(18, 36)
            engine_temp[segment] += rng.uniform(9, 18)
            vibration[segment] += rng.uniform(0.08, 0.18)
            altitude[segment] -= rng.uniform(350, 850)
        elif event_type == "lubrication":
            oil_pressure[segment] -= rng.uniform(8, 15)
            engine_temp[segment] += rng.uniform(12, 22)
            vibration[segment] += rng.uniform(0.16, 0.28)
            fuel_flow[segment] += rng.uniform(40, 90)
        else:
            altitude[segment] -= rng.uniform(700, 1600)
            airspeed[segment] -= rng.uniform(25, 48)
            fuel_flow[segment] += rng.uniform(90, 160)
            vibration[segment] += rng.uniform(0.05, 0.12)

        event_tag[segment] = event_type

    data = pd.DataFrame(
        {
            "time": time,
            "altitude": altitude.round(2),
            "airspeed": airspeed.round(2),
            "engine_temp": engine_temp.round(2),
            "fuel_flow": fuel_flow.round(2),
            "vibration": vibration.round(3),
            "oil_pressure": oil_pressure.round(2),
            "event_tag": event_tag,
        }
    )
    return data


def load_uploaded_data(uploaded_file) -> tuple[pd.DataFrame, str]:
    data = pd.read_csv(uploaded_file).dropna(how="all").reset_index(drop=True)
    if data.empty:
        raise ValueError("The uploaded CSV is empty.")

    time_column = None
    preferred_time_names = ["timestamp", "time", "datetime", "date", "mission_time"]
    lower_lookup = {column.lower(): column for column in data.columns}

    for candidate in preferred_time_names:
        if candidate in lower_lookup:
            time_column = lower_lookup[candidate]
            break

    if time_column is None:
        time_column = "sample"
        data.insert(0, time_column, np.arange(len(data)))
    else:
        parsed_time = pd.to_datetime(data[time_column], errors="coerce")
        if parsed_time.notna().sum() >= len(data) * 0.6:
            data[time_column] = parsed_time

    for column in data.columns:
        if column == time_column:
            continue
        if pd.api.types.is_numeric_dtype(data[column]):
            continue
        converted = pd.to_numeric(data[column], errors="coerce")
        if converted.notna().sum() >= len(data) * 0.8:
            data[column] = converted

    return data, time_column


def get_sensor_columns(data: pd.DataFrame, time_column: str) -> list[str]:
    sensor_columns = [
        column
        for column in data.columns
        if column != time_column
        and column.lower() not in RESERVED_COLUMNS
        and pd.api.types.is_numeric_dtype(data[column])
    ]
    if not sensor_columns:
        fallback_columns = [
            column for column in data.columns if column != time_column and pd.api.types.is_numeric_dtype(data[column])
        ]
        sensor_columns = fallback_columns
    return sensor_columns


def classify_severity(score: float, threshold: float) -> str:
    if score < threshold:
        return "NOMINAL"
    if score < threshold + 0.75:
        return "ADVISORY"
    if score < threshold + 1.5:
        return "WARNING"
    return "CRITICAL"


def build_reason(primary_signal: str, signed_score: float, contributors: str, source: str) -> str:
    trend = "running high" if signed_score >= 0 else "running low"
    source_text = {
        "RULE": "exceeded the rolling statistical baseline",
        "AI": "was surfaced by the multivariate AI detector",
        "RULE + AI": "was confirmed by both rule-based and AI detectors",
    }.get(source, "deviated from the expected baseline")
    return f"{format_signal_title(primary_signal)} is {trend} and {source_text}. Drivers: {contributors}."


def detect_anomalies(
    data: pd.DataFrame,
    sensor_columns: list[str],
    rolling_window: int,
    z_threshold: float,
    detection_mode: str,
    contamination: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    signal_frame = data[sensor_columns].apply(pd.to_numeric, errors="coerce")
    signal_frame = signal_frame.interpolate(limit_direction="both")
    signal_frame = signal_frame.fillna(signal_frame.median(numeric_only=True)).fillna(0)

    min_periods = max(5, rolling_window // 3)
    rolling_mean = signal_frame.rolling(window=rolling_window, min_periods=min_periods).mean()
    rolling_std = signal_frame.rolling(window=rolling_window, min_periods=min_periods).std(ddof=0)
    rolling_std = rolling_std.replace(0, np.nan)

    z_scores = ((signal_frame - rolling_mean) / rolling_std).replace([np.inf, -np.inf], np.nan).fillna(0)
    abs_z_scores = z_scores.abs()

    abs_values = abs_z_scores.to_numpy()
    signed_values = z_scores.to_numpy()
    sensor_names = np.array(sensor_columns)
    dominant_index = abs_values.argmax(axis=1)
    row_index = np.arange(len(data))

    primary_signal = pd.Series(sensor_names[dominant_index], index=data.index)
    max_z_score = pd.Series(abs_values[row_index, dominant_index], index=data.index).fillna(0)
    signed_primary_score = pd.Series(signed_values[row_index, dominant_index], index=data.index).fillna(0)
    rule_anomaly = max_z_score >= z_threshold

    ml_anomaly = pd.Series(False, index=data.index)
    if detection_mode == "Hybrid AI" and SKLEARN_AVAILABLE and len(data) >= 40 and len(sensor_columns) >= 2:
        scaled = (signal_frame - signal_frame.mean()) / signal_frame.std(ddof=0).replace(0, 1)
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=250,
        )
        predictions = model.fit_predict(scaled.fillna(0))
        ml_anomaly = pd.Series(predictions == -1, index=data.index)

    combined_anomaly = rule_anomaly.copy()
    if detection_mode == "Hybrid AI":
        combined_anomaly = rule_anomaly | ml_anomaly

    source = np.where(
        rule_anomaly & ml_anomaly,
        "RULE + AI",
        np.where(rule_anomaly, "RULE", np.where(ml_anomaly, "AI", "NOMINAL")),
    )

    contributors = []
    for row_position in range(len(data)):
        strongest = np.argsort(abs_values[row_position])[::-1][:3]
        driver_parts = []
        for column_position in strongest:
            score = abs_values[row_position, column_position]
            if score < max(1.0, z_threshold * 0.4):
                continue
            direction = "high" if signed_values[row_position, column_position] >= 0 else "low"
            driver_parts.append(
                f"{format_signal_title(sensor_names[column_position])} {direction} ({score:.1f} sigma)"
            )
        contributors.append(", ".join(driver_parts) if driver_parts else "No dominant driver")

    severity_scores = max_z_score.copy()
    severity_scores[(ml_anomaly) & (severity_scores < z_threshold)] = z_threshold + 0.25
    severity = severity_scores.apply(lambda score: classify_severity(score, z_threshold))
    severity[~combined_anomaly] = "NOMINAL"

    enriched = data.copy()
    enriched["primary_signal"] = primary_signal
    enriched["primary_signal_label"] = enriched["primary_signal"].map(format_signal_title)
    enriched["max_z_score"] = max_z_score.round(2)
    enriched["signed_primary_score"] = signed_primary_score.round(2)
    enriched["rule_anomaly"] = rule_anomaly
    enriched["ml_anomaly"] = ml_anomaly
    enriched["is_anomaly"] = combined_anomaly
    enriched["anomaly_source"] = source
    enriched["severity"] = severity
    enriched["contributors"] = contributors
    enriched["event_reason"] = [
        build_reason(primary_signal.iloc[idx], signed_primary_score.iloc[idx], contributors[idx], source[idx])
        if combined_anomaly.iloc[idx]
        else "Within normal operating envelope."
        for idx in range(len(enriched))
    ]

    return enriched, abs_z_scores


def build_signal_figure(data: pd.DataFrame, analyzed: pd.DataFrame, time_column: str, selected_signals: list[str]) -> go.Figure:
    figure = make_subplots(
        rows=len(selected_signals),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=[format_signal_title(signal) for signal in selected_signals],
    )

    anomalies = analyzed[analyzed["is_anomaly"]]

    for position, signal in enumerate(selected_signals, start=1):
        figure.add_trace(
            go.Scatter(
                x=data[time_column],
                y=data[signal],
                mode="lines",
                name=format_signal_name(signal),
                line=dict(color=HUD_GREEN, width=1.8),
                showlegend=False,
            ),
            row=position,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=anomalies[time_column],
                y=anomalies[signal],
                mode="markers",
                name="ANOMALY",
                marker=dict(color=HUD_RED, size=8, symbol="x"),
                showlegend=position == 1,
            ),
            row=position,
            col=1,
        )
        figure.update_yaxes(
            title_text=format_signal_name(signal),
            gridcolor=HUD_GRID,
            zeroline=False,
            row=position,
            col=1,
        )

    figure.update_xaxes(
        title_text=format_signal_name(time_column),
        gridcolor=HUD_GRID,
        zeroline=False,
        row=len(selected_signals),
        col=1,
    )
    figure.update_layout(
        height=250 * len(selected_signals) + 80,
        paper_bgcolor=HUD_BG,
        plot_bgcolor=HUD_BG,
        font=dict(color=HUD_GREEN, family="Consolas"),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", y=1.04, x=1, xanchor="right"),
    )
    return figure


def build_risk_figure(analyzed: pd.DataFrame, time_column: str, z_threshold: float) -> go.Figure:
    anomaly_colors = analyzed["severity"].map(
        {
            "NOMINAL": HUD_GREEN,
            "ADVISORY": HUD_AMBER,
            "WARNING": HUD_AMBER,
            "CRITICAL": HUD_RED,
        }
    )

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=analyzed[time_column],
            y=analyzed["max_z_score"],
            mode="lines",
            name="MAX Z-SCORE",
            line=dict(color=HUD_CYAN, width=2),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=analyzed.loc[analyzed["is_anomaly"], time_column],
            y=analyzed.loc[analyzed["is_anomaly"], "max_z_score"],
            mode="markers",
            name="ALERT",
            marker=dict(
                color=anomaly_colors[analyzed["is_anomaly"]],
                size=10,
                symbol="diamond",
                line=dict(color=HUD_BG, width=1),
            ),
            text=analyzed.loc[analyzed["is_anomaly"], "event_reason"],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    figure.add_hline(
        y=z_threshold,
        line_dash="dash",
        line_color=HUD_AMBER,
        annotation_text="Alert threshold",
        annotation_position="top left",
    )
    figure.update_layout(
        paper_bgcolor=HUD_BG,
        plot_bgcolor=HUD_BG,
        font=dict(color=HUD_GREEN, family="Consolas"),
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(title=format_signal_name(time_column), gridcolor=HUD_GRID, zeroline=False),
        yaxis=dict(title="MAX Z-SCORE", gridcolor=HUD_GRID, zeroline=False),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    return figure


def build_health_gauge(health_score: int) -> go.Figure:
    bar_color = HUD_GREEN if health_score >= 75 else HUD_AMBER if health_score >= 55 else HUD_RED
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=health_score,
            title={"text": "MISSION HEALTH"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": HUD_GREEN},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 40], "color": "#2C0F08"},
                    {"range": [40, 70], "color": "#3D270C"},
                    {"range": [70, 100], "color": "#0D2A12"},
                ],
                "threshold": {"line": {"color": "#F1F1F1", "width": 2}, "value": 70},
            },
        )
    )
    figure.update_layout(
        height=280,
        paper_bgcolor=HUD_BG,
        font=dict(color=HUD_GREEN, family="Consolas"),
        margin=dict(l=20, r=20, t=35, b=20),
    )
    return figure


def build_driver_chart(analyzed: pd.DataFrame) -> go.Figure:
    anomalies = analyzed[analyzed["is_anomaly"]]
    driver_counts = anomalies["primary_signal_label"].value_counts().sort_values(ascending=True)

    figure = go.Figure()
    if driver_counts.empty:
        figure.add_annotation(
            text="No alert-driving signals in view",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color=HUD_GREEN),
        )
    else:
        figure.add_trace(
            go.Bar(
                x=driver_counts.values,
                y=driver_counts.index,
                orientation="h",
                marker=dict(color=HUD_GREEN),
                name="Dominant driver",
            )
        )

    figure.update_layout(
        height=320,
        paper_bgcolor=HUD_BG,
        plot_bgcolor=HUD_BG,
        font=dict(color=HUD_GREEN, family="Consolas"),
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(title="ALERT COUNT", gridcolor=HUD_GRID, zeroline=False),
        yaxis=dict(title="", gridcolor=HUD_GRID, zeroline=False),
        showlegend=False,
    )
    return figure


st.markdown(
    """
<div class="hud-panel">
    <div class="hud-kicker">Tactical Telemetry Console</div>
    <div class="hud-title">FALCONEYE // FLIGHT DIAGNOSTIC SYSTEM</div>
    <div class="hud-muted">
        Multi-sensor anomaly detection for engine health, flight energy, and mission performance.
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.sidebar.header("MISSION PARAMETERS")

data_source = st.sidebar.radio("Data source", ["Sample telemetry", "Upload CSV"], index=0)

sample_count = st.sidebar.slider("Telemetry samples", 240, 2400, 720, step=120)
sample_seed = st.sidebar.number_input("Scenario seed", min_value=0, max_value=9999, value=42, step=1)

if SKLEARN_AVAILABLE:
    detection_options = ["Rolling Z-Score", "Hybrid AI"]
else:
    detection_options = ["Rolling Z-Score"]

detection_mode = st.sidebar.selectbox("Detection mode", detection_options)
rolling_window = st.sidebar.slider("Rolling baseline window", 12, 120, 36, step=4)
z_threshold = st.sidebar.slider("Alert threshold (sigma)", 2.0, 5.5, 3.0, step=0.1)
contamination = st.sidebar.slider("AI detector sensitivity", 0.01, 0.20, 0.05, step=0.01)

uploaded_file = None
if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Telemetry CSV", type=["csv"])
    with st.sidebar.expander("Expected CSV shape"):
        st.write("Recommended columns: `time` or `timestamp`, plus numeric telemetry such as:")
        st.write("`engine_temp`, `fuel_flow`, `vibration`, `oil_pressure`, `altitude`, `airspeed`")

if not SKLEARN_AVAILABLE:
    st.sidebar.caption("Install scikit-learn to enable Hybrid AI mode.")

if data_source == "Upload CSV" and uploaded_file is not None:
    try:
        telemetry, time_column = load_uploaded_data(uploaded_file)
        source_note = f"Live dataset: {uploaded_file.name}"
    except ValueError as error:
        st.error(str(error))
        st.stop()
elif data_source == "Upload CSV":
    telemetry = generate_sample_telemetry(sample_count, int(sample_seed))
    time_column = "time"
    source_note = "Sample telemetry fallback while waiting for an uploaded CSV"
else:
    telemetry = generate_sample_telemetry(sample_count, int(sample_seed))
    time_column = "time"
    source_note = "Synthetic mission profile"

sensor_columns = get_sensor_columns(telemetry, time_column)
if not sensor_columns:
    st.error("FalconEye could not find any numeric telemetry channels to analyze.")
    st.stop()

selected_signals = st.sidebar.multiselect(
    "Signals to display",
    options=sensor_columns,
    default=sensor_columns[: min(4, len(sensor_columns))],
)
if not selected_signals:
    selected_signals = sensor_columns[: min(4, len(sensor_columns))]

analyzed, z_matrix = detect_anomalies(
    telemetry,
    sensor_columns=sensor_columns,
    rolling_window=rolling_window,
    z_threshold=z_threshold,
    detection_mode=detection_mode,
    contamination=contamination,
)

anomalies = analyzed[analyzed["is_anomaly"]].copy()
anomaly_rate = len(anomalies) / max(len(analyzed), 1)
critical_count = int((anomalies["severity"] == "CRITICAL").sum())
recent_window = max(12, len(analyzed) // 10)
recent_rate = float(analyzed.tail(recent_window)["is_anomaly"].mean())
max_score = float(analyzed["max_z_score"].max())

health_score = int(np.clip(100 - (anomaly_rate * 420 + critical_count * 6 + max_score * 2.5), 5, 100))
if critical_count > 0 or recent_rate >= 0.18:
    system_status = "WARNING"
elif anomaly_rate >= 0.05:
    system_status = "ADVISORY"
else:
    system_status = "STABLE"

dominant_risk = anomalies["primary_signal_label"].mode().iloc[0] if not anomalies.empty else "Nominal envelope"

st.markdown(
    f"""
<div class="hud-panel">
    <span class="hud-badge">SOURCE // {source_note}</span>
    <span class="hud-badge">DETECTOR // {detection_mode}</span>
    <span class="hud-badge">SENSORS // {len(sensor_columns)}</span>
</div>
""",
    unsafe_allow_html=True,
)

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("MISSION HEALTH", f"{health_score}/100")
metric_2.metric("ALERTS DETECTED", len(anomalies), f"{anomaly_rate:.1%} of samples")
metric_3.metric("SYSTEM STATUS", system_status, f"{critical_count} critical")
metric_4.metric("DOMINANT RISK", dominant_risk)

left_column, right_column = st.columns([1.9, 1.1])

with left_column:
    st.markdown("### Telemetry Monitor")
    st.plotly_chart(
        build_signal_figure(telemetry, analyzed, time_column, selected_signals),
        width="stretch",
        theme=None,
    )

    st.markdown("### Risk Timeline")
    st.plotly_chart(
        build_risk_figure(analyzed, time_column, z_threshold),
        width="stretch",
        theme=None,
    )

with right_column:
    st.markdown("### Health Gauge")
    st.plotly_chart(build_health_gauge(health_score), width="stretch", theme=None)

    st.markdown("### Alert Drivers")
    st.plotly_chart(build_driver_chart(analyzed), width="stretch", theme=None)

sensor_summary = (
    z_matrix.loc[analyzed["is_anomaly"], sensor_columns].mean().sort_values(ascending=False).round(2)
    if not anomalies.empty
    else pd.Series(dtype=float)
)

summary_column, table_column = st.columns([1.1, 1.9])

with summary_column:
    st.markdown("### Operator Summary")
    st.write(f"`{system_status}` posture with `{len(anomalies)}` alert samples across `{len(sensor_columns)}` monitored channels.")
    st.write(f"Most stressed subsystem: `{dominant_risk}`.")
    st.write(f"Peak deviation reached `{max_score:.2f}` sigma against the rolling baseline.")
    if detection_mode == "Hybrid AI":
        hybrid_count = int(analyzed["ml_anomaly"].sum())
        st.write(f"AI detector flagged `{hybrid_count}` samples for multivariate drift review.")

    st.markdown("### Highest-Pressure Signals")
    if sensor_summary.empty:
        st.write("No elevated signals detected in the current window.")
    else:
        pressure_table = sensor_summary.rename("mean_alert_z_score").reset_index()
        pressure_table.columns = ["signal", "mean_alert_z_score"]
        pressure_table["signal"] = pressure_table["signal"].map(format_signal_title)
        st.dataframe(pressure_table, width="stretch", hide_index=True)

with table_column:
    st.markdown("### Alert Event Log")
    if anomalies.empty:
        st.success("No anomalies crossed the current detection thresholds.")
    else:
        event_columns = [time_column, "severity", "primary_signal_label", "max_z_score", "anomaly_source", "contributors"]
        event_log = anomalies[event_columns].copy().rename(
            columns={
                time_column: format_signal_title(time_column),
                "severity": "Severity",
                "primary_signal_label": "Primary Signal",
                "max_z_score": "Max Z-Score",
                "anomaly_source": "Detection Source",
                "contributors": "Contributors",
            }
        )
        st.dataframe(event_log, width="stretch", hide_index=True)

        export_columns = [time_column] + sensor_columns + [
            "severity",
            "primary_signal_label",
            "max_z_score",
            "anomaly_source",
            "contributors",
            "event_reason",
        ]
        export_data = anomalies[export_columns].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download alert log",
            data=export_data,
            file_name="falconeye_alert_log.csv",
            mime="text/csv",
        )

st.markdown("### Detection Notes")
notes_left, notes_right = st.columns(2)

with notes_left:
    st.write("Rolling Z-Score compares each sensor against a moving baseline to catch sudden deviations.")
    st.write("Hybrid AI adds Isolation Forest to surface multivariate drift that single-sensor thresholds can miss.")

with notes_right:
    st.write("Uploaded CSVs should include a `time` or `timestamp` column when available.")
    st.write("FalconEye automatically uses all numeric telemetry columns except reserved anomaly labels.")

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("FALCONEYE TELEMETRY CONSOLE // READY")
