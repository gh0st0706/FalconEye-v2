# FalconEye

FalconEye is a Streamlit-based flight telemetry diagnostics dashboard for exploring aircraft health signals, surfacing anomalies, and reviewing alert drivers in a cockpit-style interface.

## What It Does

- Monitors multiple telemetry channels instead of a single synthetic signal
- Supports sample mission data and uploaded CSV telemetry
- Detects anomalies with rolling z-score logic
- Optionally adds Isolation Forest for multivariate drift detection
- Highlights alert severity, dominant signal, and contributing sensors
- Exports an alert log for follow-up analysis

## Telemetry Channels

The built-in sample mission includes:

- `altitude`
- `airspeed`
- `engine_temp`
- `fuel_flow`
- `vibration`
- `oil_pressure`

Uploaded CSVs can use any numeric telemetry columns. FalconEye will automatically analyze all numeric channels except reserved anomaly label fields.

## CSV Input

Recommended columns:

- `time` or `timestamp`
- one or more numeric telemetry columns such as `engine_temp`, `fuel_flow`, `vibration`, `oil_pressure`, `altitude`, `airspeed`

If no time column is present, FalconEye creates a `sample` index automatically.

## Detection Modes

### Rolling Z-Score

Each signal is compared against a rolling baseline. Samples that exceed the configured sigma threshold are flagged as anomalies.

### Hybrid AI

If `scikit-learn` is installed, FalconEye can combine rolling z-score detection with Isolation Forest to catch multivariate drift patterns that do not always appear as a large spike in a single channel.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Files

- `app.py` - Streamlit app
- `requirements.txt` - Python dependencies
- `README.md` - project guide

## Next Good Extensions

- live streaming telemetry from a socket or message bus
- persistent alert history and mission replay
- subsystem-specific thresholds
- maintenance recommendations and incident classification
- authentication and multi-user mission review
