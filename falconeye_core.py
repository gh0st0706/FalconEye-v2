from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine import EngineStateModel
from stream_processor import (
    OPTIONAL_NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    StreamingTelemetryProcessor,
    normalize_telemetry_frame,
)


def audit_telemetry_frame(raw_df: pd.DataFrame, inferred_fields: list[str]) -> dict:
    normalized = {col.strip().lower(): col for col in raw_df.columns}
    missing_required = [col for col in REQUIRED_COLUMNS if col != "time" and col not in normalized]
    optional_missing = [col for col in OPTIONAL_NUMERIC_COLUMNS if col not in normalized]
    total_rows = len(raw_df)

    sampling_rate_hz = None
    if "time" in normalized or "time" in raw_df.columns:
        time_col = normalized.get("time", "time")
        time_series = pd.to_numeric(raw_df[time_col], errors="coerce")
        dt = time_series.diff()
        dt = dt[dt > 0]
        if not dt.empty:
            median_dt = float(dt.median())
            if median_dt > 0:
                sampling_rate_hz = 1.0 / median_dt

    return {
        "missing_required": missing_required,
        "optional_missing": optional_missing,
        "inferred_fields": inferred_fields,
        "sampling_rate_hz": sampling_rate_hz,
        "total_rows": total_rows,
        "valid_rows": None,
        "invalid_rows": None,
        "label": "UNKNOWN",
    }


def finalize_quality(audit: dict, valid_rows: int) -> dict:
    total_rows = audit["total_rows"]
    invalid_rows = max(total_rows - valid_rows, 0)
    audit["valid_rows"] = valid_rows
    audit["invalid_rows"] = invalid_rows

    if audit["missing_required"] or valid_rows == 0:
        label = "POOR"
    else:
        invalid_ratio = (invalid_rows / total_rows) if total_rows else 0.0
        warn = False
        if audit["sampling_rate_hz"] is None:
            warn = True
        if invalid_ratio > 0.05:
            warn = True
        if len(audit["optional_missing"]) >= 3:
            warn = True
        label = "WARNING" if warn else "GOOD"

    audit["label"] = label
    return audit


def format_quality_badge(audit: dict) -> tuple[str, str, str, str]:
    sample_rate = audit["sampling_rate_hz"]
    if sample_rate is None:
        sample_rate_label = "UNKNOWN"
    else:
        sample_rate_label = f"{sample_rate:.2f} Hz"

    missing_fields = audit["missing_required"] + audit["optional_missing"]
    if not missing_fields:
        missing_label = "NONE"
    else:
        missing_label = ", ".join(missing_fields[:3])
        if len(missing_fields) > 3:
            missing_label += f" +{len(missing_fields) - 3}"

    inferred_label = "NONE"
    if audit["inferred_fields"]:
        inferred_label = ", ".join(audit["inferred_fields"])

    return audit["label"], sample_rate_label, missing_label, inferred_label


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def build_processed_export_name(filename: str | None) -> str:
    if filename:
        base_name = Path(filename).stem
    else:
        base_name = "synthetic_telemetry"
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in base_name).strip("_")
    return f"{safe_name or 'telemetry'}_processed.csv"


def build_live_features(df: pd.DataFrame, anomaly_threshold: float) -> pd.DataFrame:
    telemetry = df.copy().sort_values("time").reset_index(drop=True)

    if "rpm" not in telemetry.columns:
        egt_min = telemetry["engine_temp"].min()
        egt_max = telemetry["engine_temp"].max()
        if egt_max == egt_min:
            telemetry["rpm"] = 1100.0
        else:
            telemetry["rpm"] = 1100.0 + (telemetry["engine_temp"] - egt_min) * (15500.0 - 1100.0) / (egt_max - egt_min)

    if "vibration" not in telemetry.columns:
        if "anomaly_score" in telemetry.columns:
            telemetry["vibration"] = 0.08 + np.clip(telemetry["anomaly_score"], 0.0, 10.0) * 0.03
        else:
            telemetry["vibration"] = 0.10

    if "fuel_flow" not in telemetry.columns:
        telemetry["fuel_flow"] = 220.0 + 0.045 * telemetry["rpm"]

    dt = telemetry["time"].diff().replace(0, np.nan)
    if "rpm_rate_of_change" not in telemetry.columns:
        telemetry["rpm_rate_of_change"] = telemetry["rpm"].diff().div(dt).fillna(0.0)
    if "temp_rate_of_change" not in telemetry.columns:
        telemetry["temp_rate_of_change"] = telemetry["engine_temp"].diff().div(dt).fillna(0.0)
    telemetry["egt_rolling_mean"] = telemetry["engine_temp"].rolling(window=15, min_periods=1).mean()
    telemetry["vibration_rolling_std"] = telemetry["vibration"].rolling(window=15, min_periods=2).std().fillna(0.0)

    rpm_norm = ((telemetry["rpm"] - 1100.0) / (15500.0 - 1100.0)).clip(0.0, 1.0)
    egt_norm = ((telemetry["engine_temp"] - 150.0) / 750.0).clip(0.0, 1.0)
    vib_norm = ((telemetry["vibration"] - 0.05) / 1.2).clip(0.0, 1.0)

    if "efficiency" not in telemetry.columns:
        telemetry["efficiency"] = (100.0 * (0.45 * rpm_norm + 0.35 * (1.0 - egt_norm) + 0.20 * (1.0 - vib_norm))).clip(0.0, 100.0)

    telemetry["degradation_trend"] = telemetry["efficiency"].rolling(window=20, min_periods=2).mean().diff().rolling(window=8, min_periods=1).mean().fillna(0.0)

    if "anomaly_score" not in telemetry.columns:
        temp_z = (telemetry["engine_temp"] - telemetry["egt_rolling_mean"]).abs() / (telemetry["engine_temp"].rolling(15, min_periods=3).std().fillna(1.0) + 1e-6)
        vib_z = (telemetry["vibration"] - telemetry["vibration"].rolling(15, min_periods=3).mean().fillna(telemetry["vibration"])).abs() / (
            telemetry["vibration"].rolling(15, min_periods=3).std().fillna(0.01) + 1e-6
        )
        roc_z = telemetry["rpm_rate_of_change"].abs() / (telemetry["rpm_rate_of_change"].rolling(20, min_periods=3).std().fillna(1.0) + 1e-6)
        telemetry["anomaly_score"] = (1.0 + 0.7 * temp_z + 0.7 * vib_z + 0.4 * roc_z).clip(lower=0.0)

    if "anomaly_confidence" not in telemetry.columns:
        confidence = (
            1.0
            - 0.06 * np.clip(telemetry["vibration_rolling_std"] / 0.05, 0.0, 1.0)
            - 0.06 * np.clip(telemetry["rpm_rate_of_change"].abs() / 2500.0, 0.0, 1.0)
        )
        telemetry["anomaly_confidence"] = confidence.clip(0.20, 0.99)

    critical_mask = (
        (telemetry["anomaly_score"] >= anomaly_threshold * 1.7)
        | (telemetry["degradation_trend"] < -0.20)
        | ((telemetry["engine_temp"] - telemetry["egt_rolling_mean"]) > 45.0)
    )
    warning_mask = (
        (telemetry["anomaly_score"] >= anomaly_threshold)
        | (telemetry["degradation_trend"] < -0.05)
        | (telemetry["vibration_rolling_std"] > 0.04)
    )
    telemetry["risk_level"] = np.where(critical_mask, "Critical", np.where(warning_mask, "Warning", "Normal"))
    telemetry["model_confidence_pct"] = (telemetry["anomaly_confidence"] * 100.0).clip(0.0, 100.0)

    if "primary_reason" not in telemetry.columns:
        temp_component = ((telemetry["engine_temp"] - telemetry["egt_rolling_mean"]).abs() / 30.0).clip(lower=0.0)
        vib_component = (telemetry["vibration_rolling_std"] / 0.03).clip(lower=0.0)
        trend_component = (-telemetry["degradation_trend"] / 0.04).clip(lower=0.0)
        components = pd.DataFrame(
            {
                "temp_deviation": temp_component,
                "vibration_excess": vib_component,
                "efficiency_drop": trend_component,
            }
        )
        telemetry["primary_reason"] = components.idxmax(axis=1)

    if "reason_codes" not in telemetry.columns:
        telemetry["reason_codes"] = np.where(telemetry["risk_level"] == "Normal", "NOMINAL", telemetry["primary_reason"].str.upper())

    return telemetry


def system_interpretation(latest: pd.Series) -> str:
    findings = []
    if latest["engine_temp"] - latest["egt_rolling_mean"] > 25:
        findings.append("Thermal drift detected")
    if latest["vibration_rolling_std"] > 0.03:
        findings.append("Abnormal vibration growth")
    if latest["degradation_trend"] < -0.05:
        findings.append("Efficiency degradation trend detected")
    if latest["risk_level"] == "Critical" and not findings:
        findings.append("Critical anomaly score elevation")
    if "primary_reason" in latest:
        findings.append(f"Top contributor: {str(latest['primary_reason']).replace('_', ' ')}")
    if "anomaly_confidence" in latest:
        findings.append(f"Model confidence: {latest['anomaly_confidence'] * 100.0:.1f}%")
    if not findings:
        findings.append("Engine telemetry stable and within expected envelope")
    return ". ".join(findings) + "."


def process_uploaded_telemetry(raw_data: pd.DataFrame, stream_chunk: int) -> tuple[pd.DataFrame, dict]:
    inferred_fields: list[str] = []
    normalized = {col.strip().lower(): col for col in raw_data.columns}
    if "time" not in normalized:
        raw_data = raw_data.copy()
        raw_data["time"] = np.arange(len(raw_data))
        inferred_fields.append("time")

    data_quality = audit_telemetry_frame(raw_data, inferred_fields)
    if data_quality["missing_required"]:
        missing_text = ", ".join(data_quality["missing_required"])
        raise ValueError(f"Missing required columns: {missing_text}")

    data = normalize_telemetry_frame(raw_data)
    data_quality = finalize_quality(data_quality, len(data))

    processor = StreamingTelemetryProcessor(max_buffer_size=max(len(data), 1000))
    records = data.to_dict("records")
    for i in range(0, len(records), stream_chunk):
        processor.ingest_records(records[i:i + stream_chunk])
    return processor.snapshot(), data_quality


def generate_synthetic_telemetry(num_points: int, base_throttle: float, throttle_variation: float, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    phase = np.linspace(0.0, 6.0 * np.pi, num_points)
    throttle_profile = (
        base_throttle
        + throttle_variation * np.sin(phase)
        + 0.07 * np.sin(phase / 3.0 + 1.2)
        + rng.normal(0.0, throttle_variation / 4.0, num_points)
    )
    throttle_profile = np.clip(throttle_profile, 0.0, 1.0)

    model = EngineStateModel(rng_seed=seed)
    data = model.run_profile(throttle_profile, dt=0.5)
    data_quality = {
        "missing_required": [],
        "optional_missing": [],
        "inferred_fields": [],
        "sampling_rate_hz": 2.0,
        "total_rows": len(data),
        "valid_rows": len(data),
        "invalid_rows": 0,
        "label": "SYNTHETIC",
    }
    return data, data_quality
