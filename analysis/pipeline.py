import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import pandas as pd
import plotly.graph_objects as go


TOPIC_ID = "BIO-01"
PROJECT_TITLE = "Heart Rate Recovery and Post-Activity Dynamics in Wearable Sensor Telemetry"
UNIQUE_FILTER_DESC = "cohort_group IN ('Walking', 'Running') AND elapsed_recovery_sec BETWEEN 0 AND 300"


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Map Kaggle wearable dataset columns or prior BIO-01 columns to standard names."""
    rename_map = {}
    for col in df.columns:
        key = col.strip().lower()
        if key in ("timestamp", "time"):
            rename_map[col] = "timestamp"
        elif key in ("heart rate (bpm)", "heart_rate_bpm", "hr", "heart_rate"):
            rename_map[col] = "heart_rate_bpm"
        elif key in ("activity type", "cohort_group", "activity", "group"):
            rename_map[col] = "cohort_group"
        elif key in ("participant_id", "subject_id", "id", "user_id"):
            rename_map[col] = "participant_id"
        elif key in ("respiration rate (bpm)", "respiration_rate_bpm", "resp_rate"):
            rename_map[col] = "respiration_rate_bpm"
        elif key in ("body temperature (°c)", "body_temperature_c", "temperature", "temp"):
            rename_map[col] = "body_temperature_c"
        elif key in ("elapsed_recovery_sec", "elapsed_sec"):
            rename_map[col] = "elapsed_recovery_sec"
        elif key in ("hr_recovery_delta_bpm", "recovery_delta_bpm"):
            rename_map[col] = "hr_recovery_delta_bpm"

    out = df.rename(columns=rename_map).copy()
    if "participant_id" not in out.columns:
        out["participant_id"] = "S001"
    if "respiration_rate_bpm" not in out.columns:
        out["respiration_rate_bpm"] = np.nan
    if "body_temperature_c" not in out.columns:
        out["body_temperature_c"] = np.nan
    return out


def load_dataset(raw_csv_path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stage 1: Load CSV from data/raw and verify required columns."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    if df.empty:
        raise ValueError("Loaded dataset contains zero rows.")

    norm_df = _normalize_column_names(df)
    required = ["timestamp", "heart_rate_bpm", "cohort_group"]
    missing = [c for c in required if c not in norm_df.columns]
    if missing:
        raise ValueError(f"Missing required columns after mapping: {', '.join(missing)}")

    meta = {
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "source_file": str(raw_csv_path),
    }
    return norm_df, meta


def standardize_and_filter(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stage 2 & Stage 3: Standardize types, derive recovery metrics, and apply unique filter."""
    work = df.copy()
    conversion_failures = 0

    before_hr_na = work["heart_rate_bpm"].isna().sum()
    work["heart_rate_bpm"] = pd.to_numeric(work["heart_rate_bpm"], errors="coerce")
    conversion_failures += int(max(0, work["heart_rate_bpm"].isna().sum() - before_hr_na))

    for opt_col in ["respiration_rate_bpm", "body_temperature_c"]:
        work[opt_col] = pd.to_numeric(work[opt_col], errors="coerce")

    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work["cohort_group"] = work["cohort_group"].astype(str).str.strip().str.title()

    # Derive elapsed_recovery_sec and hr_recovery_delta_bpm if not already present
    work = work.dropna(subset=["timestamp", "heart_rate_bpm"]).sort_values("timestamp").reset_index(drop=True)
    if work.empty:
        raise ValueError("No valid timestamp and heart rate rows available after standardization.")

    if "elapsed_recovery_sec" not in work.columns:
        t0 = work["timestamp"].iloc[0]
        work["elapsed_recovery_sec"] = (work["timestamp"] - t0).dt.total_seconds()
    else:
        work["elapsed_recovery_sec"] = pd.to_numeric(work["elapsed_recovery_sec"], errors="coerce")

    if "hr_recovery_delta_bpm" not in work.columns:
        peak_hr = float(work["heart_rate_bpm"].max())
        work["hr_recovery_delta_bpm"] = peak_hr - work["heart_rate_bpm"]
    else:
        work["hr_recovery_delta_bpm"] = pd.to_numeric(work["hr_recovery_delta_bpm"], errors="coerce")

    # Apply unique filter: compare Walking vs. Running within [0, 300] seconds window
    filter_mask = (
        work["cohort_group"].isin(["Walking", "Running"])
        & work["elapsed_recovery_sec"].between(0.0, 300.0, inclusive="both")
    )
    filtered = work[filter_mask].copy()
    if filtered.empty:
        raise ValueError("Unique filter produced 0 rows. Check that 'Walking' or 'Running' exists in Activity Type.")

    stage_info = {
        "conversion_failures": conversion_failures,
        "filtered_rows": int(len(filtered)),
        "excluded_by_filter": int(len(work) - len(filtered)),
        "filter_rule": UNIQUE_FILTER_DESC,
    }
    return filtered, stage_info


def clean_dataset(filtered_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stage 4: Deduplicate, handle missing values, and flag IQR outliers."""
    df_clean = filtered_df.copy()
    initial_count = int(len(df_clean))

    dup_count = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates().copy()

    missing_before = int(df_clean[["timestamp", "heart_rate_bpm", "hr_recovery_delta_bpm", "cohort_group"]].isna().sum().sum())
    df_clean = df_clean.dropna(subset=["timestamp", "heart_rate_bpm", "hr_recovery_delta_bpm", "cohort_group"]).reset_index(drop=True)

    if len(df_clean) < 5:
        raise ValueError("Insufficient valid rows after cleaning (minimum 5 required).")

    hr_arr = df_clean["heart_rate_bpm"].to_numpy(dtype=float)
    q1, q3 = np.percentile(hr_arr, [25, 75])
    iqr = float(q3 - q1)
    lower_fence = float(q1 - 1.5 * iqr)
    upper_fence = float(q3 + 1.5 * iqr)
    outlier_mask = (hr_arr < lower_fence) | (hr_arr > upper_fence)
    df_clean["hr_iqr_outlier"] = outlier_mask

    clean_summary = {
        "initial_filtered_rows": initial_count,
        "duplicates_removed": dup_count,
        "missing_rows_dropped": missing_before,
        "final_rows": int(len(df_clean)),
        "iqr_bounds_bpm": {
            "q1": round(float(q1), 2),
            "q3": round(float(q3), 2),
            "iqr": round(iqr, 2),
            "lower": round(lower_fence, 2),
            "upper": round(upper_fence, 2),
        },
        "flagged_outliers_count": int(np.sum(outlier_mask)),
    }
    return df_clean, clean_summary


def _num_stats(arr: np.ndarray) -> Dict[str, float]:
    n = int(arr.size)
    if n < 2:
        raise ValueError("At least 2 observations are required for sample variance and standard deviation.")
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_sample = float(np.std(arr, ddof=1))
    var_sample = float(np.var(arr, ddof=1))
    q25, q75 = np.percentile(arr, [25, 75])
    iqr_val = float(q75 - q25)
    data_range = float(np.max(arr) - np.min(arr))
    centered = arr - mean_val
    skew_sample = float(np.mean(centered ** 3) / (std_sample ** 3)) if std_sample > 0 else 0.0

    return {
        "n": n,
        "mean": round(mean_val, 3),
        "median": round(median_val, 3),
        "std_sample_ddof1": round(std_sample, 3),
        "var_sample_ddof1": round(var_sample, 3),
        "iqr": round(iqr_val, 3),
        "range": round(data_range, 3),
        "skewness": round(skew_sample, 3),
    }


def compute_statistics(df_clean: pd.DataFrame) -> Dict[str, Any]:
    """Stage 5: Compute sample statistics, correlation, and group comparisons."""
    hr = df_clean["heart_rate_bpm"].to_numpy(dtype=float)
    delta_hr = df_clean["hr_recovery_delta_bpm"].to_numpy(dtype=float)

    stats_hr = _num_stats(hr)
    stats_delta = _num_stats(delta_hr)

    if np.std(hr, ddof=1) == 0 or np.std(delta_hr, ddof=1) == 0:
        pearson_r = 0.0
    else:
        pearson_r = float(np.corrcoef(hr, delta_hr)[0, 1])

    groups = {}
    for grp_name, grp_df in df_clean.groupby("cohort_group"):
        groups[grp_name] = {
            "count": int(len(grp_df)),
            "hr_bpm": _num_stats(grp_df["heart_rate_bpm"].to_numpy(dtype=float)),
            "recovery_delta_bpm": _num_stats(grp_df["hr_recovery_delta_bpm"].to_numpy(dtype=float)),
        }

    return {
        "ddof": 1,
        "estimator_note": "Unbiased sample variance and sample standard deviation (ddof=1).",
        "heart_rate_bpm": stats_hr,
        "hr_recovery_delta_bpm": stats_delta,
        "pearson_r_hr_vs_delta": round(pearson_r, 4),
        "groups": groups,
    }


def generate_visualizations_and_exports(
    df_clean: pd.DataFrame,
    stats: Dict[str, Any],
    clean_summary: Dict[str, Any],
    outputs_dir: Path,
    processed_dir: Path,
) -> Dict[str, str]:
    """Stage 6 & Stage 8: Generate 3 static graphs, 2 animations, and export files."""
    static_dir = outputs_dir / "static"
    anim_dir = outputs_dir / "animations"
    tables_dir = outputs_dir / "tables"
    for d in (static_dir, anim_dir, tables_dir, processed_dir):
        d.mkdir(parents=True, exist_ok=True)

    cleaned_csv = processed_dir / "cleaned_bio01_dataset.csv"
    df_clean.to_csv(cleaned_csv, index=False)

    summary_payload = {
        "topic_id": TOPIC_ID,
        "project_title": PROJECT_TITLE,
        "cleaning_summary": clean_summary,
        "statistics": stats,
    }
    (tables_dir / "bio01_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Static Graph 1: Heart Rate Trend by Activity Group
    fig1_path = static_dir / "fig1_recovery_curve.png"
    plt.figure(figsize=(8, 4.8))
    for grp_name, grp_df in df_clean.groupby("cohort_group"):
        plt.plot(grp_df["elapsed_recovery_sec"], grp_df["heart_rate_bpm"], alpha=0.8, label=grp_name)
    plt.title("BIO-01: Heart Rate Profile Across Filtered Window by Activity")
    plt.xlabel("Elapsed Time in Window (seconds)")
    plt.ylabel("Heart Rate (bpm)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=150)
    plt.close()

    # Static Graph 2: Boxplot of Heart Rate Across Activity Groups
    fig2_path = static_dir / "fig2_recovery_delta_boxplot.png"
    plt.figure(figsize=(7.5, 4.8))
    cohort_labels = sorted(df_clean["cohort_group"].unique())
    box_data = [df_clean[df_clean["cohort_group"] == c]["heart_rate_bpm"].to_numpy() for c in cohort_labels]
    plt.boxplot(box_data, tick_labels=cohort_labels, patch_artist=True)
    plt.title("BIO-01: Heart Rate Distribution Across Activity Groups")
    plt.xlabel("Activity Group")
    plt.ylabel("Heart Rate (bpm)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig2_path, dpi=150)
    plt.close()

    # Static Graph 3: Scatter Plot of Heart Rate vs. Recovery Delta
    fig3_path = static_dir / "fig3_hr_vs_delta_scatter.png"
    plt.figure(figsize=(7.5, 4.8))
    for grp_name, grp_df in df_clean.groupby("cohort_group"):
        plt.scatter(grp_df["heart_rate_bpm"], grp_df["hr_recovery_delta_bpm"], alpha=0.75, label=grp_name)
    plt.title(f"BIO-01: Heart Rate vs. Recovery Delta (r = {stats['pearson_r_hr_vs_delta']})")
    plt.xlabel("Heart Rate (bpm)")
    plt.ylabel("HR Recovery Delta (bpm)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig3_path, dpi=150)
    plt.close()

    # Animation 1 (Plotly HTML): Cumulative Mean HR by Activity Group
    anim1_path = anim_dir / "anim1_recovery_progression.html"
    sorted_t = np.sort(df_clean["elapsed_recovery_sec"].unique())
    step_indices = np.linspace(0, len(sorted_t) - 1, min(20, len(sorted_t)), dtype=int)
    cutoffs = [float(sorted_t[i]) for i in step_indices]

    frames = []
    for c_val in cutoffs:
        sub = df_clean[df_clean["elapsed_recovery_sec"] <= c_val]
        means = sub.groupby("cohort_group")["heart_rate_bpm"].mean().reset_index()
        frames.append(
            go.Frame(
                name=f"{c_val:.0f}s",
                data=[
                    go.Bar(
                        x=means["cohort_group"],
                        y=means["heart_rate_bpm"],
                        text=[f"{v:.1f} bpm" for v in means["heart_rate_bpm"]],
                        textposition="auto",
                    )
                ],
                layout=go.Layout(title_text=f"Mean HR up to t = {c_val:.0f} s"),
            )
        )

    init_sub = df_clean[df_clean["elapsed_recovery_sec"] <= cutoffs[0]].groupby("cohort_group")["heart_rate_bpm"].mean().reset_index()
    ymax = float(df_clean["heart_rate_bpm"].max() * 1.15)
    fig_anim1 = go.Figure(
        data=[go.Bar(x=init_sub["cohort_group"], y=init_sub["heart_rate_bpm"], text=[f"{v:.1f} bpm" for v in init_sub["heart_rate_bpm"]], textposition="auto")],
        frames=frames,
        layout=go.Layout(
            title=f"Mean HR up to t = {cutoffs[0]:.0f} s",
            yaxis=dict(range=[0, ymax], title="Mean Heart Rate (bpm)"),
            xaxis=dict(title="Activity Group"),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    buttons=[
                        dict(label="Play", method="animate", args=[None, {"frame": {"duration": 450, "redraw": True}, "fromcurrent": True}]),
                        dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                    ],
                )
            ],
        ),
    )
    fig_anim1.write_html(str(anim1_path), include_plotlyjs="cdn", full_html=True)

    # Animation 2 (Matplotlib HTML JS): Recovery Delta Progression Over Time
    anim2_path = anim_dir / "anim2_delta_evolution.html"
    fig_m, ax_m = plt.subplots(figsize=(7.5, 4.5))
    ax_m.set_xlim(0, max(cutoffs) + 5)
    ax_m.set_ylim(0, max(1.0, float(df_clean["hr_recovery_delta_bpm"].max() * 1.15)))
    ax_m.set_xlabel("Elapsed Time (seconds)")
    ax_m.set_ylabel("Mean HR Recovery Delta (bpm)")
    ax_m.set_title("BIO-01: Recovery Delta Progression by Activity")
    lines = {}
    for grp_name in sorted(df_clean["cohort_group"].unique()):
        (ln,) = ax_m.plot([], [], marker="o", label=grp_name)
        lines[grp_name] = ln
    ax_m.legend(loc="upper left")

    def _update_anim2(frame_idx: int):
        c_val = cutoffs[frame_idx]
        for grp_name, ln in lines.items():
            sub_g = df_clean[(df_clean["cohort_group"] == grp_name) & (df_clean["elapsed_recovery_sec"] <= c_val)]
            if not sub_g.empty:
                ln.set_data(sub_g["elapsed_recovery_sec"].to_numpy(), sub_g["hr_recovery_delta_bpm"].to_numpy())
        return list(lines.values())

    anim_obj = FuncAnimation(fig_m, _update_anim2, frames=len(cutoffs), interval=450, blit=False)
    anim2_path.write_text(anim_obj.to_jshtml(), encoding="utf-8")
    plt.close(fig_m)

    return {
        "fig1": "fig1_recovery_curve.png",
        "fig2": "fig2_recovery_delta_boxplot.png",
        "fig3": "fig3_hr_vs_delta_scatter.png",
        "anim1": "anim1_recovery_progression.html",
        "anim2": "anim2_delta_evolution.html",
        "cleaned_csv": str(cleaned_csv),
    }


def run_full_pipeline(raw_csv_path: Path, outputs_dir: Path, processed_dir: Path, cohort_focus: str = "ALL") -> Dict[str, Any]:
    """Orchestrate Stages 1 through 8 using the loaded dataset."""
    raw_df, load_meta = load_dataset(raw_csv_path)
    filtered_df, filter_meta = standardize_and_filter(raw_df)
    cleaned_df, clean_meta = clean_dataset(filtered_df)

    if cohort_focus == "ENDURANCE":
        focus_df = cleaned_df[cleaned_df["cohort_group"] == "Walking"].copy()
    elif cohort_focus == "RECREATIONAL":
        focus_df = cleaned_df[cleaned_df["cohort_group"] == "Running"].copy()
    else:
        focus_df = cleaned_df

    if focus_df.empty:
        focus_df = cleaned_df

    stats = compute_statistics(cleaned_df)
    artifacts = generate_visualizations_and_exports(cleaned_df, stats, clean_meta, outputs_dir, processed_dir)

    preview_rows = focus_df.head(12).to_dict(orient="records")
    return {
        "topic_id": TOPIC_ID,
        "project_title": PROJECT_TITLE,
        "cohort_focus": cohort_focus,
        "load_meta": load_meta,
        "filter_meta": filter_meta,
        "clean_meta": clean_meta,
        "stats": stats,
        "artifacts": artifacts,
        "preview_rows": preview_rows,
    }