"""ML-Based Network Threat / Intrusion Detection System — SOC Dashboard.

Run from VS Code terminal:
    streamlit run app.py
"""

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ATTACK_CATEGORY_MAP,
    COLUMNS,
    FEATURE_COLUMNS,
    MODELS_DIR,
    OUTPUTS_DIR,
    TEST_FILE,
)
from src.explain import explain
from src.mitre import tactic_for
from src.preprocess import MULTI_CLASSES, PREPROCESSOR_PATH
from src.ui_charts import (
    bar_attack_categories,
    bar_model_comparison,
    bar_severity_distribution,
    bar_top_services_protocols,
    donut_normal_vs_attack,
    heatmap_confusion_matrix,
)
from src.validate import load_flows

# Paths defined locally so app.py does not import training code (and TensorFlow)
BEST_MODEL_INFO_PATH = MODELS_DIR / "best_model_info.json"
SELECTED_FEATURES_PATH = MODELS_DIR / "selected_features.json"
ANOMALY_MODEL_PATH = MODELS_DIR / "isolation_forest.joblib"
RESULTS_CSV_PATH = OUTPUTS_DIR / "results_summary.csv"
THRESHOLD_CSV_PATH = OUTPUTS_DIR / "threshold_table.csv"
BASELINE_CSV_PATH = OUTPUTS_DIR / "baseline_comparison.csv"
ANOMALY_CSV_PATH = OUTPUTS_DIR / "anomaly_comparison.csv"

SEVERITY_RANK = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "NONE": 4}
SEVERITY_BADGE = {
    "CRITICAL": "🔴 CRITICAL",
    "HIGH": "🟠 HIGH",
    "MEDIUM": "🟡 MEDIUM",
    "LOW": "🔵 LOW",
    "NONE": "🟢 NONE",
}

st.set_page_config(
    page_title="ML Network IDS — SOC Dashboard",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS solely to keep the header compact and KPI cards crisp
st.html(
    """
    <style>
      .soc-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.55rem 0.95rem;
        margin-bottom: 0.75rem;
        background: #111A2E;
        border: 1px solid #22304A;
        border-left: 4px solid #00B8D9;
        border-radius: 0.5rem;
      }
      .soc-title { margin: 0; font-size: 1.25rem; font-weight: 700; color: #E6EDF7; line-height: 1.25; }
      .soc-sub { margin: 0.1rem 0 0 0; font-size: 0.80rem; color: #94A3B8; }
      .soc-chip {
        display: inline-block;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        background: #0B1220;
        border: 1px solid #22304A;
        font-size: 0.75rem;
        color: #CBD5E1;
        white-space: nowrap;
      }
    </style>
    """
)


# ---------------------------------------------------------------------------
# Cached resource & data loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained models...")
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    selected = json.loads(SELECTED_FEATURES_PATH.read_text(encoding="utf-8"))
    best_info = json.loads(BEST_MODEL_INFO_PATH.read_text(encoding="utf-8"))
    model_path = MODELS_DIR / best_info["best_model_file"]

    if best_info["best_model_file"].endswith(".keras"):
        import tensorflow as tf

        model = tf.keras.models.load_model(model_path)
        is_keras = True
    else:
        model = joblib.load(model_path)
        is_keras = False

    multi_model_path = MODELS_DIR / "xgboost_multiclass.joblib"
    multi_model = joblib.load(multi_model_path) if multi_model_path.exists() else None
    return preprocessor, selected, best_info, model, is_keras, multi_model


@st.cache_resource
def load_anomaly_detector():
    if not ANOMALY_MODEL_PATH.exists():
        return None
    return joblib.load(ANOMALY_MODEL_PATH)


@st.cache_data(show_spinner="Parsing uploaded traffic file...")
def parse_uploaded_file(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Validate and parse an uploaded NSL-KDD CSV/TXT file (cached by content)."""
    _ = file_name  # included in cache key for clarity
    return load_flows(io.BytesIO(file_bytes))


@st.cache_data(show_spinner="Loading sample batch from KDDTest+...")
def load_sample_batch(sample_size: int) -> pd.DataFrame:
    full_test = pd.read_csv(TEST_FILE, names=COLUMNS)
    return full_test.sample(n=sample_size, random_state=42).reset_index(drop=True)


@st.cache_data
def load_csv_if_exists(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------------------
# Scoring logic (unchanged from original app)
# ---------------------------------------------------------------------------
def severity_label(prob: float) -> str:
    if prob >= 0.90:
        return "CRITICAL"
    if prob >= 0.70:
        return "HIGH"
    if prob >= 0.50:
        return "MEDIUM"
    return "LOW"


def score_flows(
    raw_df: pd.DataFrame,
    preprocessor,
    selected: dict,
    model,
    is_keras: bool,
    multi_model,
    anomaly_saved,
    threshold: float,
    use_anomaly: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Run preprocessing, binary classifier, optional anomaly detector, category & ATT&CK mapping."""
    top_idx = np.array(selected["indices"])
    X = preprocessor.transform(raw_df[FEATURE_COLUMNS]).astype(np.float32)
    X_sel = X[:, top_idx]

    if is_keras:
        probs = model.predict(X_sel, verbose=0).ravel()
    else:
        probs = model.predict_proba(X_sel)[:, 1]

    by_model = probs >= threshold

    by_anomaly = np.zeros(len(X_sel), dtype=bool)
    if use_anomaly and anomaly_saved is not None:
        by_anomaly = anomaly_saved["model"].score_samples(X_sel) < anomaly_saved["cutoff"]
    preds = (by_model | by_anomaly).astype(int)

    out_df = raw_df[["protocol_type", "service", "flag", "src_bytes", "dst_bytes", "count"]].copy()
    out_df["prediction"] = np.where(preds == 1, "ATTACK", "NORMAL")
    out_df["attack_probability"] = np.round(probs, 4)
    out_df["severity"] = [severity_label(p) if pred == 1 else "NONE" for p, pred in zip(probs, preds)]

    if multi_model is not None:
        m_preds = multi_model.predict(X_sel)
        out_df["predicted_category"] = [MULTI_CLASSES[i] for i in m_preds]

    out_df["detected_by"] = np.select(
        [by_model & by_anomaly, by_model, by_anomaly],
        ["both", "XGBoost", "anomaly only"],
        "-",
    )
    if "predicted_category" in out_df:
        out_df["mitre_tactic"] = [
            tactic_for(c) if p == 1 else "-" for c, p in zip(out_df["predicted_category"], preds)
        ]

    if "label" in raw_df.columns:
        out_df["actual_label"] = raw_df["label"]
        out_df["actual_category"] = raw_df["label"].map(ATTACK_CATEGORY_MAP).fillna("Unknown")

    return out_df, X_sel


# ---------------------------------------------------------------------------
# Reusable UI components
# ---------------------------------------------------------------------------
def render_header(best_info: dict, source_label: str, threshold: float, use_anomaly: bool) -> None:
    anomaly_tag = " + Isolation Forest" if use_anomaly else ""
    st.html(
        f"""
        <div class="soc-header">
          <div>
            <p class="soc-title">ML-Based Network Threat / Intrusion Detection System</p>
            <p class="soc-sub">NSL-KDD SOC Triage &amp; Alert Dashboard &nbsp;•&nbsp; Source: {source_label}</p>
          </div>
          <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">
            <span class="soc-chip">Model: {best_info['best_model_name']}{anomaly_tag}</span>
            <span class="soc-chip">Threshold: {threshold:.2f}</span>
          </div>
        </div>
        """
    )


def render_sidebar(anomaly_available: bool) -> dict:
    with st.sidebar:
        st.markdown("### :material/database: Data Source")
        uploaded = st.file_uploader(
            "Upload NSL-KDD CSV / TXT",
            type=["csv", "txt"],
            help="Headerless 41/42/43-column file or CSV with NSL-KDD column headers. Invalid files show a clear error.",
        )

        using_upload = uploaded is not None
        sample_size = st.slider(
            "Sample batch size (KDDTest+)",
            min_value=50,
            max_value=1000,
            value=250,
            step=50,
            disabled=using_upload,
            help="Applies only to the sample traffic batch from KDDTest+. Ignored while a file is uploaded.",
        )
        if using_upload:
            st.caption(":material/info: Batch size is paused because an uploaded file is active.")
        else:
            st.caption(":material/info: Applies when running the sample batch from KDDTest+.")

        st.divider()
        st.markdown("### :material/tune: Detection Settings")
        threshold = st.slider(
            "Alert threshold (attack probability)",
            min_value=0.01,
            max_value=0.95,
            value=0.05,
            step=0.01,
            help="Flows with probability ≥ threshold are flagged. Default 0.05 was selected on validation data.",
        )
        use_anomaly = (
            st.checkbox(
                "Also use anomaly detector",
                value=True,
                help="Flags flows scored as anomalous by Isolation Forest even if below the XGBoost threshold.",
            )
            if anomaly_available
            else False
        )
        if not anomaly_available:
            st.caption("Anomaly detector not found. Run `python -m src.anomaly` to enable it.")

    return {
        "uploaded": uploaded,
        "sample_size": sample_size,
        "threshold": threshold,
        "use_anomaly": use_anomaly,
    }


def render_kpi_cards(total: int, normals: int, threats: int, rate: float) -> None:
    cols = st.columns(4)
    cards = [
        ("Total flows scanned", f"{total:,}", "Active batch"),
        ("Normal flows", f"{normals:,}", f"{(normals / total * 100) if total else 0:.1f}% of batch"),
        ("Threats detected", f"{threats:,}", "Flagged as ATTACK"),
        ("Alert rate", f"{rate:.1f}%", "Threats / total flows"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            with st.container(border=True):
                st.metric(label=label, value=value, delta=None, help=note)
                st.caption(note)


def render_overview_charts(normals: int, threats: int, alerts_df: pd.DataFrame) -> None:
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        with st.container(border=True):
            st.plotly_chart(
                donut_normal_vs_attack(normals, threats),
                width="stretch",
                key="chart_donut",
            )
    with r1c2:
        with st.container(border=True):
            if len(alerts_df):
                st.plotly_chart(bar_severity_distribution(alerts_df), width="stretch", key="chart_sev")
            else:
                st.info("No attack alerts to display in the severity chart at this threshold.", icon=":material/check_circle:")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        with st.container(border=True):
            if len(alerts_df):
                st.plotly_chart(bar_attack_categories(alerts_df), width="stretch", key="chart_cat")
            else:
                st.info("No attack alerts to display by category at this threshold.", icon=":material/check_circle:")
    with r2c2:
        with st.container(border=True):
            if len(alerts_df):
                st.plotly_chart(bar_top_services_protocols(alerts_df), width="stretch", key="chart_svc")
            else:
                st.info("No targeted services or protocols to show at this threshold.", icon=":material/check_circle:")


def render_alerts_log(
    out_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
    X_sel: np.ndarray,
    model,
    selected: dict,
    is_keras: bool,
) -> None:
    st.subheader(":material/warning: Alerts log", divider="gray")

    if alerts_df.empty:
        st.success(
            "No flows crossed the current alert threshold. Try lowering the threshold in Detection Settings or uploading another traffic file.",
            icon=":material/verified_user:",
        )
        return

    # Sort by severity rank (CRITICAL → LOW), then highest probability first
    sorted_alerts = alerts_df.copy()
    sorted_alerts["_sev_rank"] = sorted_alerts["severity"].map(SEVERITY_RANK).fillna(99)
    sorted_alerts = sorted_alerts.sort_values(
        ["_sev_rank", "attack_probability"], ascending=[True, False]
    ).drop(columns=["_sev_rank"])

    # Filters
    f1, f2, f3, f4 = st.columns(4)
    sev_options = [s for s in ("CRITICAL", "HIGH", "MEDIUM", "LOW") if s in sorted_alerts["severity"].values]
    cat_col = "predicted_category" if "predicted_category" in sorted_alerts.columns else None

    with f1:
        sel_sev = st.multiselect("Severity", options=sev_options, default=sev_options, placeholder="All severities")
    with f2:
        if cat_col:
            cat_options = sorted(sorted_alerts[cat_col].dropna().astype(str).unique().tolist())
            sel_cat = st.multiselect("Attack category", options=cat_options, default=cat_options, placeholder="All categories")
        else:
            sel_cat = []
    with f3:
        proto_options = sorted(sorted_alerts["protocol_type"].dropna().astype(str).unique().tolist())
        sel_proto = st.multiselect("Protocol", options=proto_options, default=proto_options, placeholder="All protocols")
    with f4:
        svc_options = sorted(sorted_alerts["service"].dropna().astype(str).unique().tolist())
        sel_svc = st.multiselect("Service", options=svc_options, default=[], placeholder="All services")

    filtered = sorted_alerts.copy()
    if sel_sev:
        filtered = filtered[filtered["severity"].isin(sel_sev)]
    else:
        filtered = filtered.iloc[0:0]
    if cat_col and sel_cat:
        filtered = filtered[filtered[cat_col].astype(str).isin(sel_cat)]
    elif cat_col:
        filtered = filtered.iloc[0:0]
    if sel_proto:
        filtered = filtered[filtered["protocol_type"].astype(str).isin(sel_proto)]
    else:
        filtered = filtered.iloc[0:0]
    if sel_svc:
        filtered = filtered[filtered["service"].astype(str).isin(sel_svc)]

    st.caption(f"Showing **{len(filtered):,}** of **{len(sorted_alerts):,}** flagged alerts (sorted by severity, then probability).")

    if filtered.empty:
        st.info("No alerts match the selected filters. Adjust or clear a filter above.", icon=":material/filter_list_off:")
        return

    # Readable display table with severity badges and probability progress bar
    display_df = filtered.copy()
    display_df["severity_badge"] = display_df["severity"].map(SEVERITY_BADGE).fillna(display_df["severity"])

    cols_order = [
        "severity_badge",
        "attack_probability",
        "predicted_category",
        "mitre_tactic",
        "detected_by",
        "protocol_type",
        "service",
        "flag",
        "src_bytes",
        "dst_bytes",
        "count",
        "actual_label",
        "actual_category",
    ]
    cols_present = [c for c in cols_order if c in display_df.columns]

    st.dataframe(
        display_df[cols_present],
        width="stretch",
        height=380,
        column_config={
            "severity_badge": st.column_config.TextColumn("Severity", width="small"),
            "attack_probability": st.column_config.ProgressColumn(
                "Attack prob.",
                min_value=0.0,
                max_value=1.0,
                format="%.4f",
                width="medium",
            ),
            "predicted_category": st.column_config.TextColumn("Category", width="small"),
            "mitre_tactic": st.column_config.TextColumn("ATT&CK tactic", width="medium"),
            "detected_by": st.column_config.TextColumn("Detected by", width="small"),
            "protocol_type": st.column_config.TextColumn("Protocol", width="small"),
            "service": st.column_config.TextColumn("Service", width="small"),
            "flag": st.column_config.TextColumn("Flag", width="small"),
            "src_bytes": st.column_config.NumberColumn("Src bytes", format="%d", width="small"),
            "dst_bytes": st.column_config.NumberColumn("Dst bytes", format="%d", width="small"),
            "count": st.column_config.NumberColumn("Count", format="%d", width="small"),
            "actual_label": st.column_config.TextColumn("Actual label", width="small"),
            "actual_category": st.column_config.TextColumn("Actual cat.", width="small"),
        },
        alt="Filtered network intrusion alerts table sorted by severity and attack probability",
    )

    dl_col, _ = st.columns([1.2, 3.8])
    with dl_col:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download alerts_log.csv",
            data=csv_bytes,
            file_name="alerts_log.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    if not is_keras:
        with st.container(border=True):
            st.markdown("#### :material/psychology: Why was this flagged?")
            row_id = st.selectbox(
                "Select alert row ID (top 200 after filters)",
                options=filtered.index[:200],
                help="Shows the top 5 encoded features pushing this alert's XGBoost score towards ATTACK or NORMAL.",
            )
            position = out_df.index.get_loc(row_id)
            st.dataframe(
                explain(model, X_sel[position], selected["names"]),
                hide_index=True,
                width="stretch",
                alt="Top 5 feature contributions for the selected alert",
            )
            st.caption("Positive effect pushes towards ATTACK; negative pushes towards NORMAL. Explains the model score, not the underlying network cause.")

    with st.expander(f"View all {len(out_df):,} scanned flows"):
        st.dataframe(out_df, width="stretch", alt="All scanned network traffic flows")


def render_benchmarks_tab(best_info: dict) -> None:
    st.subheader(f"Winning model: {best_info['best_model_name']}")
    st.caption("Metrics and charts on this tab use threshold 0.50 on untouched KDDTest+ (n = 22,544). The Detection & Alerts tab uses the sidebar threshold.")

    res_df = load_csv_if_exists(str(RESULTS_CSV_PATH))
    if res_df is not None:
        show_cols = [c for c in ("model", "accuracy", "precision", "recall", "f1", "roc_auc", "val_accuracy", "fp", "fn", "train_time_sec") if c in res_df.columns]
        st.dataframe(
            res_df[show_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "model": st.column_config.TextColumn("Model"),
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "f1": st.column_config.NumberColumn("F1-score", format="%.4f"),
                "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "val_accuracy": st.column_config.NumberColumn("Val accuracy", format="%.4f"),
                "fp": st.column_config.NumberColumn("False positives", format="%d"),
                "fn": st.column_config.NumberColumn("False negatives", format="%d"),
                "train_time_sec": st.column_config.NumberColumn("Train time (s)", format="%.2f"),
            },
            alt="Model benchmark comparison table on KDDTest+ at threshold 0.50",
        )
    else:
        st.warning("`outputs/results_summary.csv` not found. Run `python -m src.train_models` to generate benchmark results.")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            if res_df is not None:
                st.plotly_chart(bar_model_comparison(res_df), width="stretch", key="bench_bar")
            else:
                st.info("Comparison chart unavailable until results_summary.csv exists.")
    with c2:
        with st.container(border=True):
            if "test_metrics" in best_info and all(k in best_info["test_metrics"] for k in ("tn", "fp", "fn", "tp")):
                st.plotly_chart(heatmap_confusion_matrix(best_info), width="stretch", key="bench_cm")
            else:
                st.info("Confusion matrix unavailable in best_model_info.json.")

    # Additional saved diagnostic artifacts from the project
    c3, c4 = st.columns(2)
    for col, img_name, caption in (
        (c3, "roc_curves.png", "ROC curves — all 4 models (KDDTest+)"),
        (c4, "feature_importance.png", "Top 15 features driving detection"),
    ):
        path = OUTPUTS_DIR / img_name
        if path.exists():
            with col:
                with st.container(border=True):
                    st.image(str(path), caption=caption, width="stretch", alt=caption)

    # Extra verified comparisons (if generated)
    extra_tables = [
        ("Threshold trade-off (selected on validation)", THRESHOLD_CSV_PATH),
        ("Hand-written rules vs. XGBoost (KDDTest+)", BASELINE_CSV_PATH),
        ("Isolation Forest anomaly detector comparison", ANOMALY_CSV_PATH),
    ]
    available = [(t, load_csv_if_exists(str(p))) for t, p in extra_tables]
    available = [(t, df) for t, df in available if df is not None]
    if available:
        with st.expander("Additional evaluation tables (threshold, rules baseline, anomaly detector)"):
            for title, df in available:
                st.markdown(f"**{title}**")
                st.dataframe(df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    if not BEST_MODEL_INFO_PATH.exists():
        st.error("Models not trained yet. Run `python -m src.train_models` and `python -m src.evaluate` first.", icon=":material/error:")
        st.stop()

    preprocessor, selected, best_info, model, is_keras, multi_model = load_artifacts()
    anomaly_saved = load_anomaly_detector()
    controls = render_sidebar(anomaly_available=anomaly_saved is not None)

    uploaded = controls["uploaded"]
    sample_size = controls["sample_size"]
    threshold = controls["threshold"]
    use_anomaly = controls["use_anomaly"]

    # Determine active source label for the header
    if uploaded is not None:
        source_label = f"Uploaded file ({uploaded.name})"
    elif "sample" in st.session_state:
        source_label = f"Sample batch ({len(st.session_state['sample']):,} flows from KDDTest+)"
    else:
        source_label = "No traffic loaded"

    render_header(best_info, source_label, threshold, use_anomaly)

    tab_detect, tab_bench = st.tabs([":material/security: Detection & Alerts", ":material/analytics: Model Benchmarks"])

    with tab_detect:
        raw_df = None
        if uploaded is not None:
            try:
                raw_df = parse_uploaded_file(uploaded.getvalue(), uploaded.name)
            except ValueError as error:
                st.error(f"Could not read `{uploaded.name}`: {error}", title="Invalid traffic file", icon=":material/error:")
            else:
                st.success(f"Validated and loaded **{len(raw_df):,}** flows from `{uploaded.name}`.", icon=":material/check_circle:")
        else:
            b_col, info_col = st.columns([1.4, 3.6], vertical_alignment="center")
            with b_col:
                if st.button(
                    f"Run sample batch ({sample_size} flows)",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                ):
                    st.session_state["sample"] = load_sample_batch(sample_size)
                    st.rerun()
            raw_df = st.session_state.get("sample")
            with info_col:
                if raw_df is not None:
                    st.caption(f"Showing **{len(raw_df):,}** real flows sampled from `KDDTest+` (random_state=42). Adjust **Sample batch size** and click again to resample.")
                else:
                    st.caption("Upload an NSL-KDD CSV/TXT file in the sidebar, or click to score a real sample batch from `KDDTest+`.")

        if raw_df is None:
            with st.container(border=True):
                st.info(
                    "No traffic data loaded yet. Upload a CSV/TXT file in **Data Source** or click **Run sample batch** above to start threat detection.",
                    icon=":material/radar:",
                )
        else:
            with st.spinner("Scoring network flows..."):
                out_df, X_sel = score_flows(
                    raw_df=raw_df,
                    preprocessor=preprocessor,
                    selected=selected,
                    model=model,
                    is_keras=is_keras,
                    multi_model=multi_model,
                    anomaly_saved=anomaly_saved,
                    threshold=threshold,
                    use_anomaly=use_anomaly,
                )

            total = len(out_df)
            threats = int((out_df["prediction"] == "ATTACK").sum())
            normals = total - threats
            rate = threats / total * 100.0 if total else 0.0
            alerts_df = out_df[out_df["prediction"] == "ATTACK"]

            render_kpi_cards(total, normals, threats, rate)
            render_overview_charts(normals, threats, alerts_df)
            render_alerts_log(out_df, alerts_df, X_sel, model, selected, is_keras)

    with tab_bench:
        render_benchmarks_tab(best_info)


if __name__ == "__main__":
    main()
