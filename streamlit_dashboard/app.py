"""Bannigan-only Streamlit dashboard. Uses genuine Roihu-generated metrics.

Can read (a) results copied beside the app in `data/` or
(b) the research project's results root via BANNIGAN_RESULTS_DIR.
Never imports/loads a trained model, never uses Bao/Song data.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
ALLOWED = {
    "Observed 3-shot · 5-fold": ("strict", "group5"),
    "Observed 3-shot · repeated 10-split": ("strict", "repeat10"),
    "Matched 0/1/2/3/5-shot · day 7 · 5-fold": ("fewshot", "day7_group5"),
    "Matched 0/1/2/3/5-shot · day 7 · repeated 10-split": ("fewshot", "day7_repeat10"),
    "Matched 0/1/2/3-shot · day 1 · 5-fold": ("fewshot", "day1_group5"),
    "Matched 0/1/2/3-shot · day 1 · repeated 10-split": ("fewshot", "day1_repeat10"),
}


def locate_data():
    """Prefer explicit Roihu results path; otherwise use safe exported snapshots."""
    custom = os.getenv("BANNIGAN_RESULTS_DIR", "").strip()
    if custom:
        p = Path(custom).expanduser().resolve()
        if not p.is_dir():
            return None, f"BANNIGAN_RESULTS_DIR does not exist: {p}"
        return p, None
    return BASE / "data", None


def candidate_dirs(root: Path, protocol: str, slug: str):
    if protocol == "strict":
        return [root / "bannigan_strict_final" / slug,
                root / "strict" / slug]
    return [root / "bannigan_matched_fewshot" / slug,
            root / "fewshot" / slug]


def load_run(root: Path, protocol: str, slug: str):
    for directory in candidate_dirs(root, protocol, slug):
        summ_file = directory / "summary.json"
        metric_file = directory / "fold_metrics.csv"
        if not (summ_file.is_file() and metric_file.is_file()):
            continue
        with summ_file.open(encoding="utf-8") as f:
            summary = json.load(f)
        metrics = pd.read_csv(metric_file)
        expected_cols = {"model", "fold", "mae"}
        if not expected_cols.issubset(metrics.columns):
            raise ValueError(f"Unexpected fold_metrics.csv columns in {directory}: {set(metrics.columns)}")
        if "strict" == protocol:
            expected = "Bannigan only: 3 earliest distinct observed positive-time shots <=day1; score Time>1"
            if summary.get("protocol") != expected:
                raise ValueError(f"Protocol identity mismatch in {summ_file}")
        else:
            if not str(summary.get("method", "")).startswith("Original Bannigan only"):
                raise ValueError(f"Dataset identity mismatch in {summ_file}")
        if not np.isfinite(metrics["mae"].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite MAE detected")
        if metrics["fold"].nunique() < 2:
            raise ValueError("Fewer than two held-out folds in summary")
        return directory, summary, metrics
    return None


def summarise_folds(metrics: pd.DataFrame) -> pd.DataFrame:
    grouped = (metrics.groupby("model", sort=False)
               .agg(mean_mae=("mae", "mean"), sd=("mae", "std"),
                    n_folds=("fold", "nunique"))
               .reset_index().sort_values("mean_mae"))
    if "profile_macro_mae" in metrics:
        macro = metrics.groupby("model")["profile_macro_mae"].mean()
        grouped["mean_macro_profile_mae"] = grouped["model"].map(macro)
    return grouped.reset_index(drop=True)


def plot_model_mae(stats: pd.DataFrame, title: str):
    n = len(stats)
    fig, ax = plt.subplots(figsize=(max(9, n * 1.1), 5.2), dpi=120)
    colors = plt.get_cmap("tab20")(np.arange(n) % 20)
    x = np.arange(n)
    ax.bar(x, stats["mean_mae"], color=colors, width=.70, edgecolor="#3f4b5b",
           yerr=stats["sd"].fillna(0), capsize=4, ecolor="#2a2a2a")
    for i, r in stats.iterrows():
        ax.annotate(f"{r.mean_mae:.4f}", (i, r.mean_mae),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, stats["model"], rotation=22, ha="right")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title(title)
    ax.yaxis.grid(True, alpha=.22, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def report_panel(dir_path: Path):
    audit_candidates = [dir_path / "data_audit.json", dir_path / "audit.json"]
    for file in audit_candidates:
        if file.exists():
            with file.open(encoding="utf-8") as f:
                audit = json.load(f)
            safe = {k: v for k, v in audit.items() if k not in {"input_file", "data_file"}}
            with st.expander("Bannigan dataset audit", expanded=False):
                st.json(safe)
            break


def optional_csv_panel(dir_path: Path, filename: str, title: str):
    path = dir_path / filename
    if path.exists():
        with st.expander(title, expanded=False):
            df = pd.read_csv(path)
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Download " + filename, df.to_csv(index=False),
                               file_name=filename, mime="text/csv", key=str(path))


st.set_page_config(page_title="Bannigan | Roihu results", page_icon="📈", layout="wide")
st.title("Bannigan drug-release prediction")
st.caption("CSC Roihu computed results · LightGBM · original Bannigan dataset only")
st.info("This app displays saved cross-validation results; it does not run training or generate predictions."
        " Streamlit Cloud needs a copy of the output summaries because it cannot directly read CSC /scratch.")
root, error = locate_data()
if error:
    st.error(error)
    st.stop()

available = {}
issues = []
for title, (protocol, slug) in ALLOWED.items():
    try:
        run = load_run(root, protocol, slug)
        if run is not None:
            available[title] = run
    except Exception as exc:
        issues.append(f"{title}: {exc}")
for issue in issues:
    st.warning(issue)
if not available:
    st.error("No actual Bannigan result files found. Export the Roihu results to streamlit_dashboard/data/ first.")
    st.code('python streamlit_dashboard/export_results.py --project /scratch/project_2010751/Drug_Delivery_Lai_project --destination streamlit_dashboard/data', language='bash')
    st.stop()

chosen = st.selectbox("Experiment", list(available), index=0)
directory, summary, metrics = available[chosen]
st.caption(f"Source: {directory} · last modified: {pd.Timestamp(directory.stat().st_mtime, unit='s').strftime('%Y-%m-%d %H:%M')} (filesystem time)")
stat = summarise_folds(metrics)
best = stat.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best model", str(best["model"]))
c2.metric("Outer-fold mean MAE", f"{best.mean_mae:.5f}")
c3.metric("Between-fold SD", f"{best.sd:.5f}" if pd.notna(best.sd) else "—")
c4.metric("Held-out folds", int(best.n_folds))

fig = plot_model_mae(stat, chosen)
st.pyplot(fig, use_container_width=True)
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=190, bbox_inches="tight")
st.download_button("Download this chart (PNG)", data=buf.getvalue(), file_name="bannigan_mae.png", mime="image/png")
plt.close(fig)
st.caption("Error bars are the sample SD across held-out outer-fold MAEs, not confidence intervals."
           " Repeated-split folds overlap; do not interpret them as independent test cohorts.")
st.subheader("Model comparison")
st.dataframe(stat.round(5), hide_index=True, use_container_width=True)
st.download_button("Download model summary (CSV)", stat.to_csv(index=False), file_name="bannigan_model_comparison.csv", mime="text/csv")

if chosen.startswith("Observed 3-shot"):
    st.markdown("**Important:** 3 measured observations within day 1; score only after day 1."
                " This is not the published fixed-time 6/12/24-hour protocol.")
else:
    st.markdown("**Important:** models use a matched cohort and cutoff."
                " Shot-count variants must be compared only inside this selected experiment.")

with st.expander("Per-fold model performance", expanded=False):
    pivot = metrics.pivot_table(index="fold", columns="model", values="mae")
    st.dataframe(pivot.round(5), use_container_width=True)
    st.download_button("Download fold metrics", metrics.to_csv(index=False),
                       file_name="fold_metrics.csv", mime="text/csv")

report_panel(directory)
for name, title in [("phase_metrics.csv", "Error by release period"),
                    ("group_metrics.csv", "Error by drug–polymer group"),
                    ("group_errors.csv", "Error by drug–polymer group"),
                    ("paired_fold_gains.csv", "Matched fold-wise gains")]:
    optional_csv_panel(directory, name, title)

st.divider()
st.subheader("Original Bannigan chart — historical reference only")
with st.expander("View 14-feature zero-shot vs 17-feature few-shot figure values", expanded=False):
    reference = pd.DataFrame([
        ("(i) Zero-shot", "Inner validation", 14, .1687, .0158),
        ("(ii) Zero-shot", "Outer test", 14, .1818, .0408),
        ("(iii) Few-shot", "Inner validation", 17, .1263, .0065),
        ("(iv) Few-shot", "Outer test", 17, .1239, .0186),
    ], columns=["Index / setting", "Loop / legend", "Features", "Figure MAE", "Figure ±"])
    st.dataframe(reference, use_container_width=True, hide_index=True)
    st.caption("Values transcribed from your earlier figure; error-bar interpretation was not specified."
               " Do not compare these directly with measured-shot evaluation.")

st.caption("Development cross-validation, not independent external or prospective validation."
           " Model training and the original dataset remain on CSC Roihu.")
