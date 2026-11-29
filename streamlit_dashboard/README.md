# Bannigan Roihu results → Streamlit

The model code and original dataset remain on CSC Roihu. This app reads only genuine output files from `results/bannigan_strict_final/` and optionally `results/bannigan_matched_fewshot/`. The chart in the historic-reference section is *explicitly* transcribed from the user's original figure and is **not** a live score.

## One-time export from Roihu

From `/scratch/project_2010751/Drug_Delivery_Lai_project`:

```bash
python streamlit_dashboard/export_results.py \
  --project "$PWD" \
  --destination streamlit_dashboard/data
```

This creates `streamlit_dashboard/data/strict/group5/summary.json`, and the analogous folder for `repeat10`, plus the few-shot report folders if they have run. No raw source data, per-cell predictions, training models, or credentials are exported.

## Publish Streamlit Community Cloud

Copy/commit `streamlit_dashboard/app.py`, `streamlit_dashboard/requirements.txt` and `streamlit_dashboard/data/` to your GitHub repository `jyotidiplearning99/Drug_Delivery` (prefer a separate branch while validating). Deploy `streamlit_dashboard/app.py` with Streamlit Community Cloud. When you run new Roihu jobs, repeat the export and commit updated result files; the dashboard reflects the new snapshot. **Streamlit Cloud cannot directly access `/scratch/...` on Roihu.**

## Private filesystem view

If the app is run on an approved CSC interactive compute-node session instead, point it directly at the Roihu results root:

```bash
export BANNIGAN_RESULTS_DIR=/scratch/project_2010751/Drug_Delivery_Lai_project/results
streamlit run streamlit_dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

CSC Roihu SSH tunnels may not be enabled, so do not assume this URL will open on your Mac. CSC's web interactive desktop may provide an alternative browser-in-session mechanism; verify what CSC supports. **Do not launch persistent Streamlit services on shared login nodes.**

## Interpretations

- `group5` means five non-overlapping drug-polymer-group-held-out folds.
- `repeat10` means 10 repeated, overlapping group-held-out splits. These are not independent cohorts.
- 3-shot strictly observed results use <= day 1 actual measurements, scoring later times.
- 1/2/3/5-shot results use a matched day-7 cutoff; 1/2/3 use a separate day-1 cutoff.
- No published original 6/12/24-hour, potentially imputed feature result is directly comparable with strict observed-shot results.
- Error bars = SD between outer fold MAEs, not 95% CI.
