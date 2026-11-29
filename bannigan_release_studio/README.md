# PLGA Release Studio — Bannigan V2
Separate inference application; no changes to Bao V1 or original author's repository.

On Roihu, from the existing project root, activate venv_plga_new and run:

```
python bannigan_release_studio/freeze_models.py --project "$PWD"
```

The freezer checks the original dataset SHA-256 against the strict CV audit, reconstructs the same cohort, fits both selected configurations with original hyperparameters and profile weights (final seed 71), serializes native LightGBM models and verifies feature/prediction parity for every development profile at its recorded future times. It refuses to overwrite an existing bundle. No independent evaluation is performed by this step. It exports no raw dataset or observed profiles; the metadata includes aggregate descriptor medians/ranges and historical results. If the audit dataset location moved, pass --dataset with the original file; hash must match.

Run `python -m pytest -q bannigan_release_studio/test_inference.py` if pytest is available. Streamlit entry point: `bannigan_release_studio/app.py`. Deploy as a separate app with Python 3.11 and the directory-local requirements file. Review rights to share trained weights/metadata before pushing. No synthetic training data is used. Unit tests use artificial inputs only to verify software behaviour. The dense-grid projection is grid-dependent and its performance has not been independently validated. No predictions at or before day 1. Source scales have not been fully verified; no conversions assumed except observed release percent to fraction.
