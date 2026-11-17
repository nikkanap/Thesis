# Chapter 4 figures and numerical summaries

Chapter 4 references the original ROC, calibration, SD, and MAE images directly
in `../../src/metrics/`, relative to `Final_Manuscript/source`. It includes only
test-set graphs. Their placement is controlled in `chapter4.tex`; no renamed
copies or combined overview PDFs are needed. Build the manuscript within the
Thesis repository so these relative paths remain available.

The remaining manuscript-specific figures under `figures/` are the selected-case
SHAP comparisons and the multi-model probability/SD, CII, MAPE, and bootstrap
reference diagnostics. These combine saved results into views that do not exist
as individual images in `src/metrics`.

To refresh those custom figures and numerical summaries, run from
`Final_Manuscript` using the experiment environment:

```sh
MPLCONFIGDIR=/tmp/ch4-mpl ../src/venv/bin/python -B scripts/refresh_chapter4_results.py
```

The script reads saved metrics, predictions, and outcomes from `../src`; it
does not train models, alter experiment outputs, or copy existing metric
images. Use `--source-root PATH` for another experiment directory and
`--summary-only` to refresh just the model-summary CSV and source manifest.

Its outputs include:

- `ch4_model_summary.csv`: 32 configuration/evaluation/experiment summaries,
  using means of fold summaries and preserving MRIP coverage.
- `ch4_auc_by_fold.csv` and `ch4_calibration_bins.csv`: fold-level numerical
  evidence. AUC means and run SDs are checked against the saved summaries;
  calibration coordinates use aligned predictions and outcomes directly.
- Custom SHAP and diagnostic figures used by Chapter 4.
- `ch4_sources.json`: source-file hashes, including directly referenced plots.
- `ch4_metric_changes.json`: changes from the preceding model-summary CSV at
  four decimal places; an empty list means that precision has not changed.

After future metric updates, review Chapter 4's tables and discussion against
the numerical outputs. The script does not rewrite manuscript prose or tables.
