"""Rebuild Chapter 4 summaries and publication figures from saved metric outputs.

Run with the experiment environment, e.g. ../src/venv/bin/python -B
scripts/refresh_chapter4_results.py. No models are fitted and no experiment
outputs are modified. ROC lines average runs within a fold; calibration pools
runs within a fold. Neither plot pools different folds into a single curve.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['LR_OFF', 'LR_ON', 'LSVC_OFF', 'LSVC_ON', 'XGB_OFF', 'XGB_ON', 'RF', 'MLP']
FAMILIES = [('lr', ['LR_OFF', 'LR_ON']), ('rf', ['RF']),
            ('xgb', ['XGB_OFF', 'XGB_ON']), ('lsvc', ['LSVC_OFF', 'LSVC_ON']), ('mlp', ['MLP'])]
REPRESENTATIVES = ['LR_ON', 'LSVC_ON', 'XGB_ON', 'RF', 'MLP']
EXPERIMENTS = ['Dataset', 'Stochastic']
EVALUATIONS = ['Validation', 'Test']
SOURCES = {}
PLOTS = []


def record(path):
    path = Path(path)
    if str(path) not in SOURCES:
        SOURCES[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return path


@lru_cache(maxsize=48)
def read(path):
    return pd.read_csv(record(path))


def metric_path(experiment, metric, model, evaluation, prefix='Summary', fold=None):
    name = f'{metric}_{model}_{experiment}_{evaluation}'
    if prefix:
        name = f'{prefix}_{name}'
    if fold is not None:
        name += f'_Fold_{fold}'
    return SRC / 'metrics' / experiment / metric / model / (name + '.csv')


def summary(experiment, metric, model, evaluation):
    df = read(metric_path(experiment, metric, model, evaluation))
    assert len(df) == 10 and df['Fold'].nunique() == 10
    return df


def aggregate():
    records = []
    for experiment in EXPERIMENTS:
        for model in MODELS:
            for evaluation in EVALUATIONS:
                row = dict(Experiment=experiment, Configuration=model, Evaluation=evaluation)
                for metric, columns in {
                    'Per_Defendant_Prediction_Variability': ['Mean_Defendant_SD', 'Median_Defendant_SD', 'P97_5_Defendant_SD', 'Mean_95PI_Width'],
                    'CII': ['Mean_CII'], 'Top_K_Jaccard': ['Mean_Top_K_Jaccard'],
                    'Per_Run_MAE': ['Mean_MAE'],
                    'ROC_AUC': ['Mean_ROC_AUC', 'STD_ROC_AUC'],
                    'Brier_Score': ['Mean_Brier_Score', 'STD_Brier_Score'],
                    'Supplementary_Classification_Metrics': ['Mean_Accuracy', 'Mean_F1', 'Mean_Precision', 'Mean_TPR', 'Mean_FPR'],
                }.items():
                    df = summary(experiment, metric, model, evaluation)
                    row.update({column: float(df[column].mean()) for column in columns})
                mape_path = metric_path(experiment, 'MAPE', model, evaluation)
                row['Mean_MAPE'] = (
                    float(summary(experiment, 'MAPE', model, evaluation)['Mean_MAPE'].mean())
                    if experiment == 'Dataset' or mape_path.is_file() else np.nan
                )
                mrip = read(SRC / 'metrics' / experiment / 'MRIP' / model / f'MRIP_{model}_{evaluation}.csv')
                runs = mrip.drop(columns=['Fold', 'Defendant_ID', 'Mean MRIP'])
                defendant_means = runs.mean(axis=1)
                np.testing.assert_allclose(defendant_means, mrip['Mean MRIP'], equal_nan=True)
                fold_means = defendant_means.groupby(mrip['Fold']).mean()
                row.update(MRIP_mean=float(fold_means.mean()), MRIP_valid_folds=int(fold_means.notna().sum()),
                           MRIP_defined_runs=int(runs.notna().to_numpy().sum()))
                groups = read(metric_path(experiment, 'DFPR', model, evaluation, prefix='Means')).set_index('Race')
                row.update(Mean_FPR_Gap=float(groups.loc['Max-Min Delta FPR'].mean()),
                           Mean_Black_FPR=float(groups.loc['race:African-American'].mean()),
                           Mean_White_FPR=float(groups.loc['race:Caucasian'].mean()))
                records.append(row)
    df = pd.DataFrame(records)
    old_path = OUT / 'ch4_model_summary.csv'
    if old_path.exists():
        old = pd.read_csv(old_path)
        keys = ['Experiment', 'Configuration', 'Evaluation']
        old = old.set_index(keys).sort_index()
        new = df.set_index(keys).sort_index()
        changes = []
        retained_columns = [column for column in old.columns if column in new.columns]
        for column in retained_columns:
            for key in old.index:
                a, b = old.loc[key, column], new.loc[key, column]
                if pd.notna(a) and pd.notna(b) and round(float(a), 4) != round(float(b), 4):
                    changes.append(dict(zip(keys, key), Metric=column, Previous=float(a), Updated=float(b)))
        (OUT / 'ch4_metric_changes.json').write_text(json.dumps(changes, indent=2) + '\n')
        print(f'{len(changes)} existing summary entries changed at four decimal places.', flush=True)
        # Retain the published column order for downstream users.
        df = df[keys + retained_columns]
    df.to_csv(old_path, index=False)
    return df


@lru_cache(maxsize=4)
def outcomes(experiment, evaluation):
    name = 'y_test.joblib' if evaluation == 'Test' else 'y_val_list.joblib'
    return joblib.load(record(SRC / 'data' / name))


def y_values(experiment, evaluation, fold):
    y = outcomes(experiment, evaluation)
    return np.asarray(y if evaluation == 'Test' else y[fold - 1]).ravel()


def predictions(experiment, evaluation, model, fold):
    return read(SRC / 'predictions' / experiment / f'{model}_Predictions_{evaluation}_{fold}.csv').to_numpy(dtype=float)


def save(fig, filename):
    fig.savefig(OUT / filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    PLOTS.append(filename)
    print('Saved', filename, flush=True)


def fold_summaries():
    """Audit saved fold AUCs and export calibration coordinates without replotting."""
    fold_records, bins = [], []
    for experiment in EXPERIMENTS:
        for evaluation in EVALUATIONS:
            for model in MODELS:
                auc_summary = summary(experiment, 'ROC_AUC', model, evaluation).set_index('Fold')
                for fold in range(1, 11):
                    p = predictions(experiment, evaluation, model, fold)
                    y = y_values(experiment, evaluation, fold)
                    assert len(y) == len(p) and p.shape[1] == (100 if experiment == 'Dataset' else 10)
                    aucs = [roc_auc_score(y, run) for run in p.T]
                    np.testing.assert_allclose(np.mean(aucs), auc_summary.loc[fold, 'Mean_ROC_AUC'], atol=1e-12)
                    np.testing.assert_allclose(np.std(aucs, ddof=1), auc_summary.loc[fold, 'STD_ROC_AUC'], atol=1e-12)
                    fold_records.append(dict(Experiment=experiment, Evaluation=evaluation, Configuration=model,
                                             Fold=fold, Mean_AUC=float(np.mean(aucs)), Run_AUC_SD=float(np.std(aucs, ddof=1))))
                    observed, predicted = calibration_curve(np.repeat(y, p.shape[1]), p.ravel(), n_bins=10, strategy='uniform')
                    for index, (px, oy) in enumerate(zip(predicted, observed), start=1):
                        bins.append(dict(Experiment=experiment, Evaluation=evaluation, Configuration=model,
                                         Fold=fold, Nonempty_Bin=index, Predicted=px, Observed=oy))
    pd.DataFrame(fold_records).to_csv(OUT / 'ch4_auc_by_fold.csv', index=False)
    pd.DataFrame(bins).to_csv(OUT / 'ch4_calibration_bins.csv', index=False)


def record_metric_figures():
    """Record directly referenced experiment plots without copying them."""
    tex = (ROOT / 'source' / 'chapter4.tex').read_text()
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{\.\./\.\./src/([^}]+)\}", tex)
    for name in names:
        record(SRC / name)


def scatter_diagnostics():
    # Representative on configurations retain all five model families.
    figs = {}
    max_sd = 0.0
    max_mape = 0.0
    for kind in ['probability_sd', 'cii', 'bootstrap_reference']:
        fig, axes = plt.subplots(5, 2, figsize=(7.4, 8.5))
        figs[kind] = fig, axes
    for i, model in enumerate(REPRESENTATIVES):
        for j, experiment in enumerate(EXPERIMENTS):
            raw = read(metric_path(experiment, 'Per_Defendant_Prediction_Variability', model, 'Test', prefix='Raw', fold=1))
            max_sd = max(max_sd, float(raw['SD_Prediction'].max()))
            y = y_values(experiment, 'Test', 1)
            ax = figs['probability_sd'][1][i, j]
            for outcome, color in [(0, 'tab:blue'), (1, 'tab:orange')]:
                mask = y == outcome
                ax.scatter(raw.loc[mask, 'Mean_Prediction'], raw.loc[mask, 'SD_Prediction'], s=2, alpha=0.35, color=color, rasterized=True)
            ax.set(xlim=(0, 1), ylim=(0, 0.5), title=f'{model} · {experiment}')
            ax = figs['cii'][1][i, j]
            cii = read(metric_path(experiment, 'CII', model, 'Test', prefix='', fold=1))
            ax.scatter(cii['Reference_Prediction'], cii['CII'], s=3, alpha=0.3, rasterized=True)
            ax.axvline(0.5, color='0.4', ls='--', lw=0.7)
            ax.set(xlim=(0, 1), ylim=(-0.02, 1), title=f'{model} · {experiment}')
        mape = read(metric_path('Dataset', 'MAPE', model, 'Test', prefix='', fold=1))
        max_mape = max(max_mape, float(mape['MAPE'].max()))
        ax = figs['bootstrap_reference'][1][i, 0]
        ax.scatter(mape['Reference_Prediction'], mape['MAPE'], s=3, alpha=0.3, rasterized=True)
        overlay(ax, mape['Reference_Prediction'], mape['MAPE'])
        ax.set(xlim=(0, 1), ylim=(0, 0.6), title=f'{model} · MAPE')
        raw_path = SRC / 'metrics' / 'Dataset' / 'Prediction_Instability_Scatter' / model / 'Prediction_Instability_Scatter_Dataset_Test_Fold_1_Raw.csv'
        raw = read(raw_path)
        ax = figs['bootstrap_reference'][1][i, 1]
        ax.scatter(raw['Reference_Prediction'], raw['Run_Prediction'], s=0.3, alpha=0.025, rasterized=True)
        overlay(ax, raw['Reference_Prediction'], raw['Run_Prediction'])
        ax.plot([0, 1], [0, 1], '--', color='0.4', lw=0.7)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=f'{model} · Bootstrap versus original')
    for kind, (fig, axes) in figs.items():
        if kind == 'probability_sd':
            for ax in axes.flat:
                ax.set_ylim(0, max(0.1, np.ceil(max_sd * 1.05 * 10) / 10))
        elif kind == 'bootstrap_reference':
            for ax in axes[:, 0]:
                ax.set_ylim(0, max(0.1, np.ceil(max_mape * 1.05 * 10) / 10))
        for ax in axes.flat:
            ax.grid(alpha=0.12)
        fig.supxlabel('Reference probability' if kind != 'probability_sd' else 'Mean probability across runs', y=0.005)
        if kind == 'bootstrap_reference':
            for ax in axes[:, 0]: ax.set_ylabel('MAPE')
            for ax in axes[:, 1]: ax.set_ylabel('Bootstrap probability')
        else:
            fig.supylabel('Defendant SD across runs' if kind == 'probability_sd' else 'Classification instability index', x=0.005)
        if kind == 'probability_sd':
            fig.legend(handles=[Line2D([0], [0], marker='o', ls='', color=c, label=l) for c, l in [('tab:blue', 'Non-recidivist'), ('tab:orange', 'Recidivist')]],
                       loc='upper center', ncol=2, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0.025, 0.03, 1, 0.97 if kind == 'probability_sd' else 1), h_pad=0.9)
        save(fig, f'ch4_{kind}_test_fold1.pdf')


def overlay(ax, x, y):
    x, y = np.asarray(x), np.asarray(y)
    order = np.argsort(x)
    groups = np.array_split(order, 10)
    xc = [np.median(x[g]) for g in groups]
    lo = [np.percentile(y[g], 25) for g in groups]
    hi = [np.percentile(y[g], 75) for g in groups]
    med = [np.median(y[g]) for g in groups]
    ax.fill_between(xc, lo, hi, color='tab:orange', alpha=0.25)
    ax.plot(xc, med, color='tab:orange', lw=1)


def shap_figures():
    for family, models in FAMILIES:
        selector = read(SRC / 'metrics' / 'Dataset' / 'shap_values' / models[-1] / f'SHAP_{models[-1]}_Test_Fold_1.csv')
        selected_id = selector['Defendant_ID'].iloc[0]
        selector = selector.loc[selector['Defendant_ID'] == selected_id].set_index('Feature')
        selected = selector.drop(columns='Defendant_ID').mean(axis=1).abs().nlargest(3).index.tolist()
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
        for ax, experiment in zip(axes, EXPERIMENTS):
            for mi, model in enumerate(models):
                values = read(SRC / 'metrics' / experiment / 'shap_values' / model / f'SHAP_{model}_Test_Fold_1.csv')
                values = values.loc[values['Defendant_ID'] == selected_id].set_index('Feature')
                if values.empty:
                    raise ValueError(f'Missing SHAP values for selected defendant {selected_id}.')
                for fi, feature in enumerate(selected):
                    run = values.loc[feature].drop(labels='Defendant_ID').to_numpy(dtype=float)
                    center = fi + (mi - (len(models) - 1) / 2) * 0.22
                    jitter = np.random.default_rng(42).uniform(-0.045, 0.045, len(run))
                    ax.scatter(run, center + jitter, s=7, alpha=0.3, color=plt.get_cmap('tab10')(mi))
                    ax.plot([run.min(), run.max()], [center, center], lw=0.8, color=plt.get_cmap('tab10')(mi))
                    ax.scatter([run.mean()], [center], marker='D', s=25, color=plt.get_cmap('tab10')(mi), label=model if fi == 0 else None)
            ax.axvline(0, color='0.6', lw=0.7)
            ax.set_title(experiment)
            ax.set_yticks(range(len(selected)), [s.replace('_', ' ') for s in selected])
            ax.set_xlabel('Log-odds contribution' if family == 'lr' else 'Probability contribution')
            ax.invert_yaxis() if not ax.yaxis_inverted() else None
            ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig, f'ch4_shap_{family}_case0_fold1.png')


def main():
    global SRC, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT.parent / 'src')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'figures')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    SRC, OUT = args.source_root.resolve(), args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white'})
    record_metric_figures()
    aggregate()
    if not args.summary_only:
        fold_summaries()
        scatter_diagnostics()
        shap_figures()
    manifest = {'source_root': str(SRC), 'figures': PLOTS, 'sources': SOURCES,
                'aggregation': 'Equal-weight means of ten within-fold summaries; MRIP uses defined fold means.',
                'roc': '100-point FPR grid; average TPR across runs within each fold; endpoints 0 and 1.',
                'calibration': 'Ten uniform bins; outcomes repeated in defendant-major order matching flattened probabilities.',
                'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'ch4_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
