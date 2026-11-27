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
        mrip_method = SRC / 'metrics' / experiment / 'MRIP' / 'method.json'
        if mrip_method.exists():
            record(mrip_method)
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


RADAR_COMPONENTS = {
    'Performance': [('Mean_ROC_AUC', True), ('Mean_Brier_Score', False)],
    'Stability': [('Mean_Defendant_SD', False), ('Mean_CII', False),
                  ('Mean_Top_K_Jaccard', True)],
    'Reliability': [('MRIP_mean', True)],
    'Fairness': [('Mean_FPR_Gap', False)],
}

METRIC_RADARS = {
    'instability': [
        ('Mean_Defendant_SD', False, 'Mean SD ↓'),
        ('Median_Defendant_SD', False, 'Median SD ↓'),
        ('P97_5_Defendant_SD', False, 'P97.5 SD ↓'),
        ('Mean_95PI_Width', False, '95% interval\nwidth ↓'),
        ('Mean_MAPE', False, 'Reference\nMAPE ↓'),
        ('Mean_CII', False, 'CII ↓'),
        ('Mean_Top_K_Jaccard', True, 'Top-10%\nJaccard ↑'),
    ],
    'performance': [
        ('Mean_ROC_AUC', True, 'ROC-AUC ↑'),
        ('STD_ROC_AUC', False, 'AUC run\nSD ↓'),
        ('Mean_Brier_Score', False, 'Brier ↓'),
        ('STD_Brier_Score', False, 'Brier run\nSD ↓'),
        ('Mean_MAE', False, 'MAE ↓'),
        ('Mean_Accuracy', True, 'Accuracy ↑'),
        ('Mean_F1', True, 'F1 ↑'),
        ('Mean_Precision', True, 'Precision ↑'),
        ('Mean_TPR', True, 'TPR ↑'),
        ('Mean_FPR', False, 'FPR ↓'),
    ],
}


def radar_scores(frame, components=None):
    """Relative test-set profiles, with equal component weights within each axis.

    Components are min-max scaled among the eight configurations separately in
    each experiment; lower-is-better components are reversed. A constant component
    receives 0.5 for every configuration. Axes are not combined into a total score.
    """
    if components is None:
        components = RADAR_COMPONENTS
    test = frame.loc[frame['Evaluation'] == 'Test'].copy()
    keys = ['Experiment', 'Configuration']
    expected = pd.MultiIndex.from_product([EXPERIMENTS, MODELS], names=keys)
    actual = pd.MultiIndex.from_frame(test[keys])
    if actual.has_duplicates or set(actual) != set(expected):
        raise ValueError('Radar profiles require one test row per experiment and configuration.')
    test = test.set_index(keys).reindex(expected).reset_index()
    columns = [column for axis_components in components.values()
               for column, _ in axis_components]
    raw = test[columns].to_numpy(dtype=float)
    if not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
        raise ValueError('Radar components must be finite values between zero and one.')
    for experiment in EXPERIMENTS:
        mask = test['Experiment'] == experiment
        for axis, axis_components in components.items():
            normalized = []
            for column, higher_is_better in axis_components:
                values = test.loc[mask, column]
                span = values.max() - values.min()
                scaled = ((values - values.min()) / span if span > 0
                          else pd.Series(0.5, index=values.index))
                if not higher_is_better:
                    scaled = 1 - scaled
                test.loc[mask, column + '_Relative'] = scaled
                normalized.append(scaled)
            test.loc[mask, axis + '_Score'] = pd.concat(normalized, axis=1).mean(axis=1)
    return test


def radar_figure(frame):
    """Plot all eight configurations without merging the two perturbation designs."""
    scores = radar_scores(frame)
    scores.to_csv(OUT / 'ch4_radar_scores.csv', index=False)
    axes_names = list(RADAR_COMPONENTS)
    angles = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    colors = {'LR': '#0072B2', 'LSVC': '#009E73', 'XGB': '#D55E00',
              'RF': '#CC79A7', 'MLP': '#333333'}
    labels = ['Performance', 'Stability', 'Reliability\n(adapted MRIP)',
              'Fairness\n(FPR gap)']
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={'projection': 'polar'})
    handles = []
    for ax, experiment in zip(axes, EXPERIMENTS):
        panel = scores.loc[scores['Experiment'] == experiment].set_index('Configuration')
        for model in MODELS:
            family = model.split('_')[0]
            style = '--' if model.endswith('_OFF') else '-'
            values = panel.loc[model, [axis + '_Score' for axis in axes_names]].to_numpy(dtype=float)
            line, = ax.plot(closed_angles, np.r_[values, values[0]], color=colors[family],
                            ls=style, lw=1.9, marker='o' if model.endswith('_OFF') else 's',
                            ms=3.8, markerfacecolor='white' if model.endswith('_OFF') else colors[family],
                            label=model.replace('_', ' '), zorder=3)
            if experiment == EXPERIMENTS[0]:
                handles.append(line)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles, labels, fontsize=14)
        ax.get_xticklabels()[1].set_horizontalalignment('left')
        ax.get_xticklabels()[3].set_horizontalalignment('right')
        ax.tick_params(axis='x', pad=18)
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0], ['0.25', '0.50', '0.75', '1.00'], fontsize=10)
        ax.set_rlabel_position(40)
        ax.grid(color='0.82', lw=0.8)
        ax.spines['polar'].set_color('0.7')
        ax.set_title(experiment + ' instability', fontsize=16, y=1.18)
    fig.subplots_adjust(left=0.10, right=0.90, top=0.80, bottom=0.27, wspace=0.85)
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=13, bbox_to_anchor=(0.5, 0.035))
    # Save a raster preview alongside the manuscript's vector figure.
    radar_preview = OUT / 'ch4_cross_model_radar.png'
    fig.savefig(radar_preview, dpi=200, bbox_inches='tight')
    print('Saved', radar_preview.name, flush=True)
    save(fig, 'ch4_cross_model_radar.pdf')


def metric_radar_figures(frame):
    """Keep individual metrics separate instead of combining them into axis scores."""
    colors = {'LR': '#0072B2', 'LSVC': '#009E73', 'XGB': '#D55E00',
              'RF': '#CC79A7', 'MLP': '#333333'}
    keys = ['Experiment', 'Configuration', 'Evaluation']
    for area, metrics in METRIC_RADARS.items():
        components = {column: [(column, higher)] for column, higher, _ in metrics}
        scores = radar_scores(frame, components)
        columns = [column for column, _, _ in metrics]
        normalized_columns = [column + '_Relative' for column in columns]
        scores[keys + columns + normalized_columns].to_csv(
            OUT / f'ch4_{area}_radar_scores.csv', index=False,
        )
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        closed_angles = np.r_[angles, angles[0]]
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), subplot_kw={'projection': 'polar'})
        handles = []
        for ax, experiment in zip(axes, EXPERIMENTS):
            panel = scores.loc[scores.Experiment == experiment].set_index('Configuration')
            for model in MODELS:
                off = model.endswith('_OFF')
                color = colors[model.split('_')[0]]
                values = panel.loc[model, normalized_columns].to_numpy(dtype=float)
                line, = ax.plot(closed_angles, np.r_[values, values[0]], color=color,
                                ls='--' if off else '-', lw=1.7,
                                marker='o' if off else 's', ms=3.5,
                                markerfacecolor='white' if off else color,
                                label=model.replace('_', ' '), zorder=3)
                if experiment == EXPERIMENTS[0]:
                    handles.append(line)
            ax.set_theta_offset(np.pi / 2)
            ax.set_theta_direction(-1)
            ax.set_xticks(angles, [label for _, _, label in metrics], fontsize=13)
            for angle, label in zip(angles, ax.get_xticklabels()):
                side = np.sin(angle)
                label.set_horizontalalignment('left' if side > 0.1 else 'right' if side < -0.1 else 'center')
            ax.tick_params(axis='x', pad=15)
            ax.set_ylim(0, 1.04)
            ax.set_yticks([.25, .5, .75, 1.], ['0.25', '0.50', '0.75', '1.00'], fontsize=10)
            ax.set_rlabel_position(18)
            ax.grid(color='0.82', lw=.8)
            ax.spines['polar'].set_color('0.7')
            ax.set_title(experiment + ' instability', fontsize=16, y=1.25)
        fig.subplots_adjust(left=.12, right=.88, top=.78, bottom=.28, wspace=.85)
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
                   fontsize=13, bbox_to_anchor=(.5, .035))
        name = f'ch4_{area}_radar'
        fig.savefig(OUT / (name + '.png'), dpi=200, bbox_inches='tight')
        save(fig, name + '.pdf')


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


def prediction_scatter_summary(raw):
    """Keep within-defendant dispersion separate from reference-fit departure."""
    if raw.duplicated(['Defendant_ID', 'Run']).any():
        raise ValueError('Duplicate defendant/run pairs in prediction scatter.')
    grouped = raw.groupby('Defendant_ID', sort=True)
    runs = raw['Run'].nunique()
    if not grouped.size().eq(runs).all():
        raise ValueError('Each defendant must have the same complete set of runs.')
    if not grouped['Reference_Prediction'].nunique().eq(1).all():
        raise ValueError('The reference prediction must be fixed across runs.')
    probabilities = raw[['Reference_Prediction', 'Run_Prediction']].to_numpy()
    if not np.isfinite(probabilities).all() or not ((0 <= probabilities) & (probabilities <= 1)).all():
        raise ValueError('Predicted probabilities must be finite and between zero and one.')
    deviation = (raw['Run_Prediction'] - raw['Reference_Prediction']).abs()
    np.testing.assert_allclose(deviation, raw['Absolute_Difference'], atol=1e-14)
    sd = grouped['Run_Prediction'].std(ddof=0)
    return {
        'Defendants': len(grouped), 'Runs': runs, 'Rows': len(raw),
        'Mean_Defendant_SD': float(sd.mean()),
        'Max_Defendant_SD': float(sd.max()),
        'Mean_MAPE': float(deviation.groupby(raw['Defendant_ID']).mean().mean()),
    }


def prediction_instability_figures():
    """Read all test-fold raw CSVs; display Fold 1 without pooling folds."""
    rows, inputs = [], {}
    for experiment in EXPERIMENTS:
        fig, axes = plt.subplots(4, 2, figsize=(7.6, 9.8), sharex=True, sharey=True)
        for model, ax in zip(MODELS, axes.flat):
            for fold in range(1, 11):
                path = (SRC / 'metrics' / experiment / 'Prediction_Instability_Scatter' / model
                        / f'Prediction_Instability_Scatter_{experiment}_Test_Fold_{fold}_Raw.csv')
                raw = read(path)
                inputs[str(path)] = SOURCES[str(path)]
                stats = prediction_scatter_summary(raw)
                if stats['Defendants'] != 1235 or stats['Runs'] != (100 if experiment == 'Dataset' else 10):
                    raise ValueError(f'Unexpected test/run counts: {path}')
                # Independently confirm that the scatter and existing SD plots
                # describe the same saved predictions and the shared reference.
                sd_path = metric_path(experiment, 'Per_Defendant_Prediction_Variability', model,
                                      'Test', prefix='Raw', fold=fold)
                sd = read(sd_path)
                saved = sd.set_index('Defendant_ID')
                wide = raw.pivot(index='Defendant_ID', columns='Run', values='Run_Prediction')
                np.testing.assert_allclose(
                    wide, saved.loc[wide.index, wide.columns], rtol=1e-12, atol=1e-14,
                )
                np.testing.assert_allclose(
                    raw.groupby('Defendant_ID', sort=True)['Run_Prediction'].std(ddof=0),
                    saved.loc[wide.index, 'SD_Prediction'], rtol=1e-8, atol=1e-14,
                )
                reference_path = SRC / 'predictions' / f'Original_{model}_Predictions_Test_{fold}.csv'
                reference = read(reference_path)['Original'].to_numpy()
                np.testing.assert_allclose(
                    raw.groupby('Defendant_ID', sort=True)['Reference_Prediction'].first(), reference,
                    rtol=1e-12, atol=1e-14,
                )
                inputs[str(sd_path)] = SOURCES[str(sd_path)]
                inputs[str(reference_path)] = SOURCES[str(reference_path)]
                rows.append(dict(Experiment=experiment, Configuration=model, Fold=fold, **stats))
                if fold != 1:
                    continue
                ax.scatter(raw['Reference_Prediction'], raw['Run_Prediction'], s=1.2,
                           alpha=0.035 if experiment == 'Dataset' else 0.13,
                           color='tab:blue', linewidths=0, rasterized=True)
                overlay(ax, raw['Reference_Prediction'], raw['Run_Prediction'])
                ax.plot([0, 1], [0, 1], '--', color='0.2', lw=0.8)
                ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
                ax.set_title(model.replace('_', ' '), fontsize=11)
                ax.tick_params(labelsize=9)
                ax.grid(alpha=0.12)
                ax.text(0.025, 0.975,
                        f"Mean SD: {stats['Mean_Defendant_SD']:.4g}\nMAPE: {stats['Mean_MAPE']:.4g}",
                        transform=ax.transAxes, va='top', fontsize=9,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        fig.supxlabel('Reference-model predicted probability', fontsize=11, y=0.015)
        fig.supylabel('Repeated-fit predicted probability', fontsize=11, x=0.012)
        fig.legend(handles=[
            Line2D([0], [0], marker='o', ls='', color='tab:blue', label='Defendant/run predictions'),
            Line2D([0], [0], ls='--', color='0.2', label='Agreement'),
            Line2D([0], [0], color='tab:orange', label='Bin median / interquartile band'),
        ], loc='upper center', ncol=2, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0.035, 0.035, 1, 0.945), h_pad=1.0)
        stem = f'ch4_prediction_instability_{experiment.lower()}_test_fold1'
        fig.savefig(OUT / (stem + '.png'), dpi=180, bbox_inches='tight')
        save(fig, stem + '.pdf')
    fold_summary = pd.DataFrame(rows)
    fold_summary.to_csv(OUT / 'ch4_prediction_instability_fold_summary.csv', index=False)
    mean_summary = (fold_summary.groupby(['Experiment', 'Configuration'], sort=False)
                    [['Mean_Defendant_SD', 'Mean_MAPE']].mean().reset_index())
    mean_summary.to_csv(OUT / 'ch4_prediction_instability_summary.csv', index=False)
    representative_prediction_instability_figures()
    manifest = {
        'sources': inputs, 'figures': [p for p in PLOTS if 'prediction_instability_' in p],
        'display': 'Fold 1 test set: all eight configurations in separate experiment comparisons; '
                   'model-specific figures are separate by experiment, with off/on panels for LR, LSVC '
                   'and XGBoost and single panels for RF and MLP. No subsampling.',
        'aggregation': 'Empirical SD (ddof=0) and mean absolute reference deviation per defendant, '
                       'then equal-weight defendant and ten-fold means; no pooling of fits across folds.',
        'bands': 'Ten equal-count reference-ordered bins; pooled defendants and runs within each bin. '
                 'Bands are not per-defendant intervals or pure within-defendant dispersion.',
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (OUT / 'ch4_prediction_instability_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(mean_summary.to_string(index=False), flush=True)


def representative_prediction_instability_figures():
    """One figure per family and experiment; off/on panels where applicable."""
    for family, configurations in FAMILIES:
        display = 'XGBoost' if family == 'xgb' else family.upper()
        paired = len(configurations) == 2
        for experiment in EXPERIMENTS:
            fig, axes = plt.subplots(1, len(configurations), squeeze=False,
                                     figsize=(7.4 if paired else 4.0, 3.2),
                                     sharex=True, sharey=True)
            for ax, model in zip(axes[0], configurations):
                path = (SRC / 'metrics' / experiment / 'Prediction_Instability_Scatter' / model
                        / f'Prediction_Instability_Scatter_{experiment}_Test_Fold_1_Raw.csv')
                raw = read(path)
                stats = prediction_scatter_summary(raw)
                ax.scatter(raw['Reference_Prediction'], raw['Run_Prediction'], s=1.8,
                           alpha=0.05 if experiment == 'Dataset' else 0.2,
                           color='tab:blue', linewidths=0, rasterized=True)
                overlay(ax, raw['Reference_Prediction'], raw['Run_Prediction'])
                ax.plot([0, 1], [0, 1], '--', color='0.2', lw=0.8)
                ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1],
                       xlabel='Reference probability')
                title = f"{'Off' if model.endswith('_OFF') else 'On'}: {display}" if paired else display
                ax.set_title(title, fontsize=10)
                ax.tick_params(labelsize=9)
                ax.xaxis.label.set_size(10)
                ax.grid(alpha=0.12)
                ax.text(0.025, 0.975,
                        f"Mean SD: {stats['Mean_Defendant_SD']:.4g}\nMAPE: {stats['Mean_MAPE']:.4g}",
                        transform=ax.transAxes, va='top', fontsize=9,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
            axes[0, 0].set_ylabel('Repeated-fit probability', fontsize=10)
            fig.legend(handles=[
                Line2D([0], [0], marker='o', ls='', color='tab:blue', label='Predictions'),
                Line2D([0], [0], ls='--', color='0.2', label='Agreement'),
                Line2D([0], [0], color='tab:orange', label='Bin median / interquartile band'),
            ], loc='lower center', ncol=3 if paired else 2, frameon=False, fontsize=8)
            fig.tight_layout(rect=(0, 0.08 if paired else 0.14, 1, 1))
            stem = f'ch4_prediction_instability_{family}_{experiment.lower()}_test_fold1'
            fig.savefig(OUT / (stem + '.png'), dpi=180, bbox_inches='tight')
            save(fig, stem + '.pdf')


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--summary-only', action='store_true')
    modes.add_argument('--radar-only', action='store_true',
                       help='Build all radar plots and scores from the existing model-summary CSV.')
    modes.add_argument('--metric-radars-only', action='store_true',
                       help='Build the instability and performance radars, preserving the overall radar.')
    modes.add_argument('--prediction-scatter-only', action='store_true',
                       help='Build appendix and model-specific prediction scatters; audit all test-fold raw CSVs.')
    args = parser.parse_args()
    SRC, OUT = args.source_root.resolve(), args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                         'savefig.facecolor': 'white'})
    if args.prediction_scatter_only:
        prediction_instability_figures()
        return
    if args.radar_only or args.metric_radars_only:
        model_summary = read(OUT / 'ch4_model_summary.csv')
        if args.radar_only:
            radar_figure(model_summary)
        metric_radar_figures(model_summary)
        return
    record_metric_figures()
    model_summary = aggregate()
    if not args.summary_only:
        radar_figure(model_summary)
        metric_radar_figures(model_summary)
        fold_summaries()
        scatter_diagnostics()
        prediction_instability_figures()
        shap_figures()
    manifest = {'source_root': str(SRC), 'figures': PLOTS, 'sources': SOURCES,
                'aggregation': 'Equal-weight means of ten within-fold summaries; MRIP uses defined fold means.',
                'roc': '100-point FPR grid; average TPR across runs within each fold; endpoints 0 and 1.',
                'calibration': 'Ten uniform bins; outcomes repeated in defendant-major order matching flattened probabilities.',
                'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / 'ch4_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
