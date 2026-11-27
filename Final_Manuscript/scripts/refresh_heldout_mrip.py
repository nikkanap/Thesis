"""Recalculate adapted MRIP from held-out validation predictions, without fitting models.

The validation partition is the labeled MRIP reference pool for its fold. Validation
queries exclude themselves; fixed-test outcomes are never used. Neighborhood scaling
is fitted on the actual bootstrap/fixed training partition, matching preprocessing.
This is a direct neighborhood adaptation of Zhang and Bose, not their surrogate model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'src'))
from runtime_metrics import MRIP_DELTA, MRIP_EPSILON, heldout_mrip_neighborhoods, heldout_mrip_values

MODELS = ['LR_OFF', 'LR_ON', 'LSVC_OFF', 'LSVC_ON', 'XGB_OFF', 'XGB_ON', 'RF', 'MLP']


def row_means(values):
    counts = np.isfinite(values).sum(axis=1)
    return np.divide(np.nansum(values, axis=1), counts,
                     out=np.full(len(values), np.nan), where=counts > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT.parent / 'src')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--replace-current', action='store_true',
                        help='Archive the old MRIP directories and install the recalculated results.')
    args = parser.parse_args()
    src = args.source_root.resolve()
    output = (args.output_root or src / 'metrics' / 'Heldout_MRIP').resolve()
    if output == (src / 'metrics').resolve():
        raise ValueError('Use a separate staging directory, not the current metrics root.')
    output.mkdir(parents=True, exist_ok=True)
    xfit = joblib.load(src / 'data/X_train_split_list.joblib')
    xval = joblib.load(src / 'data/X_val_list.joblib')
    yval = joblib.load(src / 'data/y_val_list.joblib')
    val_ids = joblib.load(src / 'data/val_ids_fold_list.joblib')
    xtest = joblib.load(src / 'data/X_test.joblib')
    test_ids = np.asarray(joblib.load(src / 'data/test_ids.joblib'))
    # Uncompressed Joblib arrays can be memory-mapped; no bootstrap reconstruction is needed.
    xboot = joblib.load(src / 'data/X_boot_list.joblib', mmap_mode='r')
    fold_results, input_hashes = [], {}
    for experiment, runs in [('Dataset', 100), ('Stochastic', 10)]:
        for fold in range(1, 11):
            ref = xval[fold - 1]
            ref_ids = np.asarray(val_ids[fold - 1])
            if not np.array_equal(ref.index, ref_ids):
                raise ValueError('Validation reference rows do not match saved defendant identifiers.')
            if set(xfit[fold - 1].index) & set(ref_ids):
                raise ValueError('MRIP reference defendants overlap outcome-model training defendants.')
            predictions = []
            for model in MODELS:
                path = src / 'predictions' / experiment / f'{model}_Predictions_Validation_{fold}.csv'
                frame = pd.read_csv(path)
                prefix = 'Bootstrap' if experiment == 'Dataset' else 'Random_Seed'
                if list(frame.columns) != [f'{prefix}_{run}' for run in range(1, runs + 1)]:
                    raise ValueError(f'Unexpected prediction run ordering: {path}')
                if frame.shape != (len(ref), runs):
                    raise ValueError(f'Unexpected reference prediction dimensions: {path}')
                predictions.append(frame.to_numpy())
                input_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            reference_predictions = np.stack(predictions, axis=-1)
            # Separate positional namespaces prevent equal test/validation ID numbers
            # from being mistaken for the same defendant during self-exclusion.
            queries = pd.concat([ref, xtest], ignore_index=True)
            values = np.empty((len(queries), runs, len(MODELS)))
            neighbor_counts = np.empty((len(queries), runs), dtype=int)
            for run in range(1, runs + 1):
                training = xboot[fold - 1][run - 1] if experiment == 'Dataset' else xfit[fold - 1]
                if set(training.index) & set(ref_ids):
                    raise ValueError('A training run contains held-out MRIP reference defendants.')
                neighborhoods, _, _ = heldout_mrip_neighborhoods(
                    training, ref, queries, np.arange(len(ref)), np.arange(len(queries)),
                    exclude_self=True,
                )
                values[:, run - 1], neighbor_counts[:, run - 1] = heldout_mrip_values(
                    neighborhoods, yval[fold - 1], reference_predictions[:, run - 1],
                )
            for evaluation, sl, ids in [('Validation', slice(0, len(ref)), ref_ids),
                                        ('Test', slice(len(ref), None), test_ids)]:
                counts = neighbor_counts[sl]
                for mi, model in enumerate(MODELS):
                    array = values[sl, :, mi]
                    means = row_means(array)
                    directory = output / experiment / 'MRIP' / model
                    directory.mkdir(parents=True, exist_ok=True)
                    run_label = 'Bootstrap' if experiment == 'Dataset' else 'Random Seed'
                    wide = pd.DataFrame(array, columns=[f'{run_label} {r}' for r in range(1, runs + 1)])
                    wide.insert(0, 'Defendant_ID', ids)
                    wide.insert(0, 'Fold', fold)
                    wide['Mean MRIP'] = means
                    wide.to_csv(directory / f'MRIP_{model}_{evaluation}.csv',
                                mode='w' if fold == 1 else 'a', header=fold == 1, index=False)
                    long = pd.DataFrame({'Defendant_ID': np.repeat(ids, runs), 'Fold': fold,
                                         'Run': np.tile(np.arange(1, runs + 1), len(ids)),
                                         'MRIP': array.ravel(), 'Neighbor_Count': counts.ravel()})
                    long.to_csv(directory / f'Per_Run_MRIP_{model}_{evaluation}.csv',
                                mode='w' if fold == 1 else 'a', header=fold == 1, index=False)
                    fold_results.append(dict(Experiment=experiment, Evaluation=evaluation,
                        Configuration=model, Fold=fold, MRIP_mean=float(np.nanmean(means)),
                        Evaluated_Defendant_Fold_Rows=len(ids),
                        Defined_Defendant_Fold_Rows=int(np.isfinite(means).sum()),
                        Total_Defendant_Runs=array.size, Defined_Defendant_Runs=int(np.isfinite(array).sum())))
            print(f'{experiment}: fold {fold}/10 complete.', flush=True)
    folds = pd.DataFrame(fold_results)
    folds.to_csv(output / 'mrip_by_fold.csv', index=False)
    keys = ['Experiment', 'Evaluation', 'Configuration']
    summary = folds.groupby(keys, sort=False).agg(MRIP_mean=('MRIP_mean', 'mean'),
                                                 MRIP_valid_folds=('MRIP_mean', 'count')).reset_index()
    counts = folds.groupby(keys, sort=False)[['Evaluated_Defendant_Fold_Rows', 'Defined_Defendant_Fold_Rows',
                    'Total_Defendant_Runs', 'Defined_Defendant_Runs']].sum().reset_index()
    counts['Defined_Mean_Coverage_Percent'] = 100 * counts.Defined_Defendant_Fold_Rows / counts.Evaluated_Defendant_Fold_Rows
    counts['Defined_Estimate_Coverage_Percent'] = 100 * counts.Defined_Defendant_Runs / counts.Total_Defendant_Runs
    counts.to_csv(output / 'mrip_coverage.csv', index=False)
    summary.to_csv(output / 'mrip_summary.csv', index=False)
    metadata = dict(reference_pool='Held-out validation partition for the corresponding fold',
                    validation_queries='Leave-self-out by defendant identity',
                    test_queries='Validation references only; no test outcomes are read',
                    scaler_fit='Actual bootstrap training sample or fixed training partition',
                    epsilon=MRIP_EPSILON, delta=MRIP_DELTA,
                    citation='Zhang and Bose (2024), Sections 3.1.2, 3.2 and 4.3.2',
                    adaptation='Direct neighborhood approximation; no surrogate reliability model',
                    source_prediction_hashes=input_hashes)
    (output / 'method.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if args.replace_current:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        archive = src / 'metrics' / 'MRIP_Reference_Archive' / stamp
        archive.mkdir(parents=True)
        for name in ['ch4_model_summary.csv', 'ch4_mrip_coverage.csv', 'ch4_radar_scores.csv']:
            old = ROOT / 'figures' / name
            if old.exists():
                shutil.copy2(old, archive / name)
        for experiment in ['Dataset', 'Stochastic']:
            current = src / 'metrics' / experiment / 'MRIP'
            archived = archive / experiment / 'MRIP'
            archived.parent.mkdir(parents=True)
            shutil.move(str(current), archived)
            shutil.move(str(output / experiment / 'MRIP'), current)
            shutil.copy2(output / 'method.json', current / 'method.json')
        shutil.copy2(output / 'mrip_coverage.csv', ROOT / 'figures/ch4_mrip_coverage.csv')
        print('Previous training-reference results archived at', archive, flush=True)
    print(summary.round(6).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
