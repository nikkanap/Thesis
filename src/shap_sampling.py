# Reproducible evaluation-defendant subsets shared by both SHAP experiments.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

SHAP_SAMPLE_FRACTION = 0.10
SHAP_SAMPLE_SEED = 42

# Select ceil(fraction * N) rows, stratifying by outcome when feasible.
def select_shap_defendants(
    eval_ids, 
    outcomes, 
    fraction=SHAP_SAMPLE_FRACTION,
    seed=SHAP_SAMPLE_SEED
):
    ids = np.asarray(eval_ids).ravel()
    labels = np.asarray(outcomes).ravel()
    
    count = max(1, int(np.ceil(fraction * len(ids))))
    classes, class_counts = np.unique(labels, return_counts=True)
    stratified = (
        len(classes) > 1 
        and class_counts.min() >= 2
        and count >= len(classes) 
        and len(ids) - count >= len(classes)
    )
    
    if count == len(ids):
        positions = np.arange(len(ids))
    elif stratified:
        splitter = StratifiedShuffleSplit(
            n_splits=1, 
            test_size=count, 
            random_state=seed
        )
        _, positions = next(splitter.split(np.zeros((len(ids), 1)), labels))
    else:
        positions = np.random.default_rng(seed).choice(len(ids), size=count, replace=False)
        
    # Preserve source row order for alignment with raw and transformed features.
    positions = np.sort(positions)
    selection = pd.DataFrame({
        'Defendant_ID': ids[positions],
        'Row_Index': positions,
        'Observed_Outcome': labels[positions],
        'Sampling_Fraction': fraction,
        'Sampling_Seed': seed,
        'Population_Count': len(ids),
        'Sample_Count': count,
    })
    return positions, ids[positions], selection


# Choose validation subsets per fold and one test subset for all folds.
def prepare_shap_samples(
    validation_ids, 
    validation_outcomes, 
    test_ids,
    test_outcomes, 
    directory
):
    if len(validation_ids) != len(validation_outcomes):
        raise ValueError('Validation ID and outcome lists must have the same fold count.')
    
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    test_positions, selected_test_ids, test_selection = select_shap_defendants(
        test_ids, test_outcomes
    )
    
    test_selection.to_csv(directory / 'SHAP_Defendants_Test.csv', index=False)
    samples = {}
    for fold_id, (ids, outcomes) in enumerate(zip(validation_ids, validation_outcomes), 1):
        positions, selected_ids, selection = select_shap_defendants(ids, outcomes)
        selection.to_csv(
            directory / f'SHAP_Defendants_Validation_Fold_{fold_id}.csv', index=False
        )
        samples[('Validation', fold_id)] = (positions, selected_ids)
        samples[('Test', fold_id)] = (test_positions, selected_test_ids)
    return samples

# Apply same positional sample to raw DataFrames or scaled arrays.
def take_shap_rows(values, positions):
    return (
        values.iloc[positions]
        if isinstance(values, pd.DataFrame)
        else np.asarray(values)[positions]
    )
