import pandas as pd
import numpy as np
import shap

from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Constant variables
MRIP_EPSILON = 0.15
MRIP_DELTA = 0.5


def _evaluation_ids(X_eval, eval_ids):
    ids = np.asarray(eval_ids).ravel()
    if len(ids) != len(X_eval):
        raise ValueError('Evaluation rows and defendant IDs must have the same length.')
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Defendant IDs must be unique within an evaluation fold.')
    return ids

# ==================================================
# MODEL RELIABILITY FOR INDIVIDUAL PREDICTION (MRIP)
# ==================================================

# Finds held-out reference neighbors using scaling fitted only to the training data.
def heldout_mrip_neighborhoods(
    X_fit,
    X_reference,
    X_eval,
    reference_ids,
    eval_ids,
    *,
    exclude_self=False
):
    reference_ids = _evaluation_ids(X_reference, reference_ids)
    eval_ids = _evaluation_ids(X_eval, eval_ids)

    scaler = StandardScaler()
    scaler.fit(X_fit)
    reference_scaled = scaler.transform(X_reference)
    eval_scaled = scaler.transform(X_eval)

    nn = NearestNeighbors(radius=MRIP_DELTA)
    nn.fit(reference_scaled)
    neighborhoods = nn.radius_neighbors(eval_scaled, return_distance=False)

    # Exclude the same defendant by ID, while retaining other defendants with matching features.
    if exclude_self:
        filtered_neighborhoods = []
        for indices, defendant_id in zip(neighborhoods, eval_ids):
            other_defendants = reference_ids[indices] != defendant_id
            filtered_neighborhoods.append(indices[other_defendants])
        neighborhoods = filtered_neighborhoods

    return neighborhoods, scaler, reference_scaled


# Calculates the fraction of held-out neighbors whose prediction errors meet the MRIP tolerance.
def heldout_mrip_values(neighborhoods, y_reference, reference_probabilities):
    y = np.asarray(y_reference).ravel()
    probabilities = np.asarray(reference_probabilities, dtype=float)
    single_column = probabilities.ndim == 1

    # Treat one set of predictions as a single column during the calculation.
    if single_column:
        probabilities = probabilities.reshape(-1, 1)

    if probabilities.ndim != 2 or len(probabilities) != len(y):
        raise ValueError('Reference outcomes and probabilities must have matching rows.')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Adapted MRIP requires binary reference outcomes.')
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Reference probabilities must be finite and between zero and one.')

    within_tolerance = np.abs(y.reshape(-1, 1) - probabilities) <= MRIP_EPSILON
    counts = np.zeros(len(neighborhoods), dtype=int)
    values = np.full((len(neighborhoods), probabilities.shape[1]), np.nan)

    for i, neighborhood in enumerate(neighborhoods):
        indices = np.asarray(neighborhood).astype(int)
        counts[i] = len(indices)

        # Empty neighborhoods remain undefined rather than receiving a score of zero.
        if counts[i] == 0:
            continue
        if (indices < 0).any() or (indices >= len(y)).any():
            raise ValueError('Neighborhood indices fall outside the held-out reference pool.')

        # Add equal-weight contributions in the same order as the original calculation.
        weight = 1.0 / counts[i]
        values[i] = 0.0
        for index in indices:
            values[i] += weight * within_tolerance[index]

    if single_column:
        values = values[:, 0]

    return values, counts


def MRIP(
    X_ref,
    y_ref,
    chosen_X_eval, 
    chosen_eval_ids,
    model_name, 
    trained_model, 
    fold_id, 
    nth_run,
    *,
    X_fit,
    reference_ids,
    exclude_self=False,
):
    chosen_eval_ids = _evaluation_ids(chosen_X_eval, chosen_eval_ids)
    y_ref = np.asarray(y_ref).ravel()
    if len(y_ref) != len(X_ref):
        raise ValueError('Reference features and outcomes must have the same length.')
    indices, _, reference_scaled = heldout_mrip_neighborhoods(
        X_fit, X_ref, chosen_X_eval, reference_ids, chosen_eval_ids,
        exclude_self=exclude_self,
    )
    X_star = reference_scaled if not model_name.startswith(('RF', 'XGB')) else X_ref
    probabilities = trained_model.predict_proba(X_star)[:, 1]
    values, counts = heldout_mrip_values(indices, y_ref, probabilities)

    mrip_list = []
    for i, defendant_id in enumerate(chosen_eval_ids):
        mrip_list.append({
            'Defendant_ID': defendant_id,
            'Fold': fold_id,
            'Run': nth_run,
            'MRIP': values[i],
            'Neighbor_Count': counts[i],
        })
    return mrip_list


# Saves the MRIP results in csv files
def save_mrip_results(
    records, 
    csv_file_path, 
    run_label='Run'
):
    df = pd.DataFrame(records)

    # Retain coverage information for each defendant/run alongside the wide CSV.
    csv_path = Path(csv_file_path)
    df.to_csv(csv_path.with_name('Per_Run_' + csv_path.name), index=False)

    # Get run IDs and their corresponding column names
    run_ids = sorted(df['Run'].unique())
    run_columns = [f'{run_label} {run_id}' for run_id in run_ids]

    # Convert rows into columns for each run
    mrip_summary = df.pivot(
        index=['Fold', 'Defendant_ID'],
        columns='Run',
        values='MRIP'
    ).reset_index()

    # Rename run ID columns and clean the column's axis name (runs)
    mrip_summary = mrip_summary.rename(
        columns=dict(zip(run_ids, run_columns))
    )
    mrip_summary.columns.name = None

    # Calculate mean MRIP across runs
    mrip_summary['Mean MRIP'] = mrip_summary[run_columns].mean(axis=1)
    mrip_summary.to_csv(csv_file_path, index=False)
                  
# ====================================
# SHAPLEY ADDITIVE EXPLANATIONS (SHAP)
# ====================================

# Gets the raw shap values per run
def get_shap_values(
    X_ref,
    chosen_X_eval,
    chosen_eval_ids,
    feature_names,
    model_name,
    trained_model,
    nth_run,
    run_label='Run'
):
    chosen_eval_ids = _evaluation_ids(chosen_X_eval, chosen_eval_ids)
    if model_name.startswith(('RF', 'XGB')):
        X_ref_sample = shap.sample(
            X_ref,
            min(100, len(X_ref)),
            random_state=42,
        )
        explainer = shap.TreeExplainer(
            trained_model,
            data=X_ref_sample,
            feature_perturbation="interventional",
            model_output="probability"
        )
        shap_values = explainer.shap_values(chosen_X_eval)

    elif model_name.startswith(('LR', 'LSVC')):
        if model_name.startswith('LSVC'):
            explainer = shap.Explainer(
                trained_model.predict_proba,
                X_ref,
                seed=42
            )
            shap_values = explainer(chosen_X_eval).values
        else:
            # LR
            explainer = shap.LinearExplainer(
                trained_model,
                X_ref
            )
            shap_values = explainer(chosen_X_eval).values

    elif model_name == 'MLP':
        # Smaller background dataset
        X_ref_sample = shap.sample(
            X_ref,
            min(100, len(X_ref)),
            random_state=42
        )

        explainer = shap.KernelExplainer(
            trained_model.predict_proba,
            X_ref_sample
        )

        shap_values = explainer.shap_values(
            chosen_X_eval,
            nsamples=100
        )

    # Handle binary classification SHAP output
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    shap_values = np.asarray(shap_values)
    return {
        'Defendant_ID': np.repeat(chosen_eval_ids, len(feature_names)),
        'Feature': np.tile(feature_names, len(chosen_eval_ids)),
        f'{run_label}_{nth_run}': shap_values.flatten()
    }

# Saves the raw shap values in csv files
def save_shap_values(
    shap_records, 
    csv_file_path
):
    first = pd.DataFrame(shap_records[0])
    columns = {column: first[column].to_numpy() for column in first.columns}

    # Add the remaining runs' SHAP values
    for record in shap_records[1:]:
        run = pd.DataFrame(record)

        # Check that defendants and features match
        if not run[['Defendant_ID', 'Feature']].equals(
            first[['Defendant_ID', 'Feature']]
        ):
            raise ValueError('SHAP runs must contain the same defendants and features.')

        # Get the SHAP column name
        run_column = run.columns[2]

        # Add the SHAP values to the combined DataFrame
        if run_column in columns:
            raise ValueError(f'Duplicate SHAP run column: {run_column}')
        columns[run_column] = run[run_column].to_numpy()

    # Save to CSV
    pd.DataFrame(columns).to_csv(csv_file_path, index=False)
