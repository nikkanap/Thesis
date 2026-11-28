from functools import lru_cache
from pathlib import Path
import argparse
import hashlib
import json
import joblib
import re
from matplotlib.lines import Line2D
from sklearn.calibration import calibration_curve

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import shap

from matplotlib.patches import Patch
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    brier_score_loss, 
    mean_squared_error,
    accuracy_score, f1_score, precision_score, confusion_matrix
)

from itertools import combinations

import directory as dir
import csv_actions as csva

# Constant Variables
REFERENCE_RANDOM_SEED = 42
DFPR_THRESHOLD = 0.5
CII_THRESHOLD = 0.5
DCA_THRESHOLDS = np.linspace(0.01, 0.99, 99)

RACE_NAMES = [
    'race:African-American',
    'race:Asian',
    'race:Caucasian',
    'race:Native_American',
    'race:Hispanic',
    'race:Other'
]
MODEL_NAMES = ['LR_OFF', 'LR_ON', 'LSVC_OFF', 'LSVC_ON', 'XGB_OFF', 'XGB_ON', 'RF', 'MLP']
EVAL_NAMES = [ 'Validation', 'Test'] 

#Summarize y values across equally populated, x-ordered bins.
def _ordered_bin_summary(x_values, y_values, n_bins=10, percentiles=(25, 75)):
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[finite]
    y_values = y_values[finite]
    
    if not len(x_values):
        return tuple(np.array([]) for _ in range(4))

    order = np.argsort(x_values)
    bins = np.array_split(order, min(n_bins, len(order)))
    centers, medians, lowers, uppers = [], [], [], []
    
    for indices in bins:
        centers.append(float(np.median(x_values[indices])))
        medians.append(float(np.median(y_values[indices])))
        lower, upper = np.percentile(y_values[indices], percentiles)
        lowers.append(float(lower))
        uppers.append(float(upper))
        
    return tuple(np.asarray(values) for values in (centers, medians, lowers, uppers))

class PostMetrics:
    def __init__(
        self, 
        X_train, y_train,   # Training data (not split)
        X_val_list, y_val_list, val_defendant_ids_list,
        X_test, y_test, test_defendant_ids,     # Testing data  
        no_of_folds,        
        predictions_dir,  
        instability_type,
        force_reset
    ):
        self.force_reset = force_reset
        
        # Official Training data (not split yet to validation and bootstrapped samples)
        self.X_train = X_train
        self.y_train = y_train
        
        # Official Testing Data
        self.X_test = X_test
        self.y_test = y_test
        self.test_defendant_ids = test_defendant_ids
        
        # Validation Data Arrays
        self.X_val_list = X_val_list
        self.y_val_list = y_val_list
        self.val_defendant_ids_list = val_defendant_ids_list
        
        # Directory for predictions
        self.predictions_dir = predictions_dir
        self.ref_predictions_dir = 'predictions'
        self.instability_type = instability_type
        
        # Consistent Data
        self.no_of_folds = no_of_folds
        
        # Directory for metrics
        self.metrics_dir = f'metrics/{self.instability_type}'
        if self.force_reset:
            dir.clear_nested(self.metrics_dir)
    
    # Rebuilds metrics and figures using saved predictions and runtime results.
    def generate_results(self):
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                paths = [Path(self.metrics_dir) / 'MRIP' / model_name / f'MRIP_{model_name}_{eval_name}.csv']
                for fold_id in range(1, self.no_of_folds + 1):
                    paths.append(Path(self.metrics_dir) / 'shap_values' / model_name / f'SHAP_{model_name}_{eval_name}_Fold_{fold_id}.csv')
                for path in paths:
                    if not path.is_file():
                        raise FileNotFoundError(f'Missing saved runtime result: {path}')
        self.roc_auc()
        self.brier_score()
        self.calibration_curve()
        self.supplementary_metrics()
        self.per_defendant_prediction_variability()
        self.mean_prediction_vs_defendant_sd_plot()
        self.per_run_mean_absolute_error()
        self.mean_absolute_prediction_error()
        self.prediction_instability_scatter()
        self.classification_instability_index()
        self.top_k_jaccard()
        self.demographic_false_positive_rate()
        self.shap_analysis()

    # Prints the progress of a metric
    def print_metric_progress(
        self, eval_name, model_name, fold_id, metric_name=None,
        completed=None, total=None
    ):
        progress = f'{eval_name}, {model_name}, Fold {fold_id}/{self.no_of_folds}'
        if metric_name is not None:
            if completed is None or total is None:
                progress += f' - Getting {metric_name}...'
            else:
                progress += (
                    f' - Getting {metric_name}s... '
                    f'{round((completed / total) * 100)}%'
                )

        if completed == 100: 
            print(progress)
        else:
            print(progress, end='\r')
    
    # ================
    # GETTER FUNCTIONS
    # ================
    
    # Gets the defendant ids from the test or validation data
    def get_defendant_ids(self, eval_name, fold_id=None):
        return (
            self.test_defendant_ids
            if eval_name == 'Test'
            else self.val_defendant_ids_list[fold_id-1]
        )
    
    # Gets the y_values from the test or validation data
    def get_y_values(self, eval_name, fold_id=None):        
        return (
            self.y_test 
            if eval_name == 'Test' 
            else self.y_val_list[fold_id-1]
        )
    
    # Gets the eval (test or validation) values requested
    def get_eval_values(self, eval_name, fold_id=None):
        return (
            self.X_test 
            if eval_name == 'Test' 
            else self.X_val_list[fold_id-1]
        )
    
    # Gets the predictions per fold
    def get_predictions(self, model_name, eval_name, fold_id):
        csv_path = f'{self.predictions_dir}/{model_name}_Predictions_{eval_name}_{fold_id}.csv'
        return csva.load_csv_data(csv_path)                       
       
    # Get the comparison predictions for instability metrics.
    def get_reference_predictions(
        self, model_name, eval_name, fold_id, predictions=None
    ):
        csv_path = f'{self.ref_predictions_dir}/Original_{model_name}_Predictions_{eval_name}_{fold_id}.csv'
        ref_predictions = csva.load_csv_data(csv_path, 'Original')
        return ref_predictions
    
    # Gets the shap values
    def get_shap_values(self, shap_values_dir, model_name, eval_name, fold_id):
        csv_path = f'{shap_values_dir}/SHAP_{model_name}_{eval_name}_Fold_{fold_id}.csv'
        shap_values = csva.load_csv_data(csv_path)
        return shap_values.rename(columns={
            'defendant_id': 'Defendant_ID',
            'feature': 'Feature',
        })
    
    # Returns the csv file path
    def generate_csv_path(
        self, metric_dir, model_name, metric_name, eval_name, custom_title=None, fold_id=None,
    ):
        return (
            f'{metric_dir}/{custom_title if custom_title != None else 'Summary'}_{metric_name}_{model_name}_{self.instability_type}_{eval_name}.csv'
            if fold_id == None
            else f'{metric_dir}/{f'{custom_title}_' if custom_title != None else ''}{metric_name}_{model_name}_{self.instability_type}_{eval_name}_Fold_{fold_id}.csv'
        )
    
    
    # =======
    # METRICS
    # =======
    
    """
    Receiver Operating Characteristic - Area Under the Curve (ROC-AUC)
    - Performance Metric
    - AUC gives you an overall idea of how well your model is doing at sorting positives and negatives, 
      without being affected by the threshold you set for classification. 
    - A higher AUC means your model is doing good.
    """
    def roc_auc(self):
        print(f'[Metric] ROC-AUC')
        metric_name = 'ROC_AUC'
        
        for eval_name in EVAL_NAMES:
            # Store the per-model mean ROC curve so a single plot can compare
            # all models within each fold.
            fold_mean_curves = {
                fold_id: [] for fold_id in range(1, self.no_of_folds + 1)
            }
            mean_fpr = np.linspace(0, 1, 100)

            for model_name in MODEL_NAMES:
                roc_auc_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(roc_auc_dir)
                model_fold_curves = []
                
                summary_dict = {
                    'Fold': range(1, self.no_of_folds + 1),
                    f'Mean_{metric_name}': [],
                    f'STD_{metric_name}': [],
                }
                
                for fold_id in range(1, self.no_of_folds + 1):
                    predictions = self.get_predictions(model_name, eval_name, fold_id)
                    y_eval = np.asarray(self.get_y_values(eval_name, fold_id)).ravel()
                    
                    fold_csv_path = self.generate_csv_path(roc_auc_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    csva.save_to_csv(fold_csv_path, 'Run', predictions.columns)
                    
                    roc_aucs = []
                    tpr_list = []

                    for i, col in enumerate(predictions.columns, start=1):
                        self.print_metric_progress(eval_name, model_name, fold_id, 'ROC-AUC', i, len(predictions.columns))
                        y_pred_proba = predictions[col]
                        
                        roc_auc = roc_auc_score(y_eval, y_pred_proba)
                        roc_aucs.append(roc_auc)    
                        
                        # Plotting the ROC-AUC 
                        fpr, tpr, _ = roc_curve(y_eval, y_pred_proba)
                        
                        # Interpolate TPR to common FPR values
                        interp_tpr = np.interp(mean_fpr, fpr, tpr)
                        interp_tpr[0] = 0.0
                        tpr_list.append(interp_tpr)
                        
                    csva.save_to_csv(fold_csv_path, 'ROC_AUC_Score', roc_aucs)

                    mean_auc = np.mean(roc_aucs)
                    std_auc = np.std(roc_aucs, ddof=1)
                    summary_dict[f'Mean_{metric_name}'].append(mean_auc)
                    summary_dict[f'STD_{metric_name}'].append(std_auc)
                    
                    # ROC_AUC Curve
                    mean_tpr = np.mean(tpr_list, axis=0)
                    mean_tpr[-1] = 1.0
                    fold_mean_curves[fold_id].append({
                        'model_name': model_name,
                        'mean_tpr': mean_tpr,
                        'mean_auc': mean_auc,
                        'std_auc': std_auc,
                    })
                    model_fold_curves.append((fold_id, mean_tpr, mean_auc, std_auc))
                
                    plt.plot(mean_fpr, mean_tpr, label=f'Mean ROC (AUC = {mean_auc:.4f} ± {std_auc:.4f})')
                    plt.plot([0, 1], [0, 1], '--', label='Random Classifier')
                    plt.xlabel('False Positive Rate')
                    plt.ylabel('True Positive Rate')
                    plt.title(
                        f'{self.instability_type} - {model_name} - '
                        f'{eval_name} - ROC Curve - Fold {fold_id}'
                    )
                    plt.legend()
                    plt.tight_layout()
                    
                    img_file_path = (
                        f'{roc_auc_dir}/{metric_name}_{model_name}_'
                        f'{self.instability_type}_{eval_name}_Fold_{fold_id}_Mean.png'
                    )
                    plt.savefig(
                        img_file_path,
                        dpi=300,
                        bbox_inches='tight'
                    )
                    plt.close()
                    
                summary_csv_path = self.generate_csv_path(roc_auc_dir, model_name, metric_name, eval_name)
                csva.save_to_csv(summary_csv_path, data=summary_dict)

                # Compare every fold for this model without pooling the folds.
                by_model_dir = f'{self.metrics_dir}/{metric_name}/By_Model'
                dir.create_nested(by_model_dir)
                fig, ax = plt.subplots(figsize=(8, 6))
                for fold_id, mean_tpr, mean_auc, std_auc in model_fold_curves:
                    ax.plot(
                        mean_fpr,
                        mean_tpr,
                        label=(
                            f'Fold {fold_id} '
                            f'(AUC = {mean_auc:.4f} ± {std_auc:.4f})'
                        ),
                    )
                ax.plot([0, 1], [0, 1], '--', color='gray', label='Random Classifier')
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title(
                    f'{self.instability_type} - {model_name} - {eval_name} - '
                    f'Mean ROC Curves by Fold (All Folds)'
                )
                ax.legend(loc='lower right')
                fig.tight_layout()
                img_file_path = (
                    f'{by_model_dir}/{metric_name}_{model_name}_'
                    f'{self.instability_type}_{eval_name}_All_Folds_Mean.png'
                )
                fig.savefig(img_file_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                print()

            # Compare the mean ROC curve for every model in each fold.
            combined_roc_auc_dir = f'{self.metrics_dir}/{metric_name}/By_Fold'
            dir.create_nested(combined_roc_auc_dir)
            for fold_id, model_curves in fold_mean_curves.items():
                fig, ax = plt.subplots(figsize=(8, 6))
                for curve in model_curves:
                    ax.plot(
                        mean_fpr,
                        curve['mean_tpr'],
                        label=(
                            f"{curve['model_name']} "
                            f"(AUC = {curve['mean_auc']:.4f} "
                            f"± {curve['std_auc']:.4f})"
                        ),
                    )

                ax.plot([0, 1], [0, 1], '--', color='gray', label='Random Classifier')
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title(
                    f'{self.instability_type} - {eval_name} - '
                    f'Mean ROC Curves by Model - Fold {fold_id}'
                )
                ax.legend(loc='lower right')
                fig.tight_layout()

                img_file_path = (
                    f'{combined_roc_auc_dir}/ROC_AUC_Models_'
                    f'{self.instability_type}_{eval_name}_Fold_{fold_id}_Mean.png'
                )
                fig.savefig(img_file_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
        
    """
    Brier Score
    - Performance metric
    - Brier Score can take on any value between 0 and 1, with 0 being the best score 
      achievable and 1 being the worst score achievable. 
    - The lower the Brier Score, the more accurate the prediction(s).
    """
    def brier_score(self):
        print('[Metric] Brier Score')
        metric_name = 'Brier_Score'
        
        for eval_name in EVAL_NAMES:            
            for model_name in MODEL_NAMES:         
                brier_score_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(brier_score_dir)
                
                summary_dict = {
                    'Fold': range(1, self.no_of_folds + 1),
                    f'Mean_{metric_name}': [],
                    f'STD_{metric_name}': [],
                }
                
                for fold_id in range(1, self.no_of_folds + 1):
                    y_eval = np.asarray(self.get_y_values(eval_name, fold_id)).ravel()             
                    predictions = self.get_predictions(model_name, eval_name, fold_id=fold_id)
                    
                    fold_csv_path = self.generate_csv_path(brier_score_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    csva.save_to_csv(fold_csv_path, 'Run', predictions.columns)
                    
                    brier_score_list = []
                    for i, col in enumerate(predictions.columns, start=1):
                        self.print_metric_progress(eval_name, model_name, fold_id, 'Brier Score', i, len(predictions.columns))
                        y_pred_proba = predictions[col]
                        
                        brier_score = brier_score_loss(y_eval, y_pred_proba)
                        brier_score_list.append(brier_score)
                        
                    csva.save_to_csv(fold_csv_path, metric_name, brier_score_list)
                    
                    summary_dict[f'Mean_{metric_name}'].append(np.mean(brier_score_list))
                    summary_dict[f'STD_{metric_name}'].append(np.std(brier_score_list, ddof=1))
                
                summary_csv_path = self.generate_csv_path(brier_score_dir, model_name, metric_name, eval_name)
                csva.save_to_csv(summary_csv_path, data=summary_dict)
                print()
    
    """
    Calibration Curve
    - Performance metric
    - Calibration curves are used to evaluate how calibrated a classifier is i.e., how the probabilities of predicting each class label differ. 
      The x-axis represents the average predicted probability in each bin. 
      The y-axis is the ratio of positives (the proportion of positive predictions). 
    - The curve of the ideal calibrated model is a linear straight line from (0, 0) moving linearly. 
    """
    def calibration_curve(self):
        print('[Metric] Calibration Curve')
        metric_name = 'Calibration_Curve'

        for eval_name in EVAL_NAMES:
            pooled_predictions_by_fold = {
                fold_id: {}
                for fold_id in range(1, self.no_of_folds + 1)
            }

            for model_name in MODEL_NAMES:
                cal_curve_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(cal_curve_dir)

                mse_summary_records = []
                for fold_id in range(1, self.no_of_folds + 1):
                    y_eval = np.asarray(self.get_y_values(eval_name, fold_id)).ravel()
                    predictions = self.get_predictions(model_name, eval_name, fold_id=fold_id)

                    # Pool all samples from all runs into one curve per model/fold.
                    pooled_predictions_by_fold[fold_id][model_name] = (
                        np.repeat(y_eval, predictions.shape[1]),
                        predictions.to_numpy(dtype=float).ravel(),
                    )

                    mse_scores = []
                    for i, col in enumerate(predictions.columns, start=1):
                        self.print_metric_progress(eval_name, model_name, fold_id, 'Calibration Curve', i, len(predictions.columns))
                        y_pred_proba = predictions[col]

                        # Preserve per-run probability error summaries.
                        run_mse = (
                            mean_squared_error(y_eval, y_pred_proba)
                            if np.unique(y_eval).size > 1
                            else np.nan
                        )
                        mse_scores.append(run_mse)

                    mean_mse = np.nanmean(mse_scores)
                    std_mse = np.nanstd(mse_scores, ddof=1)

                    mse_label = 'Outcome_MSE'
                    per_run_mse_path = self.generate_csv_path(cal_curve_dir, model_name, metric_name, eval_name, custom_title='MSE', fold_id=fold_id)
                    mse_outcome_dict = {
                        'Run': predictions.columns,
                        mse_label: mse_scores,
                    }
                    csva.save_to_csv(per_run_mse_path, data=mse_outcome_dict)
                    
                    mse_summary_records.append({
                        'Fold': fold_id,
                        f'Mean_{mse_label}': mean_mse,
                        f'SD_{mse_label}': std_mse
                    })

                mse_summary_path = self.generate_csv_path(cal_curve_dir, model_name, metric_name, eval_name, custom_title='MSE_Summary')
                csva.save_to_csv(mse_summary_path, data=pd.DataFrame(mse_summary_records))

                # Keep each fold separate, pooling only its repeated runs.
                by_model_dir = f'{self.metrics_dir}/{metric_name}/By_Model'
                dir.create_nested(by_model_dir)
                n_bins = 10
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot([0, 1], [0, 1], 'k:', label='Perfectly calibrated')
                for fold_id, predictions_by_model in pooled_predictions_by_fold.items():
                    y_pooled, p_pooled = predictions_by_model[model_name]
                    pooled_mse = mean_squared_error(y_pooled, p_pooled)
                    CalibrationDisplay.from_predictions(
                        y_pooled,
                        p_pooled,
                        n_bins=n_bins,
                        strategy='uniform',
                        ax=ax,
                        ref_line=False,
                        name=f'Fold {fold_id} (MSE={pooled_mse:.3f})',
                        marker='o',
                    )
                ax.set_xlabel('Mean Predicted Recidivism Probability')
                ax.set_ylabel('Proportion of Defendants with is_recid = 1')
                ax.set_title(
                    f'{self.instability_type} Instability - {model_name} - '
                    f'{eval_name} - Calibration Curves by Fold (All Folds)'
                )
                ax.text(
                    0.02, 0.98,
                    f'Bins: {n_bins} (uniform); all runs pooled within each fold',
                    transform=ax.transAxes,
                    verticalalignment='top',
                    bbox=dict(facecolor='white', alpha=0.8),
                )
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.legend()
                fig.tight_layout()
                img_file_path = (
                    f'{by_model_dir}/{metric_name}_{model_name}_'
                    f'{self.instability_type}_{eval_name}_All_Folds.png'
                )
                fig.savefig(img_file_path, dpi=300, bbox_inches='tight')
                plt.close(fig)

            # Draw one pooled calibration curve per model for each fold.
            comparison_dir = f'{self.metrics_dir}/{metric_name}/By_Fold'
            dir.create_nested(comparison_dir)
            n_bins = 10
            for fold_id, predictions_by_model in pooled_predictions_by_fold.items():
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.plot([0, 1], [0, 1], 'k:', label='Perfectly calibrated')

                for model_name in MODEL_NAMES:
                    y_pooled, p_pooled = predictions_by_model[model_name]
                    pooled_mse = mean_squared_error(y_pooled, p_pooled)
                    CalibrationDisplay.from_predictions(
                        y_pooled,
                        p_pooled,
                        n_bins=n_bins,
                        strategy='uniform',
                        ax=ax,
                        ref_line=False,
                        name=f'{model_name} (MSE={pooled_mse:.3f})',
                        marker='o',
                    )

                ax.set_xlabel('Mean Predicted Recidivism Probability')
                ax.set_ylabel('Proportion of Defendants with is_recid = 1')
                ax.set_title(
                    f'{self.instability_type} Instability - '
                    f'{eval_name} - Calibration Curve - Fold {fold_id} '
                    f'(All Runs Pooled)'
                )
                ax.text(
                    0.02, 0.98,
                    f'Bins: {n_bins} (uniform)',
                    transform=ax.transAxes,
                    verticalalignment='top',
                    bbox=dict(facecolor='white', alpha=0.8)
                )
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.legend()
                fig.tight_layout()
                img_file_path = (
                    f'{comparison_dir}/{metric_name}_{self.instability_type}_'
                    f'{eval_name}_Fold_{fold_id}.png'
                )
                fig.savefig(img_file_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
            print()
    
    # Supplementary metrics
    def supplementary_metrics(self):
        print('[Metric] Supplementary Metrics')
        metric_name = 'Supplementary_Metrics'
        metric_columns = ['F1', 'Precision', 'Accuracy', 'FPR', 'TPR']

        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                metric_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(metric_dir)
                summary_records = []

                for fold_id in range(1, self.no_of_folds + 1):
                    predictions = self.get_predictions(model_name, eval_name, fold_id)
                    y_eval = np.asarray(self.get_y_values(eval_name, fold_id)).ravel().astype(int)
                    run_records = []

                    for i, col in enumerate(predictions.columns, start=1):
                        self.print_metric_progress(
                            eval_name,
                            model_name,
                            fold_id,
                            'Supplementary Metrics',
                            i,
                            len(predictions.columns),
                        )
                        y_pred = (predictions[col].to_numpy() >= DFPR_THRESHOLD).astype(int)
                        tn, fp, fn, tp = confusion_matrix(
                            y_eval,
                            y_pred,
                            labels=[0, 1],
                        ).ravel()

                        run_records.append({
                            'Run': col,
                            'Threshold': DFPR_THRESHOLD,
                            'F1': f1_score(y_eval, y_pred, zero_division=0),
                            'Precision': precision_score(y_eval, y_pred, zero_division=0),
                            'Accuracy': accuracy_score(y_eval, y_pred),
                            'FPR': fp / (fp + tn) if (fp + tn) else np.nan,
                            'TPR': tp / (tp + fn) if (tp + fn) else np.nan,
                        })

                    run_path = self.generate_csv_path(
                        metric_dir,
                        model_name,
                        metric_name,
                        eval_name,
                        custom_title='Per_Run',
                        fold_id=fold_id,
                    )
                    run_df = pd.DataFrame(run_records)
                    run_df.to_csv(run_path, index=False)

                    summary_record = {'Fold': fold_id}
                    for metric in metric_columns:
                        values = run_df[metric].to_numpy(dtype=float)
                        valid_values = values[np.isfinite(values)]
                        summary_record[f'Mean_{metric}'] = (
                            float(np.mean(valid_values)) if len(valid_values) else np.nan
                        )
                        summary_record[f'SD_{metric}'] = (
                            float(np.std(valid_values, ddof=1))
                            if len(valid_values) > 1 else np.nan
                        )
                    summary_records.append(summary_record)

                summary_path = self.generate_csv_path(
                    metric_dir,
                    model_name,
                    metric_name,
                    eval_name,
                    custom_title='Summary',
                )
                pd.DataFrame(summary_records).to_csv(summary_path, index=False)
                print()

    # Prediction instability across defendants and model runs
    """
    Per Defendant Prediction Variability
    - Summarizes each defendant's empirical prediction distribution.
    - Adapted from Dusenberry et al. (2020)
    - For R equally weighted fits, use SD_i = sqrt(mean_r((p_ir - mean_i)^2)). This explicitly chooses denominator R (ddof=0); 
    - Across-defendant summaries and percentile intervals are additional diagnostics.
    """
    def per_defendant_prediction_variability(self):
        print('[Metric] Per-Defendant Prediction Variability')
        metric_name = 'Per_Defendant_Prediction_Variability'

        for eval_name in EVAL_NAMES:
            fold_model_instability = {
                fold_id: {}
                for fold_id in range(1, self.no_of_folds + 1)
            }

            for model_name in MODEL_NAMES:
                metric_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(metric_dir)
                summary_records = []

                for fold_id in range(1, self.no_of_folds + 1):
                    predictions = self.get_predictions(model_name, eval_name, fold_id)
                    defendant_ids = np.asarray(self.get_defendant_ids(eval_name, fold_id)).ravel()
                    run_values = predictions.to_numpy(dtype=float)
                    
                    mean_predictions = np.mean(run_values, axis=1)
                    # Dispersion over fits for each defendant, not over defendants.
                    sd_predictions = np.std(run_values, axis=1, ddof=0)
                    
                    lower_95, upper_95 = np.percentile(run_values, [2.5, 97.5], axis=1)
                    interval_widths = upper_95 - lower_95
                    fold_model_instability[fold_id][model_name] = sd_predictions

                    raw_records = predictions.copy()
                    raw_records.insert(0, 'Defendant_ID', defendant_ids)
                    raw_records['Mean_Prediction'] = mean_predictions
                    raw_records['SD_Prediction'] = sd_predictions
                    raw_records['Lower_95'] = lower_95
                    raw_records['Upper_95'] = upper_95
                    raw_records['Prediction_Interval_Width'] = interval_widths
                    raw_path = self.generate_csv_path(metric_dir, model_name, metric_name, eval_name, custom_title='Raw', fold_id=fold_id)
                    raw_records.to_csv(raw_path, index=False)

                    summary_records.append({
                        'Fold': fold_id,
                        'Defendant_Count': len(defendant_ids),
                        'Run_Count': run_values.shape[1],
                        'SD_DDOF': 0,
                        'Mean_Defendant_SD': float(np.mean(sd_predictions)),
                        'Median_Defendant_SD': float(np.median(sd_predictions)),
                        'P2_5_Defendant_SD': float(np.percentile(sd_predictions, 2.5)),
                        'P97_5_Defendant_SD': float(np.percentile(sd_predictions, 97.5)),
                        'Mean_95PI_Width': float(np.mean(interval_widths)),
                        'Median_95PI_Width': float(np.median(interval_widths)),
                    })

                summary_path = self.generate_csv_path(
                    metric_dir,
                    model_name,
                    metric_name,
                    eval_name,
                    custom_title='Summary',
                )
                pd.DataFrame(summary_records).to_csv(summary_path, index=False)

            # Compare all models' per-defendant instability across folds.
            plot_dir = f'{self.metrics_dir}/{metric_name}/By_Evaluation'
            dir.create_nested(plot_dir)
            colors = plt.get_cmap('tab10')
            fold_ids = list(fold_model_instability)
            group_width = 0.8
            model_spacing = group_width / len(MODEL_NAMES)
            model_offsets = (
                np.arange(len(MODEL_NAMES)) - (len(MODEL_NAMES) - 1) / 2
            ) * model_spacing
            box_positions = []
            model_predictions = []
            fold_tick_labels = []

            for fold_id in fold_ids:
                fold_tick_labels.append(f'Fold {fold_id}')
                for model_index, model_name in enumerate(MODEL_NAMES):
                    model_predictions.append(fold_model_instability[fold_id][model_name])
                    box_positions.append(fold_id + model_offsets[model_index])

            fig, ax = plt.subplots(figsize=(max(10, 2.4 * len(fold_ids)), 6))
            boxplot = ax.boxplot(
                model_predictions,
                positions=box_positions,
                widths=model_spacing * 0.8,
                whis=(2.5, 97.5),
                patch_artist=True,
                showfliers=False,
            )
            for i, box in enumerate(boxplot['boxes']):
                box.set_facecolor(colors(i % len(MODEL_NAMES)))
                box.set_alpha(0.45)

            ax.set_xticks(fold_ids, fold_tick_labels)
            ax.set_xlabel('Fold')
            ax.set_ylabel('Per-Defendant SD Across Runs')
            ax.set_title(
                f'{self.instability_type} - {eval_name} - '
                'Prediction Instability Across Defendants and Folds'
            )
            ax.text(
                0.02,
                0.98,
                'Each box summarizes defendants’ SD across runs',
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.8),
            )
            ax.legend(
                handles=[
                    Patch(facecolor=colors(i), alpha=0.45, label=model_name)
                    for i, model_name in enumerate(MODEL_NAMES)
                ],
                title='Model',
            )
            ax.autoscale(axis='y', tight=True)
            fig.tight_layout()
            plot_path = (
                f'{plot_dir}/{metric_name}_{self.instability_type}_'
                f'{eval_name}_Across_Folds.png'
            )
            fig.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
            print()

    def mean_prediction_vs_defendant_sd_plot(self):
        print('[Plot] Mean Predicted Probability vs Per-Defendant SD')
        metric_name = 'Per_Defendant_Prediction_Variability'

        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                metric_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                for fold_id in range(1, self.no_of_folds + 1):
                    raw_path = self.generate_csv_path(
                        metric_dir, model_name, metric_name, eval_name,
                        custom_title='Raw', fold_id=fold_id,
                    )
                    variability = pd.read_csv(raw_path)
                    means = variability['Mean_Prediction'].to_numpy(dtype=float)
                    sds = variability['SD_Prediction'].to_numpy(dtype=float)
                    outcomes = np.asarray(
                        self.get_y_values(eval_name, fold_id)
                    ).ravel()

                    fig, ax = plt.subplots(figsize=(7, 6))
                    for outcome, label, color in [
                        (0, 'Observed non-recidivists', 'tab:blue'),
                        (1, 'Observed recidivists', 'tab:orange'),
                    ]:
                        mask = outcomes == outcome
                        if np.any(mask):
                            ax.scatter(
                                means[mask], sds[mask], s=18, alpha=0.4,
                                edgecolors='none', color=color, label=label,
                            )
                            
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, max(0.01, float(np.max(sds)) * 1.1))
                    ax.set_xlabel('Mean Predicted Probability Across Runs')
                    ax.set_ylabel('Per-Defendant SD Across Runs')
                    ax.set_title(
                        f'{self.instability_type} - {model_name} - {eval_name}\n'
                        f'Fold {fold_id} - Mean Predicted Probability vs SD'
                    )
                    ax.legend(loc='best', fontsize=8)
                    ax.grid(alpha=0.2)
                    fig.tight_layout()
                    plot_path = (
                        f'{metric_dir}/Mean_Prediction_SD_'
                        f'{self.instability_type}_{eval_name}_Fold_{fold_id}.png'
                    )
                    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close(fig)

    """
    Calculate MAE per run and summarize its mean and median across runs.
    Per Run Mean Absolute Error
    - MAE_r = mean_i(abs(y_i - p_ir)), following Trick, Rothkopf, and Jakel (2023)
    - Here p_ir is a predicted probability and y_i is the observed binary label. 
    - The 2.5th and 97.5th percentiles are used only for boxplot whiskers.
    """
    def per_run_mean_absolute_error(self):
        print('[Metric] Per-run Mean Absolute Error (MAE)')
        metric_name = 'Per_Run_MAE'

        for eval_name in EVAL_NAMES:
            fold_model_errors = {
                fold_id: {}
                for fold_id in range(1, self.no_of_folds + 1)
            }

            for model_name in MODEL_NAMES:
                pe_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(pe_dir)

                summary_csv_path = self.generate_csv_path(
                    pe_dir, model_name, metric_name, eval_name
                )
                summary_dict = {
                    'Fold': [],
                    'Mean_MAE': [],
                    'Median_MAE': [],
                }
                fold_run_errors = []

                for fold_id in range(1, self.no_of_folds + 1):
                    self.print_metric_progress(
                        eval_name, model_name, fold_id,
                        'Per-run Mean Absolute Error (MAE)', 100
                    )
                    predictions = self.get_predictions(
                        model_name, eval_name, fold_id
                    )
                    y_eval = np.asarray(
                        self.get_y_values(eval_name, fold_id)
                    ).ravel()

                    errors = np.abs(y_eval[:, np.newaxis] - predictions)
                    raw_csv_path = self.generate_csv_path(
                        pe_dir, model_name, metric_name, eval_name,
                        fold_id=fold_id
                    )
                    csva.save_to_csv(raw_csv_path, data=errors)

                    # Summarize the mean absolute error for each run.
                    mean_errors = np.mean(errors, axis=0)
                    flat_mean_errors = mean_errors.to_numpy().flatten()
                    fold_run_errors.append(flat_mean_errors)
                    fold_model_errors[fold_id][model_name] = flat_mean_errors

                    summary_dict['Fold'].append(fold_id)
                    summary_dict['Mean_MAE'].append(np.mean(flat_mean_errors))
                    summary_dict['Median_MAE'].append(
                        np.median(flat_mean_errors)
                    )

                csva.save_to_csv(summary_csv_path, data=summary_dict)

                # Plot one box for each fold, showing this model's run errors.
                fig, ax = plt.subplots(
                    figsize=(max(9, 1.2 * self.no_of_folds), 6)
                )
                boxplot = ax.boxplot(
                    fold_run_errors,
                    tick_labels=[
                        f'Fold {fold_id}'
                        for fold_id in range(1, self.no_of_folds + 1)
                    ],
                    whis=(2.5, 97.5),
                    notch=True,
                    patch_artist=True,
                    showfliers=False,
                )
                boxplot_color = plt.get_cmap('tab10')(
                    MODEL_NAMES.index(model_name)
                )
                for box in boxplot['boxes']:
                    box.set_facecolor(boxplot_color)
                    box.set_alpha(0.45)

                ax.set_xlabel('Fold')
                ax.set_ylabel('Per-run Mean Absolute Error (MAE)')
                ax.set_title(
                    f'{self.instability_type} - {model_name} - Per-run MAE '
                    f'Across Folds - {eval_name}\n'
                    'Central 95% empirical range across runs'
                )
                ax.autoscale(axis='y', tight=True)
                fig.tight_layout()
                plot_path = (
                    f'{pe_dir}/{metric_name}_{model_name}_'
                    f'{self.instability_type}_{eval_name}_'
                    'Across_Folds_Boxplot.png'
                )
                fig.savefig(plot_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                print()

            # Compare all models within each fold in a By_Evaluation summary.
            comparison_dir = f'{self.metrics_dir}/{metric_name}/By_Evaluation'
            dir.create_nested(comparison_dir)
            fold_ids = list(fold_model_errors)
            group_width = 0.8
            model_spacing = group_width / len(MODEL_NAMES)
            model_offsets = (
                np.arange(len(MODEL_NAMES)) - (len(MODEL_NAMES) - 1) / 2
            ) * model_spacing
            box_positions = []
            model_errors = []

            for fold_id in fold_ids:
                for model_index, model_name in enumerate(MODEL_NAMES):
                    model_errors.append(
                        fold_model_errors[fold_id][model_name]
                    )
                    box_positions.append(fold_id + model_offsets[model_index])

            fig, ax = plt.subplots(
                figsize=(max(10, 2.4 * len(fold_ids)), 6)
            )
            boxplot = ax.boxplot(
                model_errors,
                positions=box_positions,
                widths=model_spacing * 0.8,
                whis=(2.5, 97.5),
                patch_artist=True,
                showfliers=False,
            )
            colors = plt.get_cmap('tab10')
            for index, box in enumerate(boxplot['boxes']):
                box.set_facecolor(colors(index % len(MODEL_NAMES)))
                box.set_alpha(0.45)

            ax.set_xticks(
                fold_ids, [f'Fold {fold_id}' for fold_id in fold_ids]
            )
            ax.set_xlabel('Fold')
            ax.set_ylabel('Per-run Mean Absolute Error (MAE)')
            ax.set_title(
                f'{self.instability_type} - Per-run MAE '
                f'Across Folds - {eval_name}\n'
                'Central 95% empirical range across runs'
            )
            ax.legend(
                handles=[
                    Patch(
                        facecolor=colors(index),
                        alpha=0.45,
                        label=model_name,
                    )
                    for index, model_name in enumerate(MODEL_NAMES)
                ],
                title='Model',
            )
            ax.autoscale(axis='y', tight=True)
            fig.tight_layout()
            plot_path = (
                f'{comparison_dir}/{metric_name}_{self.instability_type}_'
                f'{eval_name}_Across_Folds_Boxplot.png'
            )
            fig.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close(fig)

    # Instability metric: run predictions relative to a reference prediction.
    def mean_absolute_prediction_error(self):
        print('[Metric] Mean Absolute Prediction Error (MAPE)')
        metric_name = 'MAPE'
            
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                mape_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(mape_dir)

                summary_dict = {
                    'Fold': [f'Fold_{i}' for i in range(1, self.no_of_folds + 1)],
                    'Mean_MAPE': [],
                }
                
                for fold_id in range(1, self.no_of_folds + 1):
                    self.print_metric_progress(eval_name, model_name, fold_id, 'Mean Absolute Prediction Error', 100)
                    predictions = self.get_predictions(model_name, eval_name, fold_id=fold_id)
                    ref_predictions = self.get_reference_predictions(
                        model_name, eval_name, fold_id, predictions
                    ).to_numpy(dtype=float)
                    mape_per_defendant = np.abs(
                        predictions.to_numpy(dtype=float)
                        - ref_predictions[:, np.newaxis]
                    ).mean(axis=1)

                    fold_csv_path = self.generate_csv_path(mape_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    pd.DataFrame({
                        'Defendant_ID': self.get_defendant_ids(eval_name, fold_id),
                        'Reference_Prediction': ref_predictions,
                        'MAPE': mape_per_defendant,
                    }).to_csv(fold_csv_path, index=False)
                    
                    summary_dict['Mean_MAPE'].append(np.mean(mape_per_defendant))
                print()
                    
                summary_csv_path = self.generate_csv_path(mape_dir, model_name, metric_name, eval_name)
                csva.save_to_csv(summary_csv_path, data=summary_dict)

    # Plot each defendant's MAPE against their reference prediction
    def mape_instability_plot(self):
        print('[Plot] MAPE Instability Plot')
        metric_name = 'MAPE'

        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                mape_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                for fold_id in range(1, self.no_of_folds + 1):
                    csv_path = self.generate_csv_path(
                        mape_dir,
                        model_name,
                        metric_name,
                        eval_name,
                        fold_id=fold_id,
                    )
                    mape_data = pd.read_csv(csv_path)
                    x_values = mape_data['Reference_Prediction'].to_numpy(dtype=float)
                    y_values = mape_data['MAPE'].to_numpy(dtype=float)
                    bin_x, bin_median, bin_lower, bin_upper = _ordered_bin_summary(
                        x_values, y_values, percentiles=(25, 75)
                    )

                    fig, ax = plt.subplots(figsize=(7, 6))
                    ax.scatter(
                        x_values,
                        y_values,
                        s=18,
                        alpha=0.35,
                        edgecolors='none',
                        label='Defendants',
                    )
                    if len(bin_x):
                        ax.fill_between(
                            bin_x,
                            bin_lower,
                            bin_upper,
                            color='darkorange',
                            alpha=0.32,
                            label='25th–75th percentile by risk bin',
                        )
                        ax.plot(
                            bin_x,
                            bin_median,
                            color='darkorange',
                            linewidth=2,
                            marker='o',
                            markersize=4,
                            label='Median MAPE by risk bin',
                        )
                    x_range = float(np.ptp(x_values)) if len(x_values) else 0.0
                    x_padding = max(0.01, x_range * 0.04)
                    x_min = max(0.0, float(np.min(x_values)) - x_padding)
                    x_max = min(1.0, float(np.max(x_values)) + x_padding)
                    y_max = min(1.0, max(0.02, float(np.max(y_values)) * 1.12))
                    ax.set_xlim(x_min, x_max if x_max > x_min else min(1.0, x_min + 0.02))
                    ax.set_ylim(0, y_max)
                    ax.set_xlabel(
                        f'Reference Prediction (seed {REFERENCE_RANDOM_SEED})'
                        if self.instability_type == 'Stochastic'
                        else 'Reference Prediction'
                    )
                    ax.set_ylabel('Per-Defendant Mean Absolute Prediction Error')
                    ax.set_title(
                        f'{self.instability_type} - {model_name} - {eval_name} '
                        f'- Fold {fold_id} - MAPE Instability'
                    )
                    ax.text(
                        0.98,
                        0.97,
                        f'Defendants: {len(y_values):,}\n'
                        f'Mean MAPE: {np.mean(y_values):.4f}\n'
                        f'Median MAPE: {np.median(y_values):.4f}\n'
                        f'95th percentile: {np.percentile(y_values, 95):.4f}',
                        transform=ax.transAxes,
                        ha='right',
                        va='top',
                        bbox=dict(facecolor='white', edgecolor='0.8', alpha=0.9),
                    )
                    ax.legend(loc='best', fontsize=8)
                    ax.grid(alpha=0.2)
                    fig.tight_layout()

                    plot_path = (
                        f'{mape_dir}/MAPE_Instability_{self.instability_type}_'
                        f'{eval_name}_Fold_{fold_id}.png'
                    )
                    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close(fig)

    # Compare each run's prediction with the reference for each evaluation individual.
    def prediction_instability_scatter(self):
        print('[Metric] Prediction Instability Scatter')
        metric_dir = f'{self.metrics_dir}/Prediction_Instability_Scatter'
        dir.create_nested(metric_dir)

        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                model_dir = f'{metric_dir}/{model_name}'
                dir.create_nested(model_dir)
                for fold_id in range(1, self.no_of_folds + 1):
                    predictions = self.get_predictions(
                        model_name, eval_name, fold_id
                    )
                    reference = self.get_reference_predictions(
                        model_name, eval_name, fold_id, predictions
                    ).to_numpy(dtype=float)
                    values = predictions.to_numpy(dtype=float)
                    defendant_ids = np.asarray(
                        self.get_defendant_ids(eval_name, fold_id)
                    ).ravel()

                    raw_records = []
                    for run_index, run_name in enumerate(predictions.columns):
                        raw_records.append(pd.DataFrame({
                            'Defendant_ID': defendant_ids,
                            'Run': run_name,
                            'Reference_Prediction': reference,
                            'Run_Prediction': values[:, run_index],
                        }))
                    raw_df = pd.concat(raw_records, ignore_index=True)
                    raw_df['Absolute_Difference'] = np.abs(
                        raw_df['Run_Prediction']
                        - raw_df['Reference_Prediction']
                    )
                    raw_path = (
                        f'{model_dir}/Prediction_Instability_Scatter_'
                        f'{self.instability_type}_{eval_name}_Fold_{fold_id}_Raw.csv'
                    )
                    raw_df.to_csv(raw_path, index=False)

                    bin_x, bin_median, bin_lower, bin_upper = _ordered_bin_summary(
                        raw_df['Reference_Prediction'],
                        raw_df['Run_Prediction'],
                        percentiles=(25, 75),
                    )
                    per_defendant_mape = raw_df.groupby(
                        'Defendant_ID'
                    )['Absolute_Difference'].mean()
                    # Match Per-Defendant Prediction Variability: empirical SD
                    # across equally weighted fits (denominator R).
                    per_defendant_sd = raw_df.groupby(
                        'Defendant_ID'
                    )['Run_Prediction'].std(ddof=0)

                    fig, ax = plt.subplots(figsize=(7, 7))
                    ax.scatter(
                        raw_df['Reference_Prediction'],
                        raw_df['Run_Prediction'],
                        s=9,
                        alpha=0.12,
                        edgecolors='none',
                        label='Run predictions',
                    )
                    if len(bin_x):
                        ax.fill_between(
                            bin_x,
                            bin_lower,
                            bin_upper,
                            color='darkorange',
                            alpha=0.32,
                            label='25th–75th percentile by risk bin',
                        )
                        ax.plot(
                            bin_x,
                            bin_median,
                            color='darkorange',
                            linewidth=2,
                            marker='o',
                            markersize=4,
                            label='Median run prediction by risk bin',
                        )
                    values_for_limits = np.concatenate([
                        raw_df['Reference_Prediction'].to_numpy(dtype=float),
                        raw_df['Run_Prediction'].to_numpy(dtype=float),
                    ])
                    data_range = float(np.ptp(values_for_limits))
                    padding = max(0.01, data_range * 0.04)
                    axis_min = max(0.0, float(np.min(values_for_limits)) - padding)
                    axis_max = min(1.0, float(np.max(values_for_limits)) + padding)
                    ax.plot(
                        [axis_min, axis_max],
                        [axis_min, axis_max],
                        linestyle='--',
                        color='black',
                        linewidth=1,
                        label='Agreement line',
                    )
                    ax.set_xlim(axis_min, axis_max)
                    ax.set_ylim(axis_min, axis_max)
                    ax.set_aspect('equal', adjustable='box')
                    stochastic = self.instability_type == 'Stochastic'
                    ax.set_xlabel(
                        f'Reference Prediction (seed {REFERENCE_RANDOM_SEED})'
                        if stochastic else 'Reference Prediction'
                    )
                    ax.set_ylabel(
                        'Seed-Based Model Prediction'
                        if stochastic else 'Bootstrap Model Prediction'
                    )
                    ax.set_title(
                        f'{self.instability_type} - {model_name} - '
                        f'{eval_name} - Fold {fold_id} - Prediction Instability'
                    )
                    ax.text(
                        0.02,
                        0.98,
                        f'Defendants: {len(defendant_ids):,}\n'
                        f'{"Seed-based fits" if stochastic else "Bootstrap fits"}: '
                        f'{predictions.shape[1]:,}\n'
                        f'Mean MAPE: {per_defendant_mape.mean():.4f}\n'
                        f'Mean defendant SD: {per_defendant_sd.mean():.4f}',
                        transform=ax.transAxes,
                        ha='left',
                        va='top',
                        bbox=dict(facecolor='white', edgecolor='0.8', alpha=0.9),
                    )
                    ax.legend(loc='lower right', fontsize=8)
                    ax.grid(alpha=0.2)
                    fig.tight_layout()
                    plot_path = (
                        f'{model_dir}/Prediction_Instability_Scatter_'
                        f'{self.instability_type}_{eval_name}_Fold_{fold_id}.png'
                    )
                    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
                    plt.close(fig)
            
    # Instability metric 
    def top_k_jaccard(self):
        print('[Metric] Top-K Jaccard')
        metric_name = 'Top_K_Jaccard'
        
        for eval_name in EVAL_NAMES:            
            for model_name in MODEL_NAMES:
                tk_jaccard_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(tk_jaccard_dir)

                summary_dict = {
                    'Fold': range(1, self.no_of_folds + 1),
                    f'Mean_{metric_name}': [],
                    f'STD_{metric_name}': [],
                }

                for fold_id in range(1, self.no_of_folds + 1):          
                    self.print_metric_progress(eval_name, model_name, fold_id, 'Top-K Jaccard', 100)     
                    jaccard_fold_dict = {
                        'Run_1': [],
                        'Run_2': [],
                        'Jaccard': []
                    }

                    predictions = self.get_predictions(model_name, eval_name, fold_id=fold_id)
                        
                    k = max(1, int(0.10 * len(predictions)))
                    for col1, col2 in combinations(predictions.columns, 2):
                        jaccard_fold_dict['Run_1'].append(col1)
                        jaccard_fold_dict['Run_2'].append(col2)
                        
                        run1 = predictions[col1]
                        run2 = predictions[col2]
                        
                        top_k_1 = run1.nlargest(k).index
                        top_k_2 = run2.nlargest(k).index
                        
                        intersection = len(set(top_k_1) & set(top_k_2))
                        union = len(set(top_k_1) | set(top_k_2))

                        jaccard = intersection / union
                        jaccard_fold_dict['Jaccard'].append(jaccard)
                        
                    fold_csv_path = self.generate_csv_path(tk_jaccard_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    csva.save_to_csv(fold_csv_path, data=jaccard_fold_dict)
                        
                    summary_dict[f'Mean_{metric_name}'].append(np.mean(jaccard_fold_dict['Jaccard']))
                    summary_dict[f'STD_{metric_name}'].append(np.std(jaccard_fold_dict['Jaccard'], ddof=1))
                    
                summary_csv_path = self.generate_csv_path(tk_jaccard_dir, model_name, metric_name, eval_name)
                csva.save_to_csv(summary_csv_path, data=summary_dict)
                print()
                
    # Instability metric 
    def classification_instability_index(self):
        print('[Metric] Classification Instability Index (CII)')
        threshold = CII_THRESHOLD
        metric_name = 'CII'

        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                cii_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(cii_dir)

                summary_dict = {
                    'Fold': range(1, self.no_of_folds + 1),
                    f'Mean_{metric_name}': [],
                    f'STD_{metric_name}': [],
                }
                
                for fold_id in range(1, self.no_of_folds + 1):
                    self.print_metric_progress(eval_name, model_name, fold_id, 'Classification Instability Index', 100)
                    predictions = self.get_predictions(model_name, eval_name, fold_id=fold_id)
                    ref_predictions = self.get_reference_predictions(
                        model_name, eval_name, fold_id, predictions
                    ).to_numpy(dtype=float)
                    reference_labels = ref_predictions >= threshold
                    run_labels = predictions.to_numpy(dtype=float) >= threshold
                    cii_individual = np.mean(
                        run_labels != reference_labels[:, np.newaxis],
                        axis=1,
                    )

                    fold_csv_path = self.generate_csv_path(cii_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    defendant_ids = np.asarray(
                        self.get_defendant_ids(eval_name, fold_id)
                    ).ravel()
                    pd.DataFrame({
                        'Defendant_ID': defendant_ids,
                        'Reference_Prediction': ref_predictions,
                        'Reference_Class': reference_labels.astype(int),
                        'CII': cii_individual,
                        'Threshold': threshold,
                    }).to_csv(fold_csv_path, index=False)

                    summary_dict[f'Mean_{metric_name}'].append(np.mean(cii_individual))
                    summary_dict[f'STD_{metric_name}'].append(np.std(cii_individual, ddof=1))

                    fig, ax = plt.subplots(figsize=(7, 6))
                    ax.scatter(
                        ref_predictions,
                        cii_individual,
                        s=18,
                        alpha=0.45,
                        edgecolors='none',
                    )
                    ax.axvline(
                        threshold,
                        color='black',
                        linestyle='--',
                        linewidth=1,
                        label=f'Classification threshold ({threshold:.2f})',
                    )
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                    ax.set_xlabel(
                        f'Reference Prediction (seed {REFERENCE_RANDOM_SEED})'
                        if self.instability_type == 'Stochastic'
                        else 'Reference Prediction'
                    )
                    ax.set_ylabel('Per-Defendant Classification Instability Index')
                    ax.set_title(
                        f'{self.instability_type} - {model_name} - {eval_name} '
                        f'- Fold {fold_id} - CII'
                    )
                    ax.text(
                        0.98,
                        0.97,
                        f'Defendants: {len(cii_individual):,}\n'
                        f'Runs: {predictions.shape[1]:,}\n'
                        f'Mean CII: {np.mean(cii_individual):.4f}',
                        transform=ax.transAxes,
                        ha='right',
                        va='top',
                        bbox=dict(facecolor='white', edgecolor='0.8', alpha=0.9),
                    )
                    ax.legend(loc='best', fontsize=8)
                    ax.grid(alpha=0.2)
                    fig.tight_layout()
                    fig.savefig(fold_csv_path.replace('.csv', '.png'), dpi=300, bbox_inches='tight')
                    plt.close(fig)
                    
                summary_csv_path = self.generate_csv_path(cii_dir, model_name, metric_name, eval_name)
                csva.save_to_csv(summary_csv_path, data=summary_dict)
                print()
                            
    # Fairness metric: subgroup false positive rates and their max-min gap.
    def demographic_false_positive_rate(self):
        print('[Metric] Race-specific FPR and Maximum FPR Difference (DFPR)')
        metric_name = 'DFPR'
        
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                dfpr_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(dfpr_dir)

                mean_values_by_fold = {}
                std_values_by_fold = {}

                for fold_id in range(1, self.no_of_folds + 1):
                    eval_df = self.get_eval_values(eval_name, fold_id)
                    y_eval = np.asarray(self.get_y_values(eval_name, fold_id)).ravel()
                    predictions = self.get_predictions(model_name, eval_name, fold_id=fold_id)

                    # Get the indices of defendants under each race
                    race_masks = { race: (eval_df[race].to_numpy() == 1) for race in RACE_NAMES }
                    
                    # Get the is_recid = 0 count for every race
                    not_recid_count = { race: int(np.sum(y_eval[mask] == 0)) for race, mask in race_masks.items() }
                    
                    # Init rates by race dict
                    rates_by_race = { race: [] for race in RACE_NAMES }
                    
                    disparities_by_run = {
                        'Run': [ col for col in predictions.columns ] ,
                        'Max-Min Delta FPR': [],
                        'Groups Compared': []
                    }
                    for i, col in enumerate(predictions.columns, start=1):
                        self.print_metric_progress(eval_name, model_name, fold_id, 'DFPR', i, len(predictions.columns))
                        y_pred_proba = predictions[col].to_numpy() >= DFPR_THRESHOLD
                        
                        rates_by_run = {}
                        for race in RACE_NAMES:
                            mask = race_masks[race]

                            y_group = y_eval[mask]
                            pred_group = y_pred_proba[mask]
                            actual_negative = y_group == 0
                            negative_count = int(np.sum(actual_negative))

                            dfpr = (
                                float(np.mean(pred_group[actual_negative]))
                                if negative_count > 0
                                else np.nan
                            )
                            rates_by_race[race].append(dfpr)
                            
                            if not np.isnan(dfpr):
                                rates_by_run[race] = dfpr

                        delta_fpr = (
                            max(rates_by_run.values()) - min(rates_by_run.values())
                            if len(rates_by_run) >= 2
                            else np.nan
                        )
                            
                        disparities_by_run['Max-Min Delta FPR'].append(delta_fpr)
                        disparities_by_run['Groups Compared'].append(len(rates_by_run))

                    delta_csv_path = self.generate_csv_path(dfpr_dir, model_name, metric_name, eval_name, custom_title='Delta_FPR', fold_id=fold_id)
                    pd.DataFrame(disparities_by_run).to_csv(
                        delta_csv_path,
                        index=False
                    )
                    
                    rates_dict = {
                        'Race': RACE_NAMES,
                        'Non-Recidivists': [not_recid_count[race] for race in RACE_NAMES],
                        **{
                            col: [rates_by_race[race][i] for race in RACE_NAMES]
                            for i, col in enumerate(predictions.columns)
                        },
                    }
                    fold_csv_path = self.generate_csv_path(dfpr_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    pd.DataFrame(rates_dict).to_csv(fold_csv_path, index=False)

                    fold_mean_list = {}
                    fold_std_list = {}
                    for race in RACE_NAMES:
                        valid_scores = np.asarray(rates_by_race[race], dtype=float)
                        valid_scores = valid_scores[~np.isnan(valid_scores)]
                        
                        fold_mean_list[race] = float(np.mean(valid_scores)) if len(valid_scores) else np.nan                        
                        fold_std_list[race] = float(np.std(valid_scores, ddof=1)) if len(valid_scores) > 1 else np.nan

                    valid_disparities = np.asarray(
                        disparities_by_run['Max-Min Delta FPR'],
                        dtype=float
                    )
                    valid_disparities = valid_disparities[~np.isnan(valid_disparities)]
                    
                    fold_mean_list['Max-Min Delta FPR'] = (
                        float(np.mean(valid_disparities))
                        if len(valid_disparities) else np.nan
                    )
                    fold_std_list['Max-Min Delta FPR'] = (
                        float(np.std(valid_disparities, ddof=1))
                        if len(valid_disparities) > 1 else np.nan
                    )
                    
                    mean_values_by_fold[f'Fold_{fold_id}'] = fold_mean_list
                    std_values_by_fold[f'Fold_{fold_id}'] = fold_std_list

                summary_rows = [*RACE_NAMES, 'Max-Min Delta FPR']
                mean_dict = {'Race': summary_rows}
                std_dict = {'Race': summary_rows}
                
                for fold_id in range(1, self.no_of_folds + 1):
                    fold_column = f'Fold_{fold_id}'
                    mean_dict[fold_column] = [
                        mean_values_by_fold[fold_column][race]
                        for race in summary_rows
                    ]
                    std_dict[fold_column] = [
                        std_values_by_fold[fold_column][race]
                        for race in summary_rows
                    ]

                mean_csv_path = self.generate_csv_path(dfpr_dir, model_name, metric_name, eval_name, custom_title='Means')
                pd.DataFrame(mean_dict).to_csv(mean_csv_path, index=False)
                
                std_csv_path = self.generate_csv_path(dfpr_dir, model_name, metric_name, eval_name, custom_title='STD')
                pd.DataFrame(std_dict).to_csv(std_csv_path, index=False)
                print()
                
                
    # SHAP ANALYSIS
    def shap_analysis(self):
        print('[Metric] SHAP Analysis')
        metric_name = 'SHAP_Analysis'
        
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                shap_values_dir = f'{self.metrics_dir}/shap_values/{model_name}'
                shap_dir = f'{self.metrics_dir}/{metric_name}/{model_name}'
                dir.create_nested(shap_dir)

                for fold_id in range(1, self.no_of_folds + 1):
                    self.print_metric_progress(eval_name, model_name, fold_id, 'SHAP', 100)
                    shap_values = self.get_shap_values(shap_values_dir, model_name, eval_name, fold_id)

                    shap_columns = shap_values.columns
                    run_columns = shap_columns.drop(
                        ['Defendant_ID', 'Feature'],
                        errors='ignore'
                    )
                    
                    defendant_ids = shap_values['Defendant_ID'].unique()
                    feature_names = shap_values['Feature'].astype(str).unique()
                    shap_values['Feature'] = shap_values['Feature'].astype(str)
                    indexed = shap_values.set_index(['Defendant_ID', 'Feature'])
                    
                    expected_index = pd.MultiIndex.from_product(
                        [defendant_ids, feature_names], 
                        names=['Defendant_ID', 'Feature']
                    )
                    if not indexed.index.is_unique or not expected_index.isin(indexed.index).all():
                        raise ValueError('Each defendant must have one SHAP row for every feature.')
                    
                    contributions = indexed.reindex(expected_index)[run_columns].to_numpy(dtype=float)
                    population_values = contributions.reshape(
                        len(defendant_ids), len(feature_names), len(run_columns)
                    ).transpose(0, 2, 1).reshape(-1, len(feature_names))
                    
                    explanation = shap.Explanation(
                        values=population_values,
                        feature_names=feature_names.tolist()
                    )

                    plt.figure(figsize=(10, 8))
                    shap.plots.beeswarm(
                        explanation,
                        max_display=15,
                        color='#1f77b4',
                        color_bar=False,
                        show=False
                    )
                    plt.title(
                        f'SHAP values across defendants and runs - {eval_name}, '
                        f'{model_name}, Fold {fold_id} ({len(defendant_ids)} defendants)'
                    )
                    plt.tight_layout()

                    shap_mean = shap_values[run_columns].mean(axis=1)
                    output = {
                        'Defendant_ID': shap_values['Defendant_ID'],
                        'Feature': shap_values['Feature'],
                        'SHAP_Mean': shap_mean
                    }
                    
                    shap_csv_path = self.generate_csv_path(shap_dir, model_name, metric_name, eval_name, fold_id=fold_id)
                    plt.savefig(shap_csv_path.replace('.csv', '.png'), bbox_inches="tight")
                    plt.close()
                    csva.save_to_csv(csv_path=shap_csv_path, data=output)    
        self.shap_comparison_plots()
        print()

    # Compare configurations using the saved defendant/run contributions.
    def shap_comparison_plots(self):
        print('[Plot] SHAP Configuration Comparisons')
        families = [
            ('LR', ['LR_OFF', 'LR_ON']),
            ('LSVC', ['LSVC_OFF', 'LSVC_ON']),
            ('XGB', ['XGB_OFF', 'XGB_ON']),
            ('RF', ['RF']),
            ('MLP', ['MLP']),
        ]
        def load_values(model_name, eval_name, fold_id):
            values = self.get_shap_values(
                f'{self.metrics_dir}/shap_values/{model_name}',
                model_name, eval_name, fold_id,
            )
            return _shap_comparison_values(values)

        for eval_name in EVAL_NAMES:
            for fold_id in range(1, self.no_of_folds + 1):
                records = {model: load_values(model, eval_name, fold_id)
                           for _, models in families for model in models}
                combined, axes = plt.subplots(3, 2, figsize=(16, 18))
                for ax, (family, models) in zip(axes.flat, families):
                    _draw_shap_comparison(ax, family, models, records)
                    fig, single_ax = plt.subplots(figsize=(10, 8))
                    _draw_shap_comparison(single_ax, family, models, records)
                    ids, runs = records[models[0]][2:]
                    fig.suptitle(
                        f'{self.instability_type} — {eval_name} — Fold {fold_id}\n'
                        f'{len(ids)} defendants; {len(runs)} runs per configuration', fontsize=12,
                    )
                    fig.tight_layout(rect=(0, 0, 1, 0.94))
                    output_dir = f'{self.metrics_dir}/SHAP_Analysis/Comparisons/{family}'
                    dir.create_nested(output_dir)
                    path = self.generate_csv_path(
                        output_dir, family, 'SHAP_Comparison', eval_name, fold_id=fold_id,
                    )[:-4]
                    fig.savefig(f'{path}.png', dpi=300, bbox_inches='tight')
                    plt.close(fig)

                axes.flat[-1].axis('off')
                combined.suptitle(
                    f'SHAP configuration comparison — {self.instability_type} — '
                    f'{eval_name} — Fold {fold_id}', fontsize=17,
                )
                combined.text(
                    0.5, 0.015,
                    'Each dot is one defendant/run contribution. Top 15 features per family; '
                    'OFF and ON share the same feature order.', ha='center', fontsize=11,
                )
                combined.tight_layout(rect=(0, 0.035, 1, 0.96))
                output_dir = f'{self.metrics_dir}/SHAP_Analysis/Comparisons/All_Models'
                dir.create_nested(output_dir)
                path = self.generate_csv_path(
                    output_dir, 'All_Models', 'SHAP_Comparison', eval_name, fold_id=fold_id,
                )[:-4]
                combined.savefig(f'{path}.png', dpi=300, bbox_inches='tight')
                plt.close(combined)


# Orders saved SHAP contributions consistently across defendants, runs, and features.
def _shap_comparison_values(values):
    values = values.copy()
    values['Feature'] = values['Feature'].astype(str)
    ids = values['Defendant_ID'].unique()
    features = values['Feature'].unique().tolist()
    run_columns = values.columns.drop(['Defendant_ID', 'Feature'])
    indexed = values.set_index(['Defendant_ID', 'Feature'])
    index = pd.MultiIndex.from_product([ids, features])
    if not indexed.index.is_unique or not index.isin(indexed.index).all():
        raise ValueError('Each defendant must have one SHAP row for every feature.')
    population = indexed.reindex(index)[run_columns].to_numpy(dtype=float)
    population = population.reshape(len(ids), len(features), len(run_columns))
    population = population.transpose(0, 2, 1).reshape(-1, len(features))
    return population, features, set(ids), list(run_columns)


# Summarizes feature prominence, within-defendant variation, and sign changes across saved runs.
def shap_feature_summary(frame, experiment, model, fold):
    run_columns = frame.columns.drop(['Defendant_ID', 'Feature'])
    records = []
    for feature in frame['Feature'].unique():
        values = frame.loc[frame['Feature'] == feature, run_columns].to_numpy(dtype=float)
        run_sd = values.std(axis=1, ddof=0)
        # Ignore numerical noise around zero when counting contribution sign changes.
        sign_changes = (values.min(axis=1) < -1e-12) & (values.max(axis=1) > 1e-12)
        records.append({
            'Experiment': experiment, 'Configuration': model, 'Fold': fold, 'Feature': feature,
            'Mean_Absolute_SHAP': np.abs(values).mean(), 'Mean_Signed_SHAP': values.mean(),
            'Mean_Within_Defendant_Run_SD': run_sd.mean(), 'Max_Within_Defendant_Run_SD': run_sd.max(),
            'Defendants_With_Sign_Changes': int(sign_changes.sum()),
            'Defendant_Count': len(values), 'Run_Count': len(run_columns),
        })
    summary = pd.DataFrame(records)
    summary['Rank'] = summary['Mean_Absolute_SHAP'].rank(ascending=False, method='first')
    return summary.to_dict('records')


# Draws saved SHAP contributions using a shared feature order for each family.
def _draw_shap_comparison(ax, family, models, records, max_display=15):
    colors = ['#1f77b4', '#ff7f0e']
    features = records[models[0]][1]
    populations = []
    for model in models:
        population, names, ids, runs = records[model]
        if set(names) != set(features):
            raise ValueError(f'SHAP features differ between {family} configurations.')
        if ids != records[models[0]][2] or runs != records[models[0]][3]:
            raise ValueError(f'SHAP defendants or runs differ between {family} configurations.')
        populations.append(population[:, [names.index(feature) for feature in features]])

    importance = np.mean([np.abs(values).mean(axis=0) for values in populations], axis=0)
    order = np.argsort(-importance, kind='stable')
    displayed = min(max_display, len(features))
    for config, population in enumerate(populations):
        first_collection = len(ax.collections)
        shap.plots.beeswarm(
            shap.Explanation(values=population, feature_names=features),
            max_display=displayed, order=order, color=colors[config],
            color_bar=False, show=False, ax=ax, plot_size=None,
            group_remaining_features=False, s=9, alpha=0.5,
        )
        # Separate OFF and ON vertically within each feature's row.
        if len(models) == 2:
            shift = 0.18 if config == 0 else -0.18
            for collection in ax.collections[first_collection:]:
                points = collection.get_offsets().copy()
                if len(points):
                    centers = np.rint(points[:, 1])
                    points[:, 1] = centers + 0.4 * (points[:, 1] - centers) + shift
                    collection.set_offsets(points)

    extent = max(float(np.abs(values[:, order[:displayed]]).max()) for values in populations)
    extent = max(extent * 1.05, 1e-6)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-0.6, displayed - 0.4)
    units = 'log-odds' if family == 'LR' else 'probability'
    ax.set_xlabel(f'SHAP contribution ({units})', fontsize=11)
    ax.tick_params(axis='both', labelsize=10)
    suffix = ' — OFF vs ON' if len(models) == 2 else ''
    ax.set_title(f'{family}{suffix}', fontsize=13)
    if len(models) == 2:
        ax.legend(handles=[Patch(color=color, label=label)
                           for color, label in zip(colors, ['OFF', 'ON'])], fontsize=10)


CHAPTER4_FAMILIES = [('lr', ['LR_OFF', 'LR_ON']), ('rf', ['RF']),
            ('xgb', ['XGB_OFF', 'XGB_ON']), ('lsvc', ['LSVC_OFF', 'LSVC_ON']), ('mlp', ['MLP'])]

CHAPTER4_REPRESENTATIVES = ['LR_ON', 'LSVC_ON', 'XGB_ON', 'RF', 'MLP']

CHAPTER4_EXPERIMENTS = ['Dataset', 'Stochastic']

RADAR_COMPONENTS = {
    'Performance': [('Mean_ROC_AUC', True), ('Mean_Brier_Score', False)],
    'Stability': [('Mean_Defendant_SD', False), ('Mean_CII', False),
                  ('Mean_Top_K_Jaccard', True)],
    'Reliability': [('MRIP_mean', True)],
    'Fairness': [('Mean_FPR_Gap', False)],
}

METRIC_RADARS = {
    'instability': [
        ('Mean_Defendant_SD', False, 'Mean defendant\nSD ↓'),
        ('Mean_CII', False, 'Mean CII ↓'),
        ('Mean_Top_K_Jaccard', True, 'Top-10%\nJaccard ↑'),
        ('Mean_MAPE', False, 'Reference\nMAPE ↓'),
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

CHAPTER4_TABLE_MODELS = ['LR_OFF', 'LR_ON', 'RF', 'XGB_OFF', 'XGB_ON', 'LSVC_OFF', 'LSVC_ON', 'MLP']
CHAPTER4_FOLDS = [f'Fold_{fold}' for fold in range(1, 11)]

def radar_scores(frame, components=None):
    # Relative test-set profiles, with equal component weights within each axis.
    if components is None:
        components = RADAR_COMPONENTS
    test = frame.loc[frame['Evaluation'] == 'Test'].copy()
    keys = ['Experiment', 'Configuration']
    expected = pd.MultiIndex.from_product([CHAPTER4_EXPERIMENTS, MODEL_NAMES], names=keys)
    actual = pd.MultiIndex.from_frame(test[keys])
    if actual.has_duplicates or set(actual) != set(expected):
        raise ValueError('Radar profiles require one test row per experiment and configuration.')
    test = test.set_index(keys).reindex(expected).reset_index()
    columns = [column for axis_components in components.values()
               for column, _ in axis_components]
    raw = test[columns].to_numpy(dtype=float)
    if not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
        raise ValueError('Radar components must be finite values between zero and one.')
    for experiment in CHAPTER4_EXPERIMENTS:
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


def prediction_scatter_summary(raw):
    # Keep within-defendant dispersion separate from reference-fit departure.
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


def _chapter4_overlay(ax, x, y):
    x, y = np.asarray(x), np.asarray(y)
    order = np.argsort(x)
    groups = np.array_split(order, 10)
    xc = [np.median(x[g]) for g in groups]
    lo = [np.percentile(y[g], 25) for g in groups]
    hi = [np.percentile(y[g], 75) for g in groups]
    med = [np.median(y[g]) for g in groups]
    ax.fill_between(xc, lo, hi, color='tab:orange', alpha=0.25)
    ax.plot(xc, med, color='tab:orange', lw=1)


# Places manuscript images beside their metrics using descriptive PNG filenames.
def chapter4_image_location(filename):
    stem = Path(filename).stem
    combined = {
        'ch4_cross_model_radar': ('Radar_Plot', 'Cross_Model_Radar_Plot.png'),
        'ch4_instability_radar': ('Radar_Plot', 'Instability_Metric_Radar_Plot.png'),
        'ch4_performance_radar': ('Radar_Plot', 'Performance_Metric_Radar_Plot.png'),
        'ch4_probability_sd_test_fold1': ('Per_Defendant_Prediction_Variability', 'Mean_Predicted_Probability_vs_SD_Test_Fold_1.png'),
        'ch4_cii_test_fold1': ('CII', 'CII_Comparison_Test_Fold_1.png'),
        'ch4_calibration_test_fold1': ('Calibration_Curve', 'Calibration_Comparison_Test_Fold_1.png'),
    }
    if stem in combined:
        metric, name = combined[stem]
        return Path('Combined') / metric / name

    match = re.fullmatch(r'ch4_sd_distributions_(dataset|stochastic)', stem)
    if match:
        experiment = match[1].capitalize()
        return Path(experiment) / 'Per_Defendant_Prediction_Variability' / f'Per_Defendant_Prediction_Variability_{experiment}_Test_Distributions.png'

    match = re.fullmatch(r'ch4_prediction_instability_(?:(lr|rf|xgb|lsvc|mlp)_)?(dataset|stochastic)_test_fold1', stem)
    if match:
        model, experiment = match.groups()
        experiment = experiment.capitalize()
        name = model.upper() if model else 'Comparison'
        return Path(experiment) / 'Prediction_Instability_Scatter' / f'PIS_{name}_{experiment}_Test_Fold_1.png'

    match = re.fullmatch(r'ch4_shap_comparison_(?:(lr|rf|xgb|lsvc|mlp)_)?(dataset|stochastic)_test_fold1', stem)
    if match:
        model, experiment = match.groups()
        experiment = experiment.capitalize()
        model_part = model.upper() + '_' if model else ''
        return Path(experiment) / 'SHAP_Analysis' / f'SHAP_Comparison_{model_part}{experiment}_Test_Fold_1.png'

    # Preserve older combined-experiment and selected-case images when organizing existing files.
    match = re.fullmatch(r'ch4_prediction_instability_(lr|rf|xgb|lsvc|mlp)_test_fold1', stem)
    if match:
        return Path('Combined') / 'Prediction_Instability_Scatter' / f'PIS_{match[1].upper()}_Combined_Test_Fold_1.png'
    match = re.fullmatch(r'ch4_shap_(lr|rf|xgb|lsvc|mlp)_case0_fold1', stem)
    if match:
        return Path('Combined') / 'SHAP_Analysis' / f'SHAP_{match[1].upper()}_Selected_Case_0_Fold_1.png'
    raise ValueError(f'Unknown manuscript image name: {filename}')


# Keeps combined-experiment summaries and audit files beside their corresponding metrics.
def chapter4_data_location(filename):
    folders = {
        'ch4_model_summary.csv': 'Summary',
        'ch4_metric_changes.json': 'Summary',
        'ch4_sources.json': 'Summary',
        'ch4_radar_scores.csv': 'Radar_Plot',
        'ch4_instability_radar_scores.csv': 'Radar_Plot',
        'ch4_performance_radar_scores.csv': 'Radar_Plot',
        'ch4_auc_by_fold.csv': 'ROC_AUC',
        'ch4_calibration_bins.csv': 'Calibration_Curve',
        'ch4_prediction_instability_fold_summary.csv': 'Prediction_Instability_Scatter',
        'ch4_prediction_instability_summary.csv': 'Prediction_Instability_Scatter',
        'ch4_prediction_instability_sources.json': 'Prediction_Instability_Scatter',
        'ch4_fairness_all_groups.csv': 'DFPR',
        'ch4_fairness_denominators.csv': 'DFPR',
        'ch4_mrip_coverage.csv': 'MRIP',
        'ch4_shap_feature_summary.csv': 'SHAP_Analysis',
    }
    if filename not in folders:
        raise ValueError(f'Unknown metric summary file: {filename}')
    return Path('Combined') / folders[filename] / filename


class Chapter4Results:
    # Recreates manuscript outputs from saved predictions, metrics, and SHAP contributions.
    def __init__(self, source_root=None, output_dir=None, source_dir=None, plots_dir=None):
        self.source_root = Path(source_root or Path(__file__).resolve().parent).resolve()
        self.manuscript_root = Path(__file__).resolve().parents[1] / 'Final_Manuscript'
        default_output = (self.source_root / 'metrics').resolve()
        self.output_dir = Path(output_dir or default_output).resolve()
        self.plots_dir = Path(plots_dir or self.output_dir).resolve()
        default_source = self.manuscript_root / 'source' if self.output_dir == default_output else self.output_dir.parent / 'source'
        self.source_dir = Path(source_dir or default_source).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.sources = {}
        self.plots = []

    # Resolves the shared read/write location for each summary or provenance file.
    def data_path(self, filename):
        path = self.output_dir / chapter4_data_location(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def record(self, path):
        path = Path(path)
        if str(path) not in self.sources:
            self.sources[str(path)] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        return path

    @lru_cache(maxsize=48)
    def read(self, path):
        return pd.read_csv(self.record(path))

    def metric_path(self, experiment, metric, model, evaluation, prefix='Summary', fold=None):
        name = f'{metric}_{model}_{experiment}_{evaluation}'
        if prefix:
            name = f'{prefix}_{name}'
        if fold is not None:
            name += f'_Fold_{fold}'
        return self.source_root / 'metrics' / experiment / metric / model / (name + '.csv')

    def summary(self, experiment, metric, model, evaluation):
        df = self.read(self.metric_path(experiment, metric, model, evaluation))
        assert len(df) == 10 and df['Fold'].nunique() == 10
        return df

    def aggregate(self):
        records = []
        for experiment in CHAPTER4_EXPERIMENTS:
            mrip_method = self.source_root / 'metrics' / experiment / 'MRIP' / 'method.json'
            if mrip_method.exists():
                self.record(mrip_method)
            for model in MODEL_NAMES:
                for evaluation in EVAL_NAMES:
                    row = dict(Experiment=experiment, Configuration=model, Evaluation=evaluation)
                    for metric, columns in {
                        'Per_Defendant_Prediction_Variability': ['Mean_Defendant_SD', 'Median_Defendant_SD', 'P97_5_Defendant_SD', 'Mean_95PI_Width'],
                        'CII': ['Mean_CII'], 'Top_K_Jaccard': ['Mean_Top_K_Jaccard'],
                        'Per_Run_MAE': ['Mean_MAE'],
                        'ROC_AUC': ['Mean_ROC_AUC', 'STD_ROC_AUC'],
                        'Brier_Score': ['Mean_Brier_Score', 'STD_Brier_Score'],
                        'Supplementary_Classification_Metrics': ['Mean_Accuracy', 'Mean_F1', 'Mean_Precision', 'Mean_TPR', 'Mean_FPR'],
                    }.items():
                        df = self.summary(experiment, metric, model, evaluation)
                        row.update({column: float(df[column].mean()) for column in columns})
                    mape_path = self.metric_path(experiment, 'MAPE', model, evaluation)
                    row['Mean_MAPE'] = (
                        float(self.summary(experiment, 'MAPE', model, evaluation)['Mean_MAPE'].mean())
                        if experiment == 'Dataset' or mape_path.is_file() else np.nan
                    )
                    mrip = self.read(self.source_root / 'metrics' / experiment / 'MRIP' / model / f'MRIP_{model}_{evaluation}.csv')
                    runs = mrip.drop(columns=['Fold', 'Defendant_ID', 'Mean MRIP'])
                    defendant_means = runs.mean(axis=1)
                    np.testing.assert_allclose(defendant_means, mrip['Mean MRIP'], equal_nan=True)
                    fold_means = defendant_means.groupby(mrip['Fold']).mean()
                    row.update(MRIP_mean=float(fold_means.mean()), MRIP_valid_folds=int(fold_means.notna().sum()),
                               MRIP_defined_runs=int(runs.notna().to_numpy().sum()))
                    groups = self.read(self.metric_path(experiment, 'DFPR', model, evaluation, prefix='Means')).set_index('Race')
                    row.update(Mean_FPR_Gap=float(groups.loc['Max-Min Delta FPR'].mean()),
                               Mean_Black_FPR=float(groups.loc['race:African-American'].mean()),
                               Mean_White_FPR=float(groups.loc['race:Caucasian'].mean()))
                    records.append(row)
                
        df = pd.DataFrame(records)
        old_path = self.data_path('ch4_model_summary.csv')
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
            self.data_path('ch4_metric_changes.json').write_text(json.dumps(changes, indent=2) + '\n')
            print(f'{len(changes)} existing summary entries changed at four decimal places.', flush=True)
            # Retain the published column order for downstream users.
            df = df[keys + retained_columns]
        df.to_csv(old_path, index=False)
        return df

    @lru_cache(maxsize=4)
    def outcomes(self, experiment, evaluation):
        name = 'y_test.joblib' if evaluation == 'Test' else 'y_val_list.joblib'
        return joblib.load(self.record(self.source_root / 'data' / name))

    def y_values(self, experiment, evaluation, fold):
        y = self.outcomes(experiment, evaluation)
        return np.asarray(y if evaluation == 'Test' else y[fold - 1]).ravel()

    def predictions(self, experiment, evaluation, model, fold):
        return self.read(self.source_root / 'predictions' / experiment / f'{model}_Predictions_{evaluation}_{fold}.csv').to_numpy(dtype=float)

    # Saves one PNG in its metric folder and records its final path.
    def save(self, fig, filename):
        path = self.plots_dir / chapter4_image_location(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        self.plots.append(str(path))
        print('Saved', path, flush=True)
        return path

    def radar_figure(self, frame):
        # Plot all eight configurations without merging the two perturbation designs.
        scores = radar_scores(frame)
        scores.to_csv(self.data_path('ch4_radar_scores.csv'), index=False)
        axes_names = list(RADAR_COMPONENTS)
        angles = np.linspace(0, 2 * np.pi, len(axes_names), endpoint=False)
        closed_angles = np.r_[angles, angles[0]]
        colors = {'LR': '#0072B2', 'LSVC': '#009E73', 'XGB': '#D55E00',
                  'RF': '#CC79A7', 'MLP': '#333333'}
        labels = ['Performance', 'Stability', 'Reliability\n(adapted MRIP)',
                  'Fairness\n(FPR gap)']
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), subplot_kw={'projection': 'polar'})
        handles = []
        for ax, experiment in zip(axes, CHAPTER4_EXPERIMENTS):
            panel = scores.loc[scores['Experiment'] == experiment].set_index('Configuration')
            for model in MODEL_NAMES:
                family = model.split('_')[0]
                style = '--' if model.endswith('_OFF') else '-'
                values = panel.loc[model, [axis + '_Score' for axis in axes_names]].to_numpy(dtype=float)
                line, = ax.plot(closed_angles, np.r_[values, values[0]], color=colors[family],
                                ls=style, lw=1.9, marker='o' if model.endswith('_OFF') else 's',
                                ms=3.8, markerfacecolor='white' if model.endswith('_OFF') else colors[family],
                                label=model.replace('_', ' '), zorder=3)
                if experiment == CHAPTER4_EXPERIMENTS[0]:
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
        self.save(fig, 'ch4_cross_model_radar.png')

    def metric_radar_figures(self, frame, areas=None):
        # Keep individual metrics separate instead of combining them into axis scores.
        colors = {'LR': '#0072B2', 'LSVC': '#009E73', 'XGB': '#D55E00',
                  'RF': '#CC79A7', 'MLP': '#333333'}
        keys = ['Experiment', 'Configuration', 'Evaluation']
        for area, metrics in METRIC_RADARS.items():
            if areas is not None and area not in areas:
                continue
            components = {column: [(column, higher)] for column, higher, _ in metrics}
            scores = radar_scores(frame, components)
            columns = [column for column, _, _ in metrics]
            normalized_columns = [column + '_Relative' for column in columns]
            scores[keys + columns + normalized_columns].to_csv(
                self.data_path(f'ch4_{area}_radar_scores.csv'), index=False,
            )
            angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
            closed_angles = np.r_[angles, angles[0]]
            fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), subplot_kw={'projection': 'polar'})
            handles = []
            for ax, experiment in zip(axes, CHAPTER4_EXPERIMENTS):
                panel = scores.loc[scores.Experiment == experiment].set_index('Configuration')
                for model in MODEL_NAMES:
                    off = model.endswith('_OFF')
                    color = colors[model.split('_')[0]]
                    values = panel.loc[model, normalized_columns].to_numpy(dtype=float)
                    line, = ax.plot(closed_angles, np.r_[values, values[0]], color=color,
                                    ls='--' if off else '-', lw=1.7,
                                    marker='o' if off else 's', ms=3.5,
                                    markerfacecolor='white' if off else color,
                                    label=model.replace('_', ' '), zorder=3)
                    if experiment == CHAPTER4_EXPERIMENTS[0]:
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
            self.save(fig, name + '.png')

    def fold_summaries(self):
        # Audit saved fold AUCs and export calibration coordinates without replotting.
        fold_records, bins = [], []
        for experiment in CHAPTER4_EXPERIMENTS:
            for evaluation in EVAL_NAMES:
                for model in MODEL_NAMES:
                    auc_summary = self.summary(experiment, 'ROC_AUC', model, evaluation).set_index('Fold')
                    for fold in range(1, 11):
                        p = self.predictions(experiment, evaluation, model, fold)
                        y = self.y_values(experiment, evaluation, fold)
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
        pd.DataFrame(fold_records).to_csv(self.data_path('ch4_auc_by_fold.csv'), index=False)
        pd.DataFrame(bins).to_csv(self.data_path('ch4_calibration_bins.csv'), index=False)

    def record_metric_figures(self):
        # Record directly referenced experiment plots without copying them.
        tex = (self.manuscript_root / 'source' / 'chapter4.tex').read_text()
        names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{\.\./\.\./src/([^}]+)\}", tex)
        for name in names:
            # Generated manuscript images are outputs, rather than inputs to their own recreation.
            generated = ('PIS_', 'SHAP_Comparison_', 'Cross_Model_Radar_', 'Instability_Metric_Radar_',
                         'Performance_Metric_Radar_', 'Mean_Predicted_Probability_vs_SD_', 'CII_Comparison_')
            if Path(name).name.startswith(generated) or name.endswith('_Test_Distributions.png'):
                continue
            self.record(self.source_root / name)

    def scatter_diagnostics(self):
        # Representative on configurations retain all five model families.
        figs = {}
        max_sd = 0.0
        for kind in ['probability_sd', 'cii']:
            fig, axes = plt.subplots(5, 2, figsize=(7.4, 8.5))
            figs[kind] = fig, axes
        for i, model in enumerate(CHAPTER4_REPRESENTATIVES):
            for j, experiment in enumerate(CHAPTER4_EXPERIMENTS):
                raw = self.read(self.metric_path(experiment, 'Per_Defendant_Prediction_Variability', model, 'Test', prefix='Raw', fold=1))
                max_sd = max(max_sd, float(raw['SD_Prediction'].max()))
                y = self.y_values(experiment, 'Test', 1)
                ax = figs['probability_sd'][1][i, j]
                for outcome, color in [(0, 'tab:blue'), (1, 'tab:orange')]:
                    mask = y == outcome
                    ax.scatter(raw.loc[mask, 'Mean_Prediction'], raw.loc[mask, 'SD_Prediction'], s=2, alpha=0.35, color=color, rasterized=True)
                ax.set(xlim=(0, 1), ylim=(0, 0.5), title=f'{model} · {experiment}')
                ax = figs['cii'][1][i, j]
                cii = self.read(self.metric_path(experiment, 'CII', model, 'Test', prefix='', fold=1))
                ax.scatter(cii['Reference_Prediction'], cii['CII'], s=3, alpha=0.3, rasterized=True)
                ax.axvline(0.5, color='0.4', ls='--', lw=0.7)
                ax.set(xlim=(0, 1), ylim=(-0.02, 1), title=f'{model} · {experiment}')
        for kind, (fig, axes) in figs.items():
            if kind == 'probability_sd':
                for ax in axes.flat:
                    ax.set_ylim(0, max(0.1, np.ceil(max_sd * 1.05 * 10) / 10))
            for ax in axes.flat:
                ax.grid(alpha=0.12)
            fig.supxlabel('Reference probability' if kind != 'probability_sd' else 'Mean probability across runs', y=0.005)
            fig.supylabel('Defendant SD across runs' if kind == 'probability_sd' else 'Classification instability index', x=0.005)
            if kind == 'probability_sd':
                fig.legend(handles=[Line2D([0], [0], marker='o', ls='', color=c, label=l) for c, l in [('tab:blue', 'Non-recidivist'), ('tab:orange', 'Recidivist')]],
                           loc='upper center', ncol=2, frameon=False, fontsize=8)
            fig.tight_layout(rect=(0.025, 0.03, 1, 0.97 if kind == 'probability_sd' else 1), h_pad=0.9)
            self.save(fig, f'ch4_{kind}_test_fold1.png')

    def prediction_instability_figures(self):
        # Read all test-fold raw CSVs; display Fold 1 without pooling folds.
        rows, inputs = [], {}
        for experiment in CHAPTER4_EXPERIMENTS:
            fig, axes = plt.subplots(4, 2, figsize=(7.6, 9.8), sharex=True, sharey=True)
            for model, ax in zip(MODEL_NAMES, axes.flat):
                for fold in range(1, 11):
                    path = (self.source_root / 'metrics' / experiment / 'Prediction_Instability_Scatter' / model
                            / f'Prediction_Instability_Scatter_{experiment}_Test_Fold_{fold}_Raw.csv')
                    raw = self.read(path)
                    inputs[str(path)] = self.sources[str(path)]
                    stats = prediction_scatter_summary(raw)
                    if stats['Defendants'] != 1235 or stats['Runs'] != (100 if experiment == 'Dataset' else 10):
                        raise ValueError(f'Unexpected test/run counts: {path}')
                    # Independently confirm that the scatter and existing SD plots
                    # describe the same saved predictions and the shared reference.
                    sd_path = self.metric_path(experiment, 'Per_Defendant_Prediction_Variability', model,
                                          'Test', prefix='Raw', fold=fold)
                    sd = self.read(sd_path)
                    saved = sd.set_index('Defendant_ID')
                    wide = raw.pivot(index='Defendant_ID', columns='Run', values='Run_Prediction')
                    np.testing.assert_allclose(
                        wide, saved.loc[wide.index, wide.columns], rtol=1e-12, atol=1e-14,
                    )
                    np.testing.assert_allclose(
                        raw.groupby('Defendant_ID', sort=True)['Run_Prediction'].std(ddof=0),
                        saved.loc[wide.index, 'SD_Prediction'], rtol=1e-8, atol=1e-14,
                    )
                    reference_path = self.source_root / 'predictions' / f'Original_{model}_Predictions_Test_{fold}.csv'
                    reference = self.read(reference_path)['Original'].to_numpy()
                    np.testing.assert_allclose(
                        raw.groupby('Defendant_ID', sort=True)['Reference_Prediction'].first(), reference,
                        rtol=1e-12, atol=1e-14,
                    )
                    inputs[str(sd_path)] = self.sources[str(sd_path)]
                    inputs[str(reference_path)] = self.sources[str(reference_path)]
                    rows.append(dict(Experiment=experiment, Configuration=model, Fold=fold, **stats))
                    if fold != 1:
                        continue
                    ax.scatter(raw['Reference_Prediction'], raw['Run_Prediction'], s=1.2,
                               alpha=0.035 if experiment == 'Dataset' else 0.13,
                               color='tab:blue', linewidths=0, rasterized=True)
                    _chapter4_overlay(ax, raw['Reference_Prediction'], raw['Run_Prediction'])
                    ax.plot([0, 1], [0, 1], '--', color='0.2', lw=0.8)
                    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
                    ax.set_title(model.replace('_', ' '), fontsize=11)
                    ax.tick_params(labelsize=9)
                    ax.grid(alpha=0.12)
                    ax.text(0.025, 0.975,
                            f"Mean defendant SD: {stats['Mean_Defendant_SD']:.4g}\nMAPE: {stats['Mean_MAPE']:.4g}",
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
            self.save(fig, stem + '.png')
        fold_summary = pd.DataFrame(rows)
        fold_summary.to_csv(self.data_path('ch4_prediction_instability_fold_summary.csv'), index=False)
        mean_summary = (fold_summary.groupby(['Experiment', 'Configuration'], sort=False)
                        [['Mean_Defendant_SD', 'Mean_MAPE']].mean().reset_index())
        mean_summary.to_csv(self.data_path('ch4_prediction_instability_summary.csv'), index=False)
        self.representative_prediction_instability_figures()
        manifest = {
            'sources': inputs, 'figures': [p for p in self.plots if Path(p).name.startswith('PIS_')],
            'display': 'Fold 1 test set: all eight configurations in separate experiment comparisons; '
                       'model-specific figures are separate by experiment, with off/on panels for LR, LSVC '
                       'and XGBoost and single panels for RF and MLP. No subsampling.',
            'aggregation': 'Empirical SD (ddof=0) and mean absolute reference deviation per defendant, '
                           'then equal-weight defendant and ten-fold means; no pooling of fits across folds.',
            'bands': 'Ten equal-count reference-ordered bins; pooled defendants and runs within each bin. '
                     'Bands are not per-defendant intervals or pure within-defendant dispersion.',
            'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        self.data_path('ch4_prediction_instability_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print(mean_summary.to_string(index=False), flush=True)

    def representative_prediction_instability_figures(self):
        # One figure per family and experiment; off/on panels where applicable.
        for family, configurations in CHAPTER4_FAMILIES:
            display = 'XGBoost' if family == 'xgb' else family.upper()
            paired = len(configurations) == 2
            for experiment in CHAPTER4_EXPERIMENTS:
                fig, axes = plt.subplots(1, len(configurations), squeeze=False,
                                         figsize=(7.4 if paired else 4.0, 3.2),
                                         sharex=True, sharey=True)
                for ax, model in zip(axes[0], configurations):
                    path = (self.source_root / 'metrics' / experiment / 'Prediction_Instability_Scatter' / model
                            / f'Prediction_Instability_Scatter_{experiment}_Test_Fold_1_Raw.csv')
                    raw = self.read(path)
                    stats = prediction_scatter_summary(raw)
                    ax.scatter(raw['Reference_Prediction'], raw['Run_Prediction'], s=1.8,
                               alpha=0.05 if experiment == 'Dataset' else 0.2,
                               color='tab:blue', linewidths=0, rasterized=True)
                    _chapter4_overlay(ax, raw['Reference_Prediction'], raw['Run_Prediction'])
                    ax.plot([0, 1], [0, 1], '--', color='0.2', lw=0.8)
                    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1],
                           xlabel='Reference probability')
                    title = f"{'Off' if model.endswith('_OFF') else 'On'}: {display}" if paired else display
                    ax.set_title(title, fontsize=10)
                    ax.tick_params(labelsize=9)
                    ax.xaxis.label.set_size(10)
                    ax.grid(alpha=0.12)
                    ax.text(0.025, 0.975,
                            f"Mean defendant SD: {stats['Mean_Defendant_SD']:.4g}\nMAPE: {stats['Mean_MAPE']:.4g}",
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
                self.save(fig, stem + '.png')

    def export_fairness(self):
        summaries, denominators = [], {}
        for experiment in ["Dataset", "Stochastic"]:
            for evaluation in ["Test", "Validation"]:
                for model in CHAPTER4_TABLE_MODELS:
                    folder = self.source_root / "metrics" / experiment / "DFPR" / model
                    saved = self.read(folder / f"Means_DFPR_{model}_{experiment}_{evaluation}.csv").set_index("Race")
                    group_means, gaps = [], []
                    for fold in range(1, 11):
                        raw = self.read(folder / f"DFPR_{model}_{experiment}_{evaluation}_Fold_{fold}.csv").set_index("Race")
                        counts = raw.loc[RACE_NAMES, "Non-Recidivists"].astype(int)
                        key = (evaluation, fold)
                        if key in denominators:
                            pd.testing.assert_series_equal(counts, denominators[key])
                        else:
                            denominators[key] = counts
                        rates = raw.loc[RACE_NAMES].drop(columns="Non-Recidivists")
                        assert rates.shape[1] == (100 if experiment == "Dataset" else 10)
                        assert rates.loc[counts == 0].isna().all().all()
                        group_means.append(rates.mean(axis=1))
                        gap = rates.max(axis=0) - rates.min(axis=0)
                        gap[rates.notna().sum(axis=0) < 2] = np.nan
                        gaps.append(gap.mean())
                    calculated = pd.DataFrame(group_means).T
                    calculated.columns = CHAPTER4_FOLDS
                    np.testing.assert_allclose(calculated, saved.loc[RACE_NAMES, CHAPTER4_FOLDS], atol=1e-12, rtol=0, equal_nan=True)
                    np.testing.assert_allclose(gaps, saved.loc["Max-Min Delta FPR", CHAPTER4_FOLDS], atol=1e-12, rtol=0)
                    row = {"Experiment": experiment, "Evaluation": evaluation, "Configuration": model,
                           "Mean_FPR_Gap": float(np.mean(gaps))}
                    row.update({race: float(calculated.loc[race].mean()) for race in RACE_NAMES})
                    summaries.append(row)
        fairness_summary = pd.DataFrame(summaries)
        fairness_summary.to_csv(self.data_path("ch4_fairness_all_groups.csv"), index=False)
        count_rows = [{"Evaluation": e, "Fold": f, **counts.to_dict()}
                      for (e, f), counts in denominators.items()]
        pd.DataFrame(count_rows).to_csv(self.data_path("ch4_fairness_denominators.csv"), index=False)
        lines = [r"% Generated by Chapter4Results.export_fairness in src/post_metrics.py.",
                 r"\clearpage", r"\begingroup", r"\centering", r"\scriptsize",
                 r"\setlength{\tabcolsep}{3pt}", r"\begin{longtable}{@{}llrrrrrrr@{}}",
                 r"\caption[Complete racial-group FPR summaries]{Racial-group FPRs and maximum FPR gaps for both evaluation sets and experiments. Group rates average defined run means within folds, then defined fold means; gaps are calculated within runs before averaging over runs and ten folds. Black and White denote African-American and Caucasian; Native denotes Native American.}\label{tab:ch4-supp-fairness}\\",
                 r"\toprule", r"Fit & Configuration & Gap & Black & Asian & White & Native & Hisp. & Other \\",
                 r"\midrule", r"\endfirsthead", r"\toprule",
                 r"Fit & Configuration & Gap & Black & Asian & White & Native & Hisp. & Other \\",
                 r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
        for i, row in enumerate(summaries):
            if i and i % len(CHAPTER4_TABLE_MODELS) == 0:
                lines.append(r"\midrule")
            fit = row["Experiment"][0] + row["Evaluation"][0]
            values = [row["Mean_FPR_Gap"]] + [row[race] for race in RACE_NAMES]
            lines.append(" & ".join([fit, row["Configuration"].replace("_", r"\_")]
                                    + [f"{v:.4f}" if np.isfinite(v) else "---" for v in values]) + r" \\")
        lines += [r"\end{longtable}", r"\endgroup",
                  "Undefined group rates are excluded, rather than treated as zero. Table~\\ref{tab:ch4-fpr-denominators} shows which validation folds contain non-recidivists in each group; Native American validation FPRs summarize only the one fold with a nonzero denominator.",
                  r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
                  r"\caption[Racial-group FPR denominators]{Observed non-recidivist counts used as FPR denominators, identical across configurations and experiments. The fixed test counts apply in every fold. Validation totals sum disjoint folds; FPR summaries average fold rates rather than pooling these counts.}\label{tab:ch4-fpr-denominators}",
                  r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
                  r"Evaluation & Black & Asian & White & Native & Hisp. & Other \\", r"\midrule"]
        test = denominators[("Test", 1)]
        for f in range(2, 11):
            pd.testing.assert_series_equal(test, denominators[("Test", f)])
        lines.append(" & ".join(["Fixed test"] + [str(v) for v in test]) + r" \\")
        lines.append(r"\midrule")
        for f in range(1, 11):
            counts = denominators[("Validation", f)]
            lines.append(" & ".join([f"Validation {f}"] + [str(v) for v in counts]) + r" \\")
        total = sum(denominators[("Validation", f)] for f in range(1, 11))
        lines += [r"\midrule", " & ".join(["Validation total"] + [str(v) for v in total]) + r" \\",
                  r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (self.source_dir / "chapter4_fairness_tables.tex").write_text("\n".join(lines) + "\n")
        print("Exported 32 all-group fairness summaries; verified all 320 saved run tables and denominators.")

    def export_sd_plots(self):
        models = ["LR_OFF", "LR_ON", "LSVC_OFF", "LSVC_ON", "XGB_OFF", "XGB_ON", "RF", "MLP"]
        colors = plt.get_cmap("tab10")(np.arange(8))
        with plt.rc_context({"font.size": 11, "pdf.fonttype": 42}):
            for experiment in ["Dataset", "Stochastic"]:
                fig, ax = plt.subplots(figsize=(8, 5.2), layout="constrained")
                max_whisker = 0
                for i, model in enumerate(models):
                    values = []
                    for fold in range(1, 11):
                        path = (self.source_root / "metrics" / experiment / "Per_Defendant_Prediction_Variability" / model
                                / f"Raw_Per_Defendant_Prediction_Variability_{model}_{experiment}_Test_Fold_{fold}.csv")
                        sd = pd.read_csv(self.record(path), usecols=["SD_Prediction"])["SD_Prediction"].to_numpy()
                        assert len(sd) == 1235 and np.isfinite(sd).all() and (sd >= 0).all()
                        max_whisker = max(max_whisker, float(np.percentile(sd, 97.5)))
                        values.append(sd)
                    positions = np.arange(1, 11) + (i - 3.5) * 0.095
                    boxes = ax.boxplot(values, positions=positions, widths=0.082, whis=(2.5, 97.5),
                                       showfliers=False, patch_artist=True, manage_ticks=False,
                                       medianprops={"color": "black", "linewidth": 0.8},
                                       whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7})
                    for box in boxes["boxes"]:
                        box.set(facecolor=colors[i], alpha=0.65, linewidth=0.7)
                ax.set(xlabel="Fold", ylabel="Per-defendant prediction variability (SD)",
                       xticks=np.arange(1, 11), xlim=(0.45, 10.55), ylim=(0, max_whisker * 1.06))
                ax.grid(axis="y", alpha=0.2)
                ax.set_axisbelow(True)
                ax.legend(handles=[Patch(facecolor=colors[i], alpha=0.65, label=m.replace("_", " "))
                                   for i, m in enumerate(models)], loc="lower center", bbox_to_anchor=(0.5, 1.01),
                          ncol=4, frameon=False, handlelength=1.2, columnspacing=1.2)
                self.save(fig, f"ch4_sd_distributions_{experiment.lower()}.png")
        print("Exported both SD distributions at print-readable proportions; all 160 saved SD columns retained.")

    # Exports SHAP summaries and manuscript figures from the matched Fold 1 test sample.
    def shap_results(self):
        summaries = []
        shared_ids = None
        for experiment in CHAPTER4_EXPERIMENTS:
            records = {}
            for model in MODEL_NAMES:
                for fold in range(1, 11):
                    path = self.source_root / 'metrics' / experiment / 'shap_values' / model / f'SHAP_{model}_Test_Fold_{fold}.csv'
                    frame = self.read(path).rename(columns={'defendant_id': 'Defendant_ID', 'feature': 'Feature'})
                    summaries.extend(shap_feature_summary(frame, experiment, model, fold))
                    if fold != 1:
                        continue
                    population, features, ids, runs = _shap_comparison_values(frame)
                    if len(ids) != 20 or len(runs) != (100 if experiment == 'Dataset' else 10):
                        raise ValueError(f'Unexpected SHAP sample or run count: {path}')
                    if shared_ids is None:
                        shared_ids = ids
                    if ids != shared_ids:
                        raise ValueError('Chapter 4 SHAP figures require the same sampled test defendants.')
                    records[model] = population, features, ids, runs
            random_state = np.random.get_state()
            try:
                np.random.seed(42)
                combined, axes = plt.subplots(3, 2, figsize=(16, 18))
                for ax, (family, models) in zip(axes.flat, CHAPTER4_FAMILIES):
                    name = models[0].split('_')[0]
                    _draw_shap_comparison(ax, name, models, records, max_display=8)
                    fig, single_ax = plt.subplots(figsize=(10, 8))
                    _draw_shap_comparison(single_ax, name, models, records)
                    fig.suptitle(f'{experiment} — Test — Fold 1\n20 defendants; {len(records[models[0]][3])} runs per configuration', fontsize=12)
                    fig.tight_layout(rect=(0, 0, 1, 0.94))
                    stem = f'ch4_shap_comparison_{family}_{experiment.lower()}_test_fold1'
                    self.save(fig, stem + '.png')
                axes.flat[-1].axis('off')
                combined.suptitle(f'SHAP contributions — {experiment} — 20 test defendants — Fold 1', fontsize=17)
                combined.tight_layout(rect=(0, 0, 1, 0.96))
                stem = f'ch4_shap_comparison_{experiment.lower()}_test_fold1'
                self.save(combined, stem + '.png')
            finally:
                np.random.set_state(random_state)
        pd.DataFrame(summaries).to_csv(self.data_path('ch4_shap_feature_summary.csv'), index=False)

    # Counts defined MRIP estimates without recalculating neighborhoods or model predictions.
    def mrip_coverage(self):
        rows = []
        for experiment in CHAPTER4_EXPERIMENTS:
            for evaluation in EVAL_NAMES:
                for model in MODEL_NAMES:
                    path = self.source_root / 'metrics' / experiment / 'MRIP' / model / f'MRIP_{model}_{evaluation}.csv'
                    frame = self.read(path)
                    runs = frame.drop(columns=['Fold', 'Defendant_ID', 'Mean MRIP'])
                    defined = runs.notna()
                    rows.append({
                        'Experiment': experiment, 'Evaluation': evaluation, 'Configuration': model,
                        'Evaluated_Defendant_Fold_Rows': len(frame),
                        'Defined_Defendant_Fold_Rows': int(defined.any(axis=1).sum()),
                        'Total_Defendant_Runs': runs.size,
                        'Defined_Defendant_Runs': int(defined.to_numpy().sum()),
                        'Defined_Mean_Coverage_Percent': 100 * defined.any(axis=1).mean(),
                        'Defined_Estimate_Coverage_Percent': 100 * defined.to_numpy().mean(),
                    })
        pd.DataFrame(rows).to_csv(self.data_path('ch4_mrip_coverage.csv'), index=False)

    # Runs manuscript post-processing after both instability experiments have produced their metrics.
    def recreate(self, mode='all'):
        self.read.cache_clear()
        self.outcomes.cache_clear()
        self.sources.clear()
        self.plots.clear()
        settings = {'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 8,
                    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42,
                    'savefig.facecolor': 'white'}
        with plt.rc_context(settings):
            if mode == 'prediction-scatter-only':
                self.prediction_instability_figures()
                return
            if mode in ['radar-only', 'metric-radars-only', 'instability-radar-only']:
                frame = self.read(self.data_path('ch4_model_summary.csv'))
                if mode == 'radar-only':
                    self.radar_figure(frame)
                areas = ['instability'] if mode == 'instability-radar-only' else None
                self.metric_radar_figures(frame, areas=areas)
                return
            if mode not in ['all', 'summary-only']:
                raise ValueError(f'Unknown Chapter 4 output mode: {mode}')
            frame = self.aggregate()
            if mode == 'all':
                self.record_metric_figures()
                self.radar_figure(frame)
                self.metric_radar_figures(frame)
                self.fold_summaries()
                self.scatter_diagnostics()
                self.prediction_instability_figures()
                self.export_fairness()
                self.export_sd_plots()
                self.mrip_coverage()
                self.shap_results()
            manifest = {
                'source_root': str(self.source_root), 'figures': self.plots, 'sources': self.sources,
                'aggregation': 'Equal-weight means of ten within-fold summaries; MRIP uses defined fold means.',
                'roc': '100-point FPR grid; average TPR across runs within each fold; endpoints 0 and 1.',
                'calibration': 'Ten uniform bins; outcomes repeated in defendant-major order matching flattened probabilities.',
                'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
            self.data_path('ch4_sources.json').write_text(json.dumps(manifest, indent=2) + '\n')
            return frame


# Recreates all saved-result exports or a selected group without running the experiments.
def main():
    parser = argparse.ArgumentParser(description='Recreate Chapter 4 outputs from saved results.')
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, help='Root for generated metric summaries and images.')
    parser.add_argument('--plots-dir', type=Path, help='Root for experiment/metric image folders.')
    modes = ['summary-only', 'radar-only', 'metric-radars-only', 'instability-radar-only', 'prediction-scatter-only']
    group = parser.add_mutually_exclusive_group()
    for name in modes:
        group.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    mode = 'all'
    for name in modes:
        if getattr(args, name.replace('-', '_')):
            mode = name
    Chapter4Results(args.source_root, args.output_dir, plots_dir=args.plots_dir).recreate(mode)


if __name__ == '__main__':
    main()
