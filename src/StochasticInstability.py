import numpy as np
import os
import joblib
import json

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from train_model import train_model

# Metrics
from post_metrics import PostMetrics
import runtime_metrics as rm

# Helper imports
import csv_actions as csva
import joblib_actions as jla
import directory as dir
from shap_sampling import prepare_shap_samples, take_shap_rows

# Constant variables
NO_OF_RANDOM_SEEDS = 10
INSTABILITY_TYPE = 'Stochastic'

# Constant lists
MODEL_NAMES = ['LR_OFF', 'LR_ON', 'LSVC_OFF', 'LSVC_ON', 'XGB_OFF', 'XGB_ON', 'RF', 'MLP']
EVAL_NAMES = ['Validation', 'Test']
FIXED_PARTITION_KEYS = (
    'X_train', 'y_train', 'X_test', 'y_test', 'train_ids', 'test_ids',
    'X_train_split_list', 'y_train_split_list', 'X_val_list', 'y_val_list',
    'val_ids_fold_list',
)

class StochasticInstability:
    def __init__(self, no_of_folds, force_reset=False):
        print('\n===== RUNNING STOCHASTIC INSTABILITY =====')   

        force_train = force_reset
        if not force_reset:
            answer = input('Stochastic Instability: Force retrain models? (y/n): ')
            print()
            force_train = answer.strip().lower() == 'y'
        
        self.no_of_folds = no_of_folds
        self.data_dir = 'data'
        self.models_dir = f'models/{INSTABILITY_TYPE}'
        self.predictions_dir = f'predictions/{INSTABILITY_TYPE}'
        self.ref_models_dir = 'models/Dataset'
        self.ref_predictions_dir = 'predictions'
        
        self.init_data_dict(FIXED_PARTITION_KEYS)
        [
            self.scaled_X_train_split_list,
            self.transf_X_val_list,
            self.transf_X_test_list
        ] = self.get_X_scaled()
        
        if force_train:
            self.train_models()
            dir.clear_nested(self.predictions_dir)
            dir.clear_nested(self.predictions_dir)
            
            self.generate_predictions()
        self.generate_metrics(force_reset or force_train)

    # Gets scaled version of the data as an array
    def get_X_scaled(self):
        print('\n===== SCALED VERSIONS =====')
        scaled_X_train_split_list = []
        transf_X_val_list = []
        transf_X_test_list = []

        for fold_id in range(1, self.no_of_folds + 1):
            X_train_fold = self.X_train_split_list[fold_id-1]
            X_val_fold = self.X_val_list[fold_id-1]

            scaler = StandardScaler()

            scaled_X_train = scaler.fit_transform(X_train_fold)
            transf_X_val = scaler.transform(X_val_fold)
            transf_X_test = scaler.transform(self.X_test)
            
            scaled_X_train_split_list.append(scaled_X_train)
            transf_X_val_list.append(transf_X_val)
            transf_X_test_list.append(transf_X_test)

            print(f'Fold {fold_id}/{self.no_of_folds}', end="\r")
        print(f'Fold {self.no_of_folds}/{self.no_of_folds}')
               
        return [
            scaled_X_train_split_list,
            transf_X_val_list,
            transf_X_test_list
        ]
    
    def init_data_dict(self, keys):
        data = self.load_partition_data(self.data_dir)
        for key in keys:
            setattr(self, key, data[key])

    @staticmethod
    def load_partition_data(data_dir):
        data = {}
        for key in FIXED_PARTITION_KEYS:
            value = jla.get_data(data_dir, key)
            data[key] = (
                np.asarray(value).ravel()
                if ('y_' in key or '_ids' in key) and 'list' not in key
                else value
            )
        return data
    
    
    # =======================
    # MODEL-RELATED FUNCTIONS
    # =======================

    # Gets the trained models as an array
    def train_models(self):
        print('\n===== TRAINING MODELS =====')
        
        for model_name in MODEL_NAMES:
            train_model(
                self.X_train_split_list if model_name.startswith(('RF', 'XGB')) else self.scaled_X_train_split_list,
                self.y_train_split_list,
                self.no_of_folds,
                NO_OF_RANDOM_SEEDS,
                INSTABILITY_TYPE, 
                self.models_dir,
                model_name
            ) 

    # Gets the predictions from the trained models
    def generate_predictions(self):
        dir.create_nested(self.ref_predictions_dir)
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                print(f'Model: {model_name}')
                
                for fold_id in range(1, self.no_of_folds + 1):
                    if not model_name.startswith(('RF', 'XGB')):
                        X_eval = (
                            self.transf_X_val_list[fold_id-1]
                            if eval_name == 'Validation'
                            else self.transf_X_test_list[fold_id-1]
                        )
                    else:
                        X_eval = (
                            self.X_val_list[fold_id-1]
                            if eval_name == 'Validation'
                            else self.X_test
                        )

                    # Get original model predictions
                    prediction_path =  f'{self.ref_predictions_dir}/Original_{model_name}_Predictions_{eval_name}_{fold_id}.csv'
                    if not os.path.isfile(prediction_path):
                        model = jla.get_model(self.ref_models_dir, model_name, fold_id, None, 'Original')
                        original_probabilities = model.predict_proba(X_eval)[:, 1]
                        csva.save_to_csv(prediction_path, 'Original', original_probabilities)

                    # Get random seed model predictions
                    for random_seed in range(1, NO_OF_RANDOM_SEEDS + 1):
                        print(f'Fold {fold_id}/{self.no_of_folds} - Getting predictions... {round((random_seed/NO_OF_RANDOM_SEEDS)*100)}%', end='\r')
                        
                        model = jla.get_model(self.models_dir, model_name, fold_id, random_seed, 'Random_Seed')
                        y_pred_proba = model.predict_proba(X_eval)[:, 1]

                        csv_path = (f'{self.predictions_dir}/{model_name}_Predictions_{eval_name}_{fold_id}.csv')
                        csva.save_to_csv(csv_path, f'Random_Seed_{random_seed}', y_pred_proba)
                    print(f'Fold {fold_id}/{self.no_of_folds} - Getting predictions... 100%')
                print()

    # ===============
    # METRIC-SPECIFIC
    # ===============      
    
    # Gets all metric results  
    def generate_metrics(self, force_reset=False):
        print('\n===== METRICS =====')
        
        pm = PostMetrics(
            self.X_train, self.y_train,
            self.X_val_list, self.y_val_list, self.val_ids_fold_list,
            self.X_test, self.y_test, self.test_ids,
            self.no_of_folds,
            self.predictions_dir,
            INSTABILITY_TYPE,
            force_reset
        )
        
        pm.roc_auc()
        pm.brier_score()
        pm.calibration_curve()
        pm.supplementary_metrics()
        
        pm.per_defendant_prediction_variability()
        pm.mean_prediction_vs_defendant_sd_plot()
        pm.per_run_mean_absolute_error()

        pm.mean_absolute_prediction_error()
        pm.mape_instability_plot()
        pm.prediction_instability_scatter()
        
        pm.classification_instability_index()
        pm.top_k_jaccard()
        
        pm.demographic_false_positive_rate()
        self.generate_mrip_results()
        self.generate_shap_values()
        pm.shap_analysis()
    
    # Gets the MRIP results   
    def generate_mrip_results(self):        
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                print(f'MRIP for {model_name}')
                
                mrip_dir = f'metrics/{INSTABILITY_TYPE}/MRIP/{model_name}'
                dir.create_nested(mrip_dir)

                records = []
                for fold_id in range(1, self.no_of_folds + 1):
                    X_fit = self.X_train_split_list[fold_id-1]
                    X_ref = self.X_val_list[fold_id-1]
                    y_ref = self.y_val_list[fold_id-1]
                    
                    eval_ids = (
                        self.val_ids_fold_list[fold_id-1]
                        if eval_name == 'Validation'
                        else self.test_ids
                    )
                    X_eval = (
                        self.X_val_list[fold_id-1]
                        if eval_name == 'Validation'
                        else self.X_test
                    )

                    for random_seed in range(1, NO_OF_RANDOM_SEEDS + 1):
                        print(
                            f'MRIP {model_name}: Fold {fold_id}/{self.no_of_folds}, '
                            f'Seed {random_seed}/{NO_OF_RANDOM_SEEDS}',
                            end='\r'
                        )
                        model = jla.get_model(self.models_dir, model_name, fold_id, random_seed, 'Random_Seed')

                        records.extend(rm.MRIP(
                            X_ref,
                            y_ref,
                            X_eval,
                            eval_ids,
                            model_name,
                            model,
                            fold_id,
                            random_seed,
                            X_fit=X_fit,
                            reference_ids=self.val_ids_fold_list[fold_id-1],
                            exclude_self=eval_name == 'Validation',
                        ))

                csv_path = f'{mrip_dir}/MRIP_{model_name}_{eval_name}.csv'
                rm.save_mrip_results(records, csv_path, run_label='Random Seed')
        
    # Generates SHAP values for the fixed 20-defendant sample in every run.
    def generate_shap_values(self):
        feature_names = self.X_train.columns
        samples = prepare_shap_samples(
            self.val_ids_fold_list, self.y_val_list, self.test_ids, self.y_test,
            f'metrics/{INSTABILITY_TYPE}/shap_values/Selections',
        )
        
        for eval_name in EVAL_NAMES:
            for model_name in MODEL_NAMES:
                print(f'SHAP for {model_name}')
                
                shap_dir = f'metrics/{INSTABILITY_TYPE}/shap_values/{model_name}'
                dir.create_nested(shap_dir)

                for fold_id in range(1, self.no_of_folds + 1):
                    positions, eval_ids = samples[(eval_name, fold_id)]

                    if not model_name.startswith(('RF', 'XGB')):
                        X_ref = self.scaled_X_train_split_list[fold_id-1]
                        X_eval = (
                            self.transf_X_val_list[fold_id-1]
                            if eval_name == 'Validation'
                            else self.transf_X_test_list[fold_id-1]
                        )
                    else:
                        X_ref = self.X_train_split_list[fold_id-1]
                        X_eval = (
                            self.X_val_list[fold_id-1]
                            if eval_name == 'Validation'
                            else self.X_test
                        )
                        
                    X_eval = take_shap_rows(X_eval, positions)
                    shap_records = []
                    for random_seed in range(1, NO_OF_RANDOM_SEEDS + 1):
                        print(
                            f'SHAP {model_name}: Fold {fold_id}/{self.no_of_folds}, '
                            f'Random seed {random_seed}/{NO_OF_RANDOM_SEEDS}',
                            end='\r'
                        )

                        trained_model = jla.get_model(self.models_dir, model_name, fold_id, random_seed, 'Random_Seed')
                        shap_records.append(rm.get_shap_values(
                            X_ref,
                            X_eval,
                            eval_ids,
                            feature_names,
                            model_name,
                            trained_model,
                            random_seed,
                            run_label='Random_Seed'
                        ))

                    csv_path = f'{shap_dir}/SHAP_{model_name}_{eval_name}_Fold_{fold_id}.csv'
                    rm.save_shap_values(shap_records, csv_path)

