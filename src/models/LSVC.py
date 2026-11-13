from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

import directory as dir
import joblib
import os

def Linear_SVC_Off(
    X_train_list,
    y_train_list,
    no_of_folds,
    no_of_runs,
    instability_type, 
    models_dir,
    random_seed=None                
):
    print('Model: Linear Support Vector Machine')
    final_model_dir = f'{models_dir}/LSVC_OFF'
    dir.create_nested(final_model_dir)
    
    for fold_id in range(1, no_of_folds + 1):
        X_train_fold = X_train_list[fold_id-1]
        y_train_fold = y_train_list[fold_id-1]
        
        for nth_run in range(1, no_of_runs + 1):
            print(f'Fold {fold_id}/{no_of_folds} ({round(((nth_run)/no_of_runs)*100)}%)', end='\r')
            model_path = os.path.join(
                final_model_dir,
                f"Fold_{fold_id}_{'Bootstrap' if instability_type == 'Dataset' else 'Random_Seed'}_{nth_run}.joblib"
            )
            
            X_train = (
                X_train_fold[nth_run-1]
                if instability_type == 'Dataset'
                else X_train_fold
            )
            y_train = (
                y_train_fold[nth_run-1]
                if instability_type == 'Dataset'
                else y_train_fold
            )
                
            model = LinearSVC(
                random_state=(
                    random_seed 
                    if instability_type == 'Dataset'
                    else nth_run
                )
            )
            calibrated_svc = CalibratedClassifierCV(
                model,
                method='sigmoid',
                cv=5,
            )
            calibrated_svc.fit(X_train, y_train)   
            joblib.dump(calibrated_svc, model_path)
            
        print(f'Fold {fold_id}/{no_of_folds} (100%)')
    print()

def Linear_SVC_On(
    X_train_list,
    y_train_list,
    no_of_folds,
    no_of_runs,
    instability_type, 
    models_dir,
    random_seed=None                
):
    print('Model: Linear Support Vector Machine (Randomness-Induced: ON)')
    final_model_dir = f'{models_dir}/LSVC_ON'
    dir.create_nested(final_model_dir)
    
    for fold_id in range(1, no_of_folds + 1):
        X_train_fold = X_train_list[fold_id-1]
        y_train_fold = y_train_list[fold_id-1]
        
        for nth_run in range(1, no_of_runs + 1):
            print(f'Fold {fold_id}/{no_of_folds} ({round(((nth_run)/no_of_runs)*100)}%)', end='\r')
            model_path = os.path.join(
                final_model_dir,
                f"Fold_{fold_id}_{'Bootstrap' if instability_type == 'Dataset' else 'Random_Seed'}_{nth_run}.joblib"
            )
            
            X_train = (
                X_train_fold[nth_run-1]
                if instability_type == 'Dataset'
                else X_train_fold
            )
            y_train = (
                y_train_fold[nth_run-1]
                if instability_type == 'Dataset'
                else y_train_fold
            )
                
            model = LinearSVC(
                # Dual coordinate descent uses random_state for feature selection.
                dual=True,
                random_state=(
                    random_seed 
                    if instability_type == 'Dataset'
                    else nth_run
                )
            )
            calibrated_svc = CalibratedClassifierCV(
                model,
                method='sigmoid',
                cv=5,
            )
            calibrated_svc.fit(X_train, y_train)   
            joblib.dump(calibrated_svc, model_path)
            
        print(f'Fold {fold_id}/{no_of_folds} (100%)')
    print()
        
