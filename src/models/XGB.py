import xgboost as xgb

import directory as dir
import joblib
import os

def XGBoost_Off(
    X_train_list,
    y_train_list,
    no_of_folds,
    no_of_runs,
    instability_type, 
    models_dir,
    random_seed=None
):
    print('Model: XGBoost')
    final_model_dir = f'{models_dir}/XGB_OFF'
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
            
            model = xgb.XGBClassifier(
                objective='binary:logistic',
                max_depth=3,
                learning_rate=0.1,
                n_estimators=100,
                enable_categorical=False,
                random_state=(
                    random_seed
                    if instability_type == 'Dataset'
                    else nth_run
                )
            )
            model.fit(X_train, y_train)
            joblib.dump(model, model_path)
            
        print(f'Fold {fold_id}/{no_of_folds} (100%)')
    print()
                
def XGBoost_On(
    X_train_list,
    y_train_list,
    no_of_folds,
    no_of_runs,
    instability_type, 
    models_dir,
    random_seed=None
):
    print('Model: XGBoost')
    final_model_dir = f'{models_dir}/XGB_ON'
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
            
            model = xgb.XGBClassifier(
                objective='binary:logistic',
                max_depth=3,
                learning_rate=0.1,
                n_estimators=100,
                # Activate row and feature subsampling during tree construction.
                subsample=0.8,
                colsample_bytree=0.8,
                enable_categorical=False,
                random_state=(
                    random_seed
                    if instability_type == 'Dataset'
                    else nth_run
                )
            )
            model.fit(X_train, y_train)
            joblib.dump(model, model_path)
            
        print(f'Fold {fold_id}/{no_of_folds} (100%)')
    print()

        