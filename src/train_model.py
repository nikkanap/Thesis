from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

import directory as dir
import joblib
import os

def train_model(
    X_train_list,
    y_train_list,
    no_of_folds,
    no_of_runs,
    instability_type,
    models_dir,
    model_name,
    random_seed=None,
):
    print(f'Model: {model_name}')
    final_model_dir = f'{models_dir}/{model_name}'
    dir.create_nested(final_model_dir)
    
    for fold_id in range(1, no_of_folds + 1):
        X_train_fold = X_train_list[fold_id-1]
        y_train_fold = y_train_list[fold_id-1]
        
        for nth_run in range(1, no_of_runs + 1):
            print(f'Fold {fold_id}/{no_of_folds} ({round(((nth_run)/no_of_runs)*100)}%)', end='\r')
            model_path = os.path.join(
                final_model_dir,
                f"Fold_{fold_id}_{'Bootstrap' if instability_type == 'Dataset' else ('Random_Seed' if instability_type == 'Stochastic' else 'Original')}{'' if instability_type == 'Original' else f'_{nth_run}'}.joblib"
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
            
            model = None
            if 'RF' in model_name:
                model = RandomForestClassifier(
                    n_estimators=100, 
                    random_state=(
                        random_seed 
                        if instability_type in ['Dataset', 'Original'] 
                        else nth_run
                    )
                )
            elif 'XGB' in model_name:
                sampling = (
                    {'subsample': 0.8, 'colsample_bytree': 0.8}
                    if model_name == 'XGB_ON'
                    else {}
                )

                model = xgb.XGBClassifier(
                    objective='binary:logistic',
                    max_depth=3,
                    learning_rate=0.1,
                    n_estimators=100,
                    enable_categorical=False,
                    random_state=(
                        random_seed
                        if instability_type in ['Dataset', 'Original'] 
                        else nth_run
                    ),
                    **sampling,
                )
            elif 'LR' in model_name:
                solver = (
                    {'solver':'saga'}
                    if model_name == 'LR_ON'
                    else {}
                )
                model = LogisticRegression(
                    max_iter=1000,
                    random_state=(
                        random_seed 
                        if instability_type in ['Dataset', 'Original'] 
                        else nth_run
                    ),
                    **solver
                )
            elif 'LSVC' in model_name:
                base_model = LinearSVC(
                    dual=True if model_name == 'LSVC_ON' else 'auto',
                    random_state=(
                        random_seed 
                        if instability_type in ['Dataset', 'Original'] 
                        else nth_run
                    )
                )
                model = CalibratedClassifierCV(
                    base_model,
                    method='sigmoid',
                    cv=5,
                )
            elif 'MLP' in model_name:
                model = MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=1000,
                    random_state=(
                        random_seed 
                        if instability_type in ['Dataset', 'Original'] 
                        else nth_run
                    )
                )
            else:
                raise ValueError(f'Invalid model name: {model_name}.')
            model.fit(X_train, y_train)
            joblib.dump(model, model_path)
            
        print(f'Fold {fold_id}/{no_of_folds} (100%)')
    print()
            
            
            
            

            
        
        
