import numpy as np
import logging
import warnings
import os
from pathlib import Path
from sklearn.model_selection import KFold

# Hide SHAP warnings while retaining error messages.
logging.getLogger('shap').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', module=r'^shap(\.|$)')
warnings.filterwarnings('ignore', message=r'The NumPy global RNG was seeded by calling .*')

from DatasetInstability import DatasetInstability
from StochasticInstability import StochasticInstability
from init_dataset import init_dataset
from post_metrics import Chapter4Results

import joblib_actions as jla
import directory as dir

FOLD_RANDOM_SEED = 42
NO_OF_FOLDS = 10
DATA_DIR = 'data'

def init_data_dict(data, force_reset=False):
    if force_reset:
        for key, value in data.items():
            jla.to_joblib(DATA_DIR, key, value) 
        return data
    
    data_dict = {}
    for key in data:
        value = jla.get_data(DATA_DIR, key)
        data_dict[key] = (
            np.asarray(value).ravel()
            if ('y_' in key or '_ids' in key) and not 'list' in key
            else value
        )
    return data_dict

def get_k_split_data(X_train, y_train, train_ids):
        print('\n===== SPLITTING DATA TO K FOLDS =====')

        k_fold = KFold(
            n_splits=NO_OF_FOLDS,
            shuffle=True,
            random_state=FOLD_RANDOM_SEED
        )

        X_train_split_list = []
        y_train_split_list = []
        X_val_list = []
        y_val_list = []
        val_ids_fold_list = []

        for count, (train_idx, val_idx) in enumerate(
            k_fold.split(X_train), start=1
        ):
            print(f'Splitting.... ({count}/{NO_OF_FOLDS})', end='\r')

            X_train_split_list.append(X_train.iloc[train_idx].copy())
            y_train_split_list.append(y_train[train_idx])

            X_val_list.append(X_train.iloc[val_idx].copy())
            y_val_list.append(y_train[val_idx])

            val_ids_fold_list.append(train_ids[val_idx])

        print(f'Splitting.... ({NO_OF_FOLDS}/{NO_OF_FOLDS})')
        print()
        
        return {
            'X_train_split_list': X_train_split_list,
            'y_train_split_list': y_train_split_list,
            'X_val_list': X_val_list,
            'y_val_list': y_val_list,
            'val_ids_fold_list': val_ids_fold_list
        }
        
# Runs the experiments and then recreates the combined manuscript results.
def main():
    os.chdir(Path(__file__).resolve().parent)
    answer = input("Force restart training data? (y/n): ")
    print()
    force_reset_data = answer.strip().lower() == 'y'

    if force_reset_data:
        # Overwrite experiment files
        dataset = init_dataset()
        dir.clear_nested(DATA_DIR)
        init_data_dict(dataset, force_reset_data)

        split_data = get_k_split_data(
            dataset['X_train'], 
            dataset['y_train'], 
            dataset['train_ids']
        )
        init_data_dict(split_data, force_reset_data)

    dsi = DatasetInstability(NO_OF_FOLDS, force_reset_data)
    sti = StochasticInstability(NO_OF_FOLDS, force_reset_data)
    Chapter4Results().recreate()

if __name__ == '__main__':
    main()
