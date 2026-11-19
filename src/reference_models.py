from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

REFERENCE_RANDOM_SEED = 42

def make_reference_model(model_name, random_seed=REFERENCE_RANDOM_SEED):
    """Build the study configuration with a fixed training seed."""
    if model_name == 'LR_OFF':
        return LogisticRegression(max_iter=1000, random_state=random_seed)
    if model_name == 'LR_ON':
        return LogisticRegression(
            solver='saga', max_iter=1000, random_state=random_seed
        )
    if model_name == 'RF':
        return RandomForestClassifier(n_estimators=100, random_state=random_seed)
    if model_name in {'XGB_OFF', 'XGB_ON'}:
        sampling = (
            {'subsample': 0.8, 'colsample_bytree': 0.8}
            if model_name == 'XGB_ON' else {}
        )
        return XGBClassifier(
            objective='binary:logistic', max_depth=3, learning_rate=0.1,
            n_estimators=100, enable_categorical=False,
            random_state=random_seed, **sampling,
        )
    if model_name in {'LSVC_OFF', 'LSVC_ON'}:
        optimization = {'dual': True} if model_name == 'LSVC_ON' else {}
        return CalibratedClassifierCV(
            LinearSVC(random_state=random_seed, **optimization),
            method='sigmoid', cv=5,
        )
    if model_name == 'MLP':
        return MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1000,
            random_state=random_seed,
        )
    raise ValueError(f'Unknown reference model configuration: {model_name!r}')


def original_reference_prediction_path(predictions_dir, model_name, eval_name, fold_id):
    """Locate Dataset Instability's original-fold reference probabilities."""
    return (
        f'{predictions_dir}/Original_{model_name}_Predictions_{eval_name}_{fold_id}.csv'
    )
