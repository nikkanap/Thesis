"""Run with: src/venv/bin/python -B -m unittest discover -s tests."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import joblib
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

import StochasticInstability as stochastic
import DatasetInstability as dataset_module
import post_metrics
from model_routing import requires_scaling
from reference_models import make_reference_model, original_reference_prediction_path


class SharedPartitionTests(unittest.TestCase):
    def setUp(self):
        self.context = contextlib.ExitStack()
        self.addCleanup(self.context.close)
        temporary = self.context.enter_context(tempfile.TemporaryDirectory())
        self.context.enter_context(contextlib.chdir(temporary))
        self.context.enter_context(contextlib.redirect_stdout(io.StringIO()))
        for module in (stochastic, dataset_module):
            self.context.enter_context(patch.object(module, 'MODEL_NAMES', ['LR_OFF', 'RF']))
            self.context.enter_context(patch.object(module, 'NO_OF_FOLDS', 2))
        self.context.enter_context(patch.object(stochastic, 'NO_OF_RANDOM_SEEDS', 2))
        X, y = make_classification(n_samples=90, n_features=6, n_informative=4, random_state=9)
        X = pd.DataFrame(X * 20 + 50)
        # Deliberately use alternating rows, not independently generated KFold splits.
        self.data = {
            'X_train': X.iloc[:80], 'y_train': y[:80],
            'X_test': X.iloc[80:], 'y_test': y[80:],
            'train_ids': np.arange(100, 180), 'test_ids': np.arange(300, 310),
            'X_train_split_list': [X.iloc[:80:2], X.iloc[1:80:2]],
            'y_train_split_list': [y[:80:2], y[1:80:2]],
            'X_val_list': [X.iloc[1:80:2], X.iloc[:80:2]],
            'y_val_list': [y[1:80:2], y[:80:2]],
            'val_ids_fold_list': [np.arange(101, 180, 2), np.arange(100, 180, 2)],
        }
        self.write_partitions('data/Dataset', self.data)
        self.write_partitions('data/Stochastic', self.data)
        original = dataset_module.DatasetInstability.__new__(dataset_module.DatasetInstability)
        for key, value in self.data.items():
            setattr(original, key, value)
        original.models_dir = 'models/Dataset'
        original.predictions_dir = 'predictions/Dataset'
        (original.original_scaled_X_train_list,
         original.original_transf_X_val_list,
         original.original_transf_X_test_list) = original.get_original_X_scaled()
        original.train_original_models()
        original.generate_original_predictions()
        Path('predictions/Stochastic').mkdir(parents=True)
        for name in stochastic.MODEL_NAMES:
            for fold in (1, 2):
                Path(f'models/Stochastic/{name}').mkdir(parents=True, exist_ok=True)
                for seed in (1, 2):
                    Path(f'models/Stochastic/{name}/Fold_{fold}_Random_Seed_{seed}.joblib').write_bytes(b'cached-run')
                for evaluation in stochastic.EVAL_NAMES:
                    count = len(self.data['X_test'] if evaluation == 'Test' else self.data['X_val_list'][fold - 1])
                    pd.DataFrame({f'Random_Seed_{seed}': [0.3] * count for seed in (1, 2)}).to_csv(
                        f'predictions/Stochastic/{name}_Predictions_{evaluation}_{fold}.csv', index=False
                    )
        self.reference_bytes = {
            p: p.read_bytes() for directory in ['models/Dataset', 'predictions/Dataset']
            for p in Path(directory).rglob('*') if p.is_file()
        }

    @staticmethod
    def write_partitions(directory, data):
        Path(directory).mkdir(parents=True, exist_ok=True)
        for key, value in data.items():
            joblib.dump(value, Path(directory) / f'{key}.joblib')

    def create_experiment(self, force_reset=False):
        with patch.object(stochastic.StochasticInstability, 'generate_metrics') as metrics:
            experiment = stochastic.StochasticInstability(force_reset=force_reset)
        return experiment, metrics

    def test_resume_reads_dataset_partitions_and_reuses_original_references_without_fitting(self):
        with patch.object(stochastic.StochasticInstability, 'train_models') as train, \
                patch.object(stochastic.StochasticInstability, 'generate_predictions') as predict:
            experiment, metrics = self.create_experiment()
        train.assert_not_called()
        predict.assert_not_called()
        metrics.assert_called_once_with(False)
        for key in stochastic.FIXED_PARTITION_KEYS:
            self.assertEqual(joblib.hash(getattr(experiment, key)), joblib.hash(self.data[key]))
        self.assertFalse(hasattr(experiment, 'X_boot_list'))
        self.assertEqual(experiment.data_dir, 'data/Dataset')
        self.assertTrue(Path('models/Stochastic/fixed_partition_source.json').is_file())
        for path, original in self.reference_bytes.items():
            self.assertEqual(path.read_bytes(), original)
        for name in stochastic.MODEL_NAMES:
            self.assertEqual(experiment.get_reference_model_path(name, 1), f'models/Dataset/{name}/Fold_1_Original.joblib')
        # The saved fingerprint supersedes legacy snapshots on later loads.
        for path in Path('data/Stochastic').glob('*.joblib'):
            path.unlink()
        self.assertTrue(experiment.cached_partitions_match())

    def test_reordered_validation_rows_in_legacy_runs_force_retraining(self):
        legacy = dict(self.data)
        legacy['X_val_list'] = [self.data['X_val_list'][0].iloc[::-1], self.data['X_val_list'][1]]
        self.write_partitions('data/Stochastic', legacy)
        with patch.object(stochastic.StochasticInstability, 'train_models') as train, \
                patch.object(stochastic.StochasticInstability, 'generate_predictions') as predict:
            experiment, metrics = self.create_experiment()
        train.assert_called_once_with()
        predict.assert_called_once_with()
        metrics.assert_called_once_with(True)
        pd.testing.assert_frame_equal(experiment.X_val_list[0], self.data['X_val_list'][0])

    def test_force_reset_retrains_runs_but_keeps_shared_data_and_references(self):
        with patch.object(stochastic.StochasticInstability, 'train_models') as train, \
                patch.object(stochastic.StochasticInstability, 'generate_predictions') as predict:
            experiment, metrics = self.create_experiment(force_reset=True)
        train.assert_called_once_with()
        predict.assert_called_once_with()
        metrics.assert_called_once_with(True)
        self.assertEqual(experiment.partition_fingerprint(), joblib.hash(self.data))
        for path, original in self.reference_bytes.items():
            self.assertEqual(path.read_bytes(), original)

    def test_missing_reference_predictions_are_backfilled_using_saved_dataset_model(self):
        path = Path(original_reference_prediction_path('predictions/Dataset', 'LR_OFF', 'Test', 1))
        expected = pd.read_csv(path)
        path.unlink()
        with patch.object(stochastic.StochasticInstability, 'train_models') as train:
            self.create_experiment()
        train.assert_not_called()
        pd.testing.assert_frame_equal(pd.read_csv(path), expected)
        for model_path, original in self.reference_bytes.items():
            if model_path.suffix == '.joblib':
                self.assertEqual(model_path.read_bytes(), original)

    def test_missing_dataset_reference_model_does_not_train_a_separate_baseline(self):
        Path('models/Dataset/LR_OFF/Fold_1_Original.joblib').unlink()
        with patch.object(stochastic.StochasticInstability, 'train_models') as train:
            with self.assertRaisesRegex(FileNotFoundError, 'Dataset original reference model'):
                self.create_experiment()
        train.assert_not_called()

    def test_missing_shared_data_fails_without_creating_an_independent_partition(self):
        Path('data/Dataset/X_train.joblib').unlink()
        with patch.object(stochastic.StochasticInstability, 'train_models') as train:
            with self.assertRaisesRegex(FileNotFoundError, 'Dataset Instability partitions'):
                self.create_experiment(force_reset=True)
        train.assert_not_called()

    def test_missing_seed_predictions_are_regenerated_without_refitting_matching_runs(self):
        Path('predictions/Stochastic/LR_OFF_Predictions_Test_1.csv').unlink()
        with patch.object(stochastic.StochasticInstability, 'train_models') as train, \
                patch.object(stochastic.StochasticInstability, 'generate_predictions') as predict:
            self.create_experiment()
        train.assert_not_called()
        predict.assert_called_once_with()


class ReferenceMetricTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.metrics = post_metrics.PostMetrics.__new__(post_metrics.PostMetrics)
        self.metrics.predictions_dir = self.temporary.name
        self.metrics.reference_predictions_dir = f'{self.temporary.name}/dataset-references'
        Path(self.metrics.reference_predictions_dir).mkdir()
        self.metrics.metrics_dir = f'{self.temporary.name}/metrics'
        self.metrics.instability_type = 'Stochastic'
        self.metrics.no_of_folds = 1
        self.metrics.test_defendant_ids = np.arange(3)
        self.metrics.val_defendant_ids_list = [np.arange(3)]
        self.predictions = pd.DataFrame({
            f'Random_Seed_{r}': [0.2, 0.8, 0.2] for r in range(1, 11)
        })
        for evaluation in post_metrics.EVAL_NAMES:
            self.predictions.to_csv(
                f'{self.temporary.name}/LR_ON_Predictions_{evaluation}_1.csv',
                index=False,
            )
            pd.DataFrame({'Original': [0.8, 0.2, 0.5]}).to_csv(
                original_reference_prediction_path(
                    self.metrics.reference_predictions_dir, 'LR_ON', evaluation, 1
                ), index=False,
            )

    def test_cii_mape_and_plots_use_seed_reference_not_run_mean(self):
        with patch.object(post_metrics, 'MODEL_NAMES', ['LR_ON']), \
                patch('matplotlib.figure.Figure.savefig', autospec=True) as save, \
                contextlib.redirect_stdout(io.StringIO()):
            self.metrics.classification_instability_index()
            self.metrics.mean_absolute_prediction_error()
            self.metrics.mape_instability_plot()
            self.metrics.prediction_instability_scatter()
        for evaluation in post_metrics.EVAL_NAMES:
            cii_path = self.metrics.generate_csv_path(
                f'{self.metrics.metrics_dir}/CII/LR_ON', 'LR_ON', 'CII',
                evaluation, fold_id=1,
            )
            cii = pd.read_csv(cii_path)
            np.testing.assert_allclose(cii['CII'], 1.0)
            np.testing.assert_array_equal(cii['Reference_Class'], [1, 0, 1])
            mape_path = self.metrics.generate_csv_path(
                f'{self.metrics.metrics_dir}/MAPE/LR_ON', 'LR_ON', 'MAPE',
                evaluation, fold_id=1,
            )
            np.testing.assert_allclose(
                pd.read_csv(mape_path)['MAPE'], [0.6, 0.6, 0.3]
            )
            raw = pd.read_csv(
                f'{self.metrics.metrics_dir}/Prediction_Instability_Scatter/'
                f'LR_ON/Prediction_Instability_Scatter_Stochastic_'
                f'{evaluation}_Fold_1_Raw.csv'
            )
            self.assertEqual(len(raw), 30)
            self.assertEqual(raw['Run'].nunique(), 10)
            np.testing.assert_allclose(
                raw.groupby('Defendant_ID')['Reference_Prediction'].first(),
                [0.8, 0.2, 0.5],
            )
        scatter_axes = [call.args[0].axes[0] for call in save.call_args_list
                        if 'Prediction_Instability_Scatter' in str(call.args[1])]
        self.assertEqual(len(scatter_axes), 2)
        for axes in scatter_axes:
            self.assertIn('seed 42', axes.get_xlabel())
            self.assertEqual(axes.get_ylabel(), 'Seed-Based Model Prediction')
            self.assertIn('Seed-based fits: 10', axes.texts[0].get_text())

    def test_missing_reference_fails_instead_of_using_mean_across_seeds(self):
        Path(original_reference_prediction_path(
            self.metrics.reference_predictions_dir, 'LR_ON', 'Test', 1
        )).unlink()
        with self.assertRaises(FileNotFoundError):
            self.metrics.get_reference_predictions('LR_ON', 'Test', 1, self.predictions)

    def test_mismatched_reference_length_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'differ in length'):
            self.metrics.get_reference_predictions(
                'LR_ON', 'Test', 1, self.predictions.iloc[:2]
            )

    def test_dataset_experiment_still_reads_original_model_predictions(self):
        self.metrics.instability_type = 'Dataset'
        pd.DataFrame({'Original': [0.1, 0.4, 0.9]}).to_csv(
            f'{self.metrics.reference_predictions_dir}/Original_LR_ON_Predictions_Test_1.csv',
            index=False,
        )
        result = self.metrics.get_reference_predictions(
            'LR_ON', 'Test', 1, self.predictions
        )
        np.testing.assert_allclose(result, [0.1, 0.4, 0.9])


if __name__ == '__main__':
    unittest.main()
