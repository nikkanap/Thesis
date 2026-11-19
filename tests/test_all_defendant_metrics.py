"""Coverage and aggregation checks for all-defendant MRIP and SHAP outputs."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

import DatasetInstability as dataset_module
import StochasticInstability as stochastic_module
import post_metrics
import runtime_metrics as runtime
from model_routing import requires_scaling
from reference_models import make_reference_model


class GenerationCoverageTests(unittest.TestCase):
    def test_both_experiments_pass_all_rows_and_runs_with_correct_scaling(self):
        for module, class_name, run_constant, prefix in [
            (dataset_module, 'DatasetInstability', 'NO_OF_BOOTSTRAPS', 'Bootstrap'),
            (stochastic_module, 'StochasticInstability', 'NO_OF_RANDOM_SEEDS', 'Random_Seed'),
        ]:
            with self.subTest(experiment=class_name), tempfile.TemporaryDirectory() as tmp:
                experiment = getattr(module, class_name).__new__(getattr(module, class_name))
                experiment.models_dir = 'unused'
                experiment.X_train = pd.DataFrame({'a': [0., 1.], 'b': [1., 2.]})
                experiment.X_train_split_list = [experiment.X_train] * 2
                experiment.y_train_split_list = [np.array([0, 1])] * 2
                experiment.X_val_list = [experiment.X_train.copy(), pd.DataFrame({'a': [2., 3., 4.], 'b': [3., 4., 5.]})]
                experiment.val_ids_fold_list = [np.array([12, 11]), np.array([21, 23, 22])]
                experiment.X_test = pd.DataFrame({'a': [5., 6., 7., 8.], 'b': [6., 7., 8., 9.]})
                experiment.test_ids = np.array([104, 101, 103, 102])
                experiment.X_boot_list = [[experiment.X_train] * 2 for _ in range(2)]
                experiment.y_boot_list = [[np.array([0, 1])] * 2 for _ in range(2)]
                if module is dataset_module:
                    experiment.scaled_X_boot_list = [[experiment.X_train.to_numpy() + r * 100 for r in (1, 2)] for _ in range(2)]
                    experiment.transf_X_val_list = [[values.to_numpy() + r * 100 for r in (1, 2)] for values in experiment.X_val_list]
                    experiment.transf_X_test_list = [[experiment.X_test.to_numpy() + r * 100 for r in (1, 2)] for _ in range(2)]
                else:
                    experiment.scaled_X_train_split_list = [experiment.X_train.to_numpy() + 100] * 2
                    experiment.transf_X_val_list = [values.to_numpy() + 100 for values in experiment.X_val_list]
                    experiment.transf_X_test_list = [experiment.X_test.to_numpy() + 100] * 2

                def mrip(X_ref, y_ref, X_eval, ids, name, model, fold, run):
                    expected = experiment.X_val_list[fold - 1] if len(ids) != 4 else experiment.X_test
                    np.testing.assert_allclose(X_eval, expected)
                    return [dict(Defendant_ID=d, Fold=fold, Run=run, MRIP=run / 10, Neighbor_Count=1) for d in ids]

                def shap_values(X_ref, X_eval, ids, features, name, model, run, run_label):
                    expected_raw = next((values for values in experiment.X_val_list if len(values) == len(ids)), experiment.X_test)
                    offset = ((run if module is dataset_module else 1) * 100 if requires_scaling(name) else 0)
                    np.testing.assert_allclose(X_eval, expected_raw.to_numpy() + offset)
                    self.assertEqual(len(X_eval), len(ids))
                    return {'Defendant_ID': np.repeat(ids, 2), 'Feature': np.tile(features, len(ids)), f'{run_label}_{run}': np.full(len(ids) * 2, run)}

                with contextlib.chdir(tmp), \
                        patch.object(module, 'MODEL_NAMES', ['LR_ON', 'RF']), \
                        patch.object(module, 'NO_OF_FOLDS', 2), \
                        patch.object(module, run_constant, 2), \
                        patch.object(module.jla, 'get_model', return_value=Mock()), \
                        patch.object(runtime, 'MRIP', side_effect=mrip) as mrip_mock, \
                        patch.object(runtime, 'get_shap_values', side_effect=shap_values) as shap_mock, \
                        contextlib.redirect_stdout(io.StringIO()):
                    experiment.generate_mrip_results()
                    experiment.generate_shap_values()
                    self.assertEqual(mrip_mock.call_count, 16)
                    self.assertEqual(shap_mock.call_count, 16)
                    for name in ['LR_ON', 'RF']:
                        base = Path('metrics') / module.INSTABILITY_TYPE
                        for evaluation in ['Validation', 'Test']:
                            wide = pd.read_csv(base / 'MRIP' / name / f'MRIP_{name}_{evaluation}.csv')
                            self.assertEqual(len(wide), 5 if evaluation == 'Validation' else 8)
                            raw = pd.read_csv(base / 'MRIP' / name / f'Per_Run_MRIP_{name}_{evaluation}.csv')
                            self.assertEqual(len(raw), 10 if evaluation == 'Validation' else 16)
                            for fold in (1, 2):
                                saved = pd.read_csv(base / 'shap_values' / name / f'SHAP_{name}_{evaluation}_Fold_{fold}.csv')
                                ids = experiment.val_ids_fold_list[fold - 1] if evaluation == 'Validation' else experiment.test_ids
                                np.testing.assert_array_equal(saved['Defendant_ID'].unique(), ids)
                                self.assertEqual(len(saved), len(ids) * 2)
                                self.assertEqual(list(saved.columns[2:]), [f'{prefix}_1', f'{prefix}_2'])


class RuntimeMetricTests(unittest.TestCase):
    def test_mrip_covers_every_case_preserves_bootstrap_duplicates_and_empty_neighbors(self):
        X_ref = pd.DataFrame({'x': [0., 0., 0., 10.]})
        X_eval = pd.DataFrame({'x': [0., 10., 100., 0.]})
        for name in ['RF', 'LR_ON']:
            model = Mock()
            model.predict_proba.return_value = np.tile([0.95, 0.05], (4, 1))
            rows = runtime.MRIP(X_ref, [0, 0, 1, 1], X_eval, [4, 3, 2, 1], name, model, 2, 3)
            self.assertEqual([row['Defendant_ID'] for row in rows], [4, 3, 2, 1])
            self.assertEqual([row['Neighbor_Count'] for row in rows], [3, 1, 0, 3])
            np.testing.assert_allclose([row['MRIP'] for row in rows], [2 / 3, 0, np.nan, 2 / 3], equal_nan=True)
            model.predict_proba.assert_called_once()
            expected = StandardScaler().fit_transform(X_ref) if requires_scaling(name) else X_ref
            np.testing.assert_allclose(model.predict_proba.call_args.args[0], expected)

    def test_mrip_all_empty_neighborhoods_are_retained_as_nan(self):
        model = Mock()
        rows = runtime.MRIP(pd.DataFrame({'x': [0., 1.]}), [0, 1], pd.DataFrame({'x': [100., 200.]}), [8, 9], 'RF', model, 1, 1)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(np.isnan(row['MRIP']) for row in rows))
        model.predict_proba.assert_not_called()

    def test_real_shap_explainers_cover_every_defendant_and_feature(self):
        X, y = make_classification(n_samples=50, n_features=3, n_informative=3, n_redundant=0, random_state=8)
        X = pd.DataFrame(X, columns=['a', 'b', 'c'])
        ids = [19, 7, 31]
        for name in ['LR_OFF', 'LR_ON', 'RF', 'XGB_OFF', 'XGB_ON', 'LSVC_OFF', 'LSVC_ON', 'MLP']:
            with self.subTest(model=name), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                values = StandardScaler().fit_transform(X) if requires_scaling(name) else X
                model = make_reference_model(name).fit(values, y)
                targets = values[:3] if isinstance(values, np.ndarray) else values.iloc[:3]
                result = pd.DataFrame(runtime.get_shap_values(values, targets, ids, X.columns, name, model, 1))
                self.assertEqual(len(result), 9)
                np.testing.assert_array_equal(result['Defendant_ID'], np.repeat(ids, 3))
                np.testing.assert_array_equal(result['Feature'], np.tile(X.columns, 3))
                self.assertTrue(np.isfinite(result['Run_1']).all())

    def test_mismatched_or_duplicate_defendant_ids_are_rejected(self):
        X = pd.DataFrame({'x': [0., 1.]})
        for ids in ([1], [1, 1]):
            with self.assertRaises(ValueError):
                runtime.MRIP(X, [0, 1], X, ids, 'RF', Mock(), 1, 1)
            with self.assertRaises(ValueError):
                runtime.get_shap_values(X, X, ids, ['x'], 'RF', Mock(), 1)


class PopulationSummaryTests(unittest.TestCase):
    def test_beeswarm_groups_all_defendant_run_pairs_under_unique_features(self):
        raw = pd.DataFrame({
            'Defendant_ID': [9, 9, 9, 12, 12, 12],
            'Feature': ['a', 'b', 'c'] * 2,
            'Run_1': [1, 2, 3, 10, 20, 30],
            'Run_2': [3, 4, 5, 30, 40, 50],
        }).sample(frac=1, random_state=7)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(post_metrics, 'MODEL_NAMES', ['RF']), \
                patch.object(post_metrics, 'EVAL_NAMES', ['Test']), \
                patch.object(post_metrics.PostMetrics, 'get_shap_values', return_value=raw), \
                patch.object(post_metrics.shap.plots, 'beeswarm') as beeswarm, \
                patch('matplotlib.pyplot.savefig'), \
                contextlib.redirect_stdout(io.StringIO()):
            metrics = post_metrics.PostMetrics.__new__(post_metrics.PostMetrics)
            metrics.metrics_dir = tmp
            metrics.instability_type = 'Stochastic'
            metrics.no_of_folds = 1
            metrics.shap_analysis()
            explanation = beeswarm.call_args.args[0]
            self.assertEqual(explanation.values.shape, (4, 3))
            self.assertEqual(len(set(explanation.feature_names)), 3)
            for feature_index, feature in enumerate(explanation.feature_names):
                expected = raw.loc[raw['Feature'] == feature, ['Run_1', 'Run_2']].to_numpy().ravel()
                np.testing.assert_allclose(np.sort(explanation.values[:, feature_index]), np.sort(expected))
            summary_path = metrics.generate_csv_path(
                f'{tmp}/SHAP_Analysis/RF', 'RF', 'SHAP_Analysis', 'Test', fold_id=1
            )
            saved = pd.read_csv(summary_path).set_index(['Defendant_ID', 'Feature'])
            self.assertEqual(len(saved), 6)
            self.assertEqual(saved.loc[(9, 'a'), 'SHAP_Mean'], 2)
            self.assertEqual(saved.loc[(12, 'c'), 'SHAP_Mean'], 40)

    def test_report_aggregates_mrip_by_fold_and_keeps_case_figures_separate(self):
        root = Path(__file__).resolve().parents[1]
        for directory in ['Final_Manuscript', 'Final_Manuscript_Draft_1']:
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as tmp:
                spec = importlib.util.spec_from_file_location('report', root / directory / 'scripts/refresh_chapter4_results.py')
                report = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(report)
                report.SRC = Path(tmp)
                report.OUT = Path(tmp)
                mrip = pd.DataFrame({'Fold': [1, 1, 2], 'Defendant_ID': [1, 2, 3], 'Run 1': [0., 0.2, 1.], 'Run 2': [0., 0.2, 1.], 'Mean MRIP': [0., 0.2, 1.]})
                groups = pd.DataFrame({'Race': ['Max-Min Delta FPR', 'race:African-American', 'race:Caucasian'], 'Fold 1': [0., 0., 0.]})
                columns = ['Mean_Defendant_SD', 'Median_Defendant_SD', 'P97_5_Defendant_SD', 'Mean_95PI_Width', 'Mean_CII', 'Mean_Top_K_Jaccard', 'Mean_MAE', 'Mean_ROC_AUC', 'STD_ROC_AUC', 'Mean_Brier_Score', 'STD_Brier_Score', 'Mean_Accuracy', 'Mean_F1', 'Mean_Precision', 'Mean_TPR', 'Mean_FPR', 'Mean_MAPE']
                with patch.object(report, 'MODELS', ['RF']), patch.object(report, 'EXPERIMENTS', ['Dataset']), patch.object(report, 'EVALUATIONS', ['Test']), patch.object(report, 'OUT', Path(tmp)), patch.object(report, 'summary', return_value=pd.DataFrame({c: [1.] for c in columns})), patch.object(report, 'read', side_effect=lambda p: mrip if 'MRIP' in str(p) else groups):
                    summary = report.aggregate().iloc[0]
                self.assertAlmostEqual(summary['MRIP_mean'], 0.55)
                self.assertEqual(summary['MRIP_valid_folds'], 2)
                self.assertEqual(summary['MRIP_defined_runs'], 6)
                raw = pd.DataFrame({'Defendant_ID': [9] * 3 + [12] * 3, 'Feature': ['a', 'b', 'c'] * 2, 'Run_1': [1, 2, 3, 100, 200, 300], 'Run_2': [2, 3, 4, 200, 300, 400]})
                with patch.object(report, 'FAMILIES', [('lr', ['LR_ON'])]), patch.object(report, 'read', return_value=raw), patch.object(report, 'save') as save:
                    report.shap_figures()
                figure = save.call_args.args[0]
                self.assertTrue(all(np.max(collection.get_offsets()[:, 0]) < 10 for axes in figure.axes for collection in axes.collections))
                post_metrics.plt.close(figure)


if __name__ == '__main__':
    unittest.main()
