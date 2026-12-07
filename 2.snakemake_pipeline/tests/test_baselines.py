"""Synthetic baseline integration checks; no production data or GPU required."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classification import classify_helper_func as helper
from classification.classify_baselines import KEY, SITE, load_baselines, run_baselines
from classification.classify_single_rep_per_plate import stratify_by_plate
from classification.classify_multi_rep_per_plate import stratify_by_well_pair_exp


def fixture(multi=False):
    rows = []
    wells = [(f"C{i}", "CTRL", "CTRL", "NC") for i in range(4)]
    wells += [(f"A{i}", "G", "G", "disease_wt") for i in range(4 if multi else 1)]
    wells += [(f"B{i}", "G_Ala1Val", "G", "allele") for i in range(4 if multi else 1)]
    for plate in ["P1", "P2", "P3", "P4"]:
        for j, (well, allele, gene, role) in enumerate(wells):
            for cell in range(24):
                rows.append({
                    "Metadata_Plate": plate, "Metadata_Well": well, "Metadata_well_position": well,
                    "Metadata_ImageNumber": j * 10 + cell % 3, "Metadata_ObjectNumber": cell,
                    "Metadata_plate_map_name": "map", "Metadata_gene_allele": allele,
                    "Metadata_symbol": gene, "Metadata_node_type": role,
                    "Metadata_orf_id_wt": "obsolete",
                    "Cells_AreaShape_Area": 999.,
                    **{column: float(cell + k + (role == "allele") * 20)
                       for k, column in enumerate(helper.INTENSITY_COLUMNS.values())},
                })
    return pd.DataFrame(rows)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        batch = self.root / "2025_01_27_Batch_13"
        batch.mkdir()
        self.final = batch / "final.parquet"
        self.full = batch / "full.parquet"

    def save(self, frame):
        frame.to_parquet(self.full, index=False)
        frame.drop(columns=list(helper.INTENSITY_COLUMNS.values())).to_parquet(self.final, index=False)

    def test_rescue_and_exact_feature_sets(self):
        original = fixture()
        self.save(original)
        original.iloc[::-1].to_parquet(self.full, index=False)
        result, rescued = load_baselines(self.final, self.full)
        self.assertEqual(rescued, list(helper.INTENSITY_COLUMNS.values()))
        pd.testing.assert_frame_equal(result[KEY], original[KEY])
        np.testing.assert_array_equal(result[rescued], original[rescued])
        self.assertTrue(result.Cells_Count_PerSite.eq(8).all())
        self.assertNotIn("Metadata_orf_id_wt", result)
        for feature, columns in helper.BASELINE_FEATURES.items():
            selected = helper.get_classifier_features(result, feature)
            self.assertEqual([c for c in selected if not c.startswith("Metadata_")], columns)
        self.assertEqual(len(helper.BASELINE_FEATURES), 7)
        self.assertNotIn(helper.INTENSITY_COLUMNS["GFP"], helper.BASELINE_FEATURES["Intensity_Morph"])
        self.assertEqual(len(helper.BASELINE_FEATURES["Intensity_ALL"]), 4)

    def test_present_intensities_do_not_read_or_replace_from_full(self):
        frame = fixture()
        frame.to_parquet(self.final, index=False)
        result, rescued = load_baselines(self.final, self.root / "nonexistent.parquet")
        self.assertEqual(rescued, [])
        np.testing.assert_array_equal(result[list(helper.INTENSITY_COLUMNS.values())], frame[list(helper.INTENSITY_COLUMNS.values())])

    def test_missing_duplicate_and_nonfinite_fail_closed(self):
        frame = fixture()
        for broken in [pd.concat([frame, frame.iloc[[0]]]), frame.iloc[1:],
                       frame.assign(Cells_Intensity_MeanIntensity_GFP=np.nan)]:
            with self.subTest(rows=len(broken)):
                self.save(frame)
                broken.to_parquet(self.full, index=False)
                with self.assertRaises(ValueError):
                    load_baselines(self.final, self.full)
        self.save(pd.concat([frame, frame.iloc[[0]]]))
        with self.assertRaisesRegex(ValueError, "duplicate final"):
            load_baselines(self.final, self.full)

    def test_count_sites_cannot_span_wells(self):
        frame = fixture()
        frame["Metadata_ImageNumber"] = 1
        frame["Metadata_ObjectNumber"] = np.arange(len(frame))
        self.save(frame)
        with self.assertRaisesRegex(ValueError, "site spans"):
            load_baselines(self.final, self.full)

    def test_splits_do_not_share_count_sites(self):
        frame = fixture(multi=True)
        pairs = [(f"A{i}", f"B{i}") for i in range(4)]
        for train, test in [stratify_by_plate(frame, "P1"), stratify_by_well_pair_exp(frame, pairs)]:
            self.assertFalse(set(map(tuple, train[SITE].values)) & set(map(tuple, test[SITE].values)))

    def test_existing_nonbaseline_selection_unchanged(self):
        frame = fixture()
        self.assertEqual(helper.get_classifier_features(frame, "GFP").filter(regex="^Cells_").columns.tolist(),
                         [helper.INTENSITY_COLUMNS["GFP"]])

    def test_both_layouts_real_cpu_xgboost_and_metrics(self):
        for multi in [False, True]:
            with self.subTest(multi=multi), patch.object(helper, "get_available_gpu", return_value=None):
                self.save(fixture(multi))
                root = self.root / str(multi)
                metrics = run_baselines(self.final, self.full, root, "multi_rep" if multi else "single_rep")
                self.assertEqual(set(metrics.Metadata_Feature_Type), set(helper.BASELINE_FEATURES))
                self.assertEqual(set(metrics.Metadata_Control), {True, False})
                self.assertTrue(np.isfinite(metrics.AUROC).all())
                summary = pd.read_csv(root / self.final.parent.name / "auroc_baselines.csv")
                self.assertEqual(set(summary.filter(regex="^AUROC_").columns),
                                 {f"AUROC_Mean_{f}" for f in helper.BASELINE_FEATURES})
                with self.assertRaises(FileExistsError):
                    run_baselines(self.final, self.full, root, "single_rep")

    def test_comparison_failure_cannot_silently_remove_an_entire_gene(self):
        import classification.classify_single_rep_per_plate as single
        import classification.classify_multi_rep_per_plate as multi_module
        for is_multi in [False, True]:
            frame = fixture(is_multi)
            extra = frame.loc[frame.Metadata_symbol.eq("G")].copy()
            extra["Metadata_symbol"] = "H"
            extra["Metadata_gene_allele"] = extra.Metadata_gene_allele.str.replace("G", "H", regex=False)
            for column in ["Metadata_Well", "Metadata_well_position"]:
                extra[column] = "H" + extra[column]
            extra["Metadata_ImageNumber"] += 1000
            self.save(pd.concat([frame, extra], ignore_index=True))
            module = multi_module if is_multi else single
            def injected(train, test, log):
                if train.Metadata_symbol.eq("H").any():
                    raise RuntimeError("injected comparison failure")
                return helper.classifier(train, test, log)
            destination = self.root / f"failed-{is_multi}"
            with patch.object(helper, "get_available_gpu", return_value=None), \
                 patch.object(module, "classifier", side_effect=injected), \
                 self.assertRaisesRegex(RuntimeError, "injected comparison failure"):
                run_baselines(self.final, self.full, destination, "multi_rep" if is_multi else "single_rep")
            self.assertFalse((destination / self.final.parent.name / "baseline_summary.json").exists())

    def test_support_policy_requires_both_classes_and_preserves_imbalance_bounds(self):
        both = pd.DataFrame({"Label": [0, 1]})
        self.assertIsNone(helper.baseline_fold_issue(both, both))
        self.assertEqual(helper.baseline_fold_issue(both.iloc[:1], both), "missing_training_class")
        self.assertEqual(helper.baseline_fold_issue(both, both.iloc[:1]), "missing_test_class")
        self.assertIsNone(helper.baseline_fold_issue(pd.DataFrame({"Label": [0] * 100 + [1]}), both))
        self.assertEqual(helper.baseline_fold_issue(pd.DataFrame({"Label": [0] * 101 + [1]}), both), "extreme_training_imbalance")
        with self.assertRaisesRegex(ValueError, "Nonbinary"):
            helper.baseline_fold_issue(pd.DataFrame({"Label": [2, 1]}), both)

    def test_expected_unsupported_folds_are_reported_in_both_layouts(self):
        for multi in [False, True]:
            frame = fixture(multi)
            if multi:
                frame = frame.loc[frame.Metadata_Plate.eq("P1")].copy()
            extra = frame.loc[frame.Metadata_symbol.eq("G")].copy()
            extra["Metadata_symbol"] = "H"
            extra["Metadata_gene_allele"] = extra.Metadata_gene_allele.str.replace("G", "H", regex=False)
            for column in ["Metadata_Well", "Metadata_well_position"]:
                extra[column] = "H" + extra[column]
            extra["Metadata_ImageNumber"] += 1000
            if multi:
                wt = pd.concat([extra.loc[extra.Metadata_node_type.eq("disease_wt")]] * 101, ignore_index=True)
                wt["Metadata_ObjectNumber"] = np.arange(len(wt))
                extra = pd.concat([wt, extra.loc[extra.Metadata_node_type.eq("allele")]], ignore_index=True)
                reason = "extreme_training_imbalance"
            else:
                extra = extra.loc[extra.Metadata_node_type.ne("allele") | extra.Metadata_Plate.eq("P1")]
                reason = "missing_training_class"
            self.save(pd.concat([frame, extra], ignore_index=True))
            root = self.root / f"unsupported-{multi}"
            with patch.object(helper, "get_available_gpu", return_value=None):
                metrics = run_baselines(self.final, self.full, root, "multi_rep" if multi else "single_rep")
            folds = pd.read_csv(root / self.final.parent.name / "fold_eligibility.csv")
            unsupported = folds.loc[folds.status.eq("unsupported")]
            self.assertEqual(set(unsupported.reason), {reason})
            self.assertEqual(set(unsupported.Metadata_Feature_Type), set(helper.BASELINE_FEATURES))
            self.assertEqual(len(folds.loc[folds.status.eq("completed")]), len(metrics))
            self.assertFalse(metrics.loc[~metrics.Metadata_Control].allele_0.str.startswith("H_").any())

    def test_splitter_layout_exclusions_are_explicit(self):
        for layout in ["missing_plate", "three_wells", "eight_wells"]:
            multi = layout != "missing_plate"
            frame = fixture(multi)
            if multi:
                ctrl = frame.Metadata_symbol.eq("CTRL")
                if layout == "three_wells":
                    frame = frame.loc[~(ctrl & frame.Metadata_well_position.eq("C3"))]
                else:
                    extra = frame.loc[ctrl].copy()
                    for column in ["Metadata_Well", "Metadata_well_position"]:
                        extra[column] += "extra"
                    extra["Metadata_ImageNumber"] += 2000
                    frame = pd.concat([frame, extra], ignore_index=True)
                reason = "unsupported_control_well_count"
            else:
                extra = frame.loc[frame.Metadata_symbol.eq("G")].copy()
                extra["Metadata_symbol"] = "H"
                extra["Metadata_gene_allele"] = extra.Metadata_gene_allele.str.replace("G", "H", regex=False)
                for column in ["Metadata_Well", "Metadata_well_position"]:
                    extra[column] = "H" + extra[column]
                    extra.loc[extra.Metadata_Plate.isin(["P3", "P4"]), column] += "other"
                extra["Metadata_ImageNumber"] += 1000
                frame = pd.concat([frame, extra], ignore_index=True)
                reason = "missing_test_plate"
            self.save(frame)
            root = self.root / layout
            with patch.object(helper, "get_available_gpu", return_value=None):
                run_baselines(self.final, self.full, root, "multi_rep" if multi else "single_rep")
            folds = pd.read_csv(root / self.final.parent.name / "fold_eligibility.csv")
            self.assertIn(reason, set(folds.reason.dropna()))

    def test_shuffle_uses_shuffled_labels(self):
        frame = fixture().loc[lambda x: x.Metadata_symbol.eq("G")].copy()
        frame["Label"] = frame.Metadata_node_type.eq("disease_wt").astype(int)
        with patch.object(helper, "get_available_gpu", return_value=None), \
             patch.object(helper.np.random, "permutation", side_effect=lambda a: a[::-1]), \
             patch.object(helper.xgb, "XGBClassifier") as model:
            model.return_value.predict_proba.return_value = np.tile([0.5, 0.5], (len(frame), 1))
            model.return_value.feature_importances_ = np.zeros(5)
            helper.classifier(frame, frame, io.StringIO(), shuffle=True)
            np.testing.assert_array_equal(model.return_value.fit.call_args.args[1], frame.Label.values[::-1])


if __name__ == "__main__":
    unittest.main()
