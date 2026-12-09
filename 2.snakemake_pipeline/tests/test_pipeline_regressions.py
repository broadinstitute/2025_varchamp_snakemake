"""Regression tests for standard fold coverage, deterministic feature selection, and metadata guards."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

PIPELINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_DIR))

from classification import classify_helper_func as helper
from classification import classify_single_rep_per_plate as single
from metadata_columns import DEPRECATED_METADATA_COLUMNS
from preprocess.annotate import annotate_with_platemap
from preprocess.normalize import select_variant_features_polars
import utils


class _DummyParquetWriter:
    def __init__(self):
        self.tables = []

    def write_table(self, table):
        self.tables.append(table)


def _mock_classifier(train, test, log_file, target="Label", shuffle=False):
    feat_cols = [c for c in utils.find_feat_cols(train) if c != target]
    info_0 = test[test["Label"] == 0].iloc[0]
    info_1 = test[test["Label"] == 1].iloc[0]
    class_id = f"{info_0['Metadata_Plate']}_{info_0['Metadata_well_position']}_{info_1['Metadata_well_position']}"
    classifier_df = pd.DataFrame({
        "Classifier_ID": [class_id],
        "Plate": [info_0["Metadata_Plate"]],
        "trainsize_0": [int((train[target] == 0).sum())],
        "testsize_0": [int((test[target] == 0).sum())],
        "well_0": [info_0["Metadata_well_position"]],
        "trainsize_1": [int((train[target] == 1).sum())],
        "testsize_1": [int((test[target] == 1).sum())],
        "well_1": [info_1["Metadata_well_position"]],
        "training_imbalance": [1.0],
        "AUROC": [0.75],
    })
    preds = pd.DataFrame({
        "Classifier_ID": [class_id] * len(test),
        "Label": test[target].values,
        "Prediction": np.full(len(test), 0.5),
    })
    return pd.Series(np.ones(len(feat_cols)), index=feat_cols), classifier_df, preds


def _single_rep_multi_platemap_df():
    rows = []
    # Two platemaps (P1 and P2), 4 plates each, both holding SHOC2 WT and SHOC2_Thr126Ile.
    layout = [
        ("map1", ["P1_T1", "P1_T2", "P1_T3", "P1_T4"], "B23", "B21"),
        ("map2", ["P2_T1", "P2_T2", "P2_T3", "P2_T4"], "K02", "G04"),
    ]
    for pmap, plates, ref_well, var_well in layout:
        for plate in plates:
            for well, allele, role in [(ref_well, "SHOC2", "disease_wt"), (var_well, "SHOC2_Thr126Ile", "allele")]:
                for cell in range(10):
                    rows.append({
                        "Metadata_Plate": plate,
                        "Metadata_Well": well,
                        "Metadata_well_position": well,
                        "Metadata_plate_map_name": pmap,
                        "Metadata_symbol": "SHOC2",
                        "Metadata_gene_allele": allele,
                        "Metadata_node_type": role,
                        "Cells_Intensity_MeanIntensity_GFP": float(cell + (role == "allele") * 5),
                    })
    return pd.DataFrame(rows)


class PipelineRegressionTests(unittest.TestCase):
    def test_nonstrict_multi_platemap_retains_all_same_platemap_folds(self):
        df = _single_rep_multi_platemap_df()
        writer = _DummyParquetWriter()
        log = io.StringIO()
        with patch.object(single, "classifier", side_effect=_mock_classifier):
            df_feat, df_res = single.experimental_runner(df, writer, log, "GFP", strict=False)

        # Cross-platemap pairs (B23/G04 and K02/B21) must skip cleanly without aborting same-platemap pairs.
        self.assertEqual(len(df_res), 8)
        self.assertEqual(set(df_res["Plate"]), {f"P{m}_T{t}" for m in (1, 2) for t in (1, 2, 3, 4)})
        self.assertEqual(len(df_feat), 8)
        self.assertEqual(len(writer.tables), 2)
        self.assertIn("missing_test_plate", log.getvalue())

    def test_nonstrict_missing_test_class_keeps_supported_folds(self):
        rows = []
        for plate in ["T1", "T2", "T3", "T4"]:
            for cell in range(10):
                rows.append({
                    "Metadata_Plate": plate,
                    "Metadata_Well": "H09",
                    "Metadata_well_position": "H09",
                    "Metadata_plate_map_name": "B15_map",
                    "Metadata_symbol": "SMAD3",
                    "Metadata_gene_allele": "SMAD3",
                    "Metadata_node_type": "disease_wt",
                    "Cells_Intensity_MeanIntensity_GFP": float(cell),
                })
                # Second replicate well F15 exists on all 4 plates so plate_list includes T4.
                rows.append({
                    "Metadata_Plate": plate,
                    "Metadata_Well": "F15",
                    "Metadata_well_position": "F15",
                    "Metadata_plate_map_name": "B15_map",
                    "Metadata_symbol": "SMAD3",
                    "Metadata_gene_allele": "SMAD3_Glu239Lys",
                    "Metadata_node_type": "allele",
                    "Cells_Intensity_MeanIntensity_GFP": float(cell + 10),
                })
                if plate != "T4":
                    rows.append({
                        "Metadata_Plate": plate,
                        "Metadata_Well": "J19",
                        "Metadata_well_position": "J19",
                        "Metadata_plate_map_name": "B15_map",
                        "Metadata_symbol": "SMAD3",
                        "Metadata_gene_allele": "SMAD3_Glu239Lys",
                        "Metadata_node_type": "allele",
                        "Cells_Intensity_MeanIntensity_GFP": float(cell + 10),
                    })
        df = pd.DataFrame(rows)
        writer = _DummyParquetWriter()
        log = io.StringIO()
        with patch.object(single, "classifier", side_effect=_mock_classifier):
            df_feat, df_res = single.experimental_runner(df, writer, log, "GFP", strict=False)

        # F15 contributes 4 folds (T1..T4) and J19 contributes 3 supported folds (T1..T3) instead of dropping J19.
        self.assertEqual(len(df_res), 7)
        self.assertEqual(sorted(df_res[df_res["well_0"] == "J19"]["Plate"].tolist()), ["T1", "T2", "T3"])
        self.assertEqual(len(df_feat), 7)
        self.assertEqual(len(writer.tables), 2)
        self.assertIn("missing_test_class", log.getvalue())

    def test_select_variant_features_polars_intersects_all_plates_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_path = root / "filtered.parquet"
            stats_path = root / "plate_stats.parquet"
            out_path = root / "var.parquet"

            pl.DataFrame({
                "Metadata_Plate": ["P1", "P2"],
                "f_b": [1.0, 2.0],
                "f_a": [3.0, 4.0],
                "f_only0": [5.0, 6.0],
                "f_only1": [7.0, 8.0],
            }).write_parquet(profile_path)

            pl.DataFrame({
                "Metadata_Plate": ["P1", "P1", "P1", "P2", "P2", "P2"],
                "feature": ["f_b", "f_a", "f_only0", "f_a", "f_b", "f_only1"],
                "mad": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "abs_coef_var": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            }).write_parquet(stats_path)

            select_variant_features_polars(str(profile_path), str(stats_path), str(out_path))
            result = pl.read_parquet(out_path)
            self.assertEqual(result.columns, ["Metadata_Plate", "f_a", "f_b"])

    def test_deprecated_columns_dropped_by_annotate_and_utils(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_path = root / "raw.parquet"
            pm_path = root / "pm.txt"
            out_path = root / "annotated.parquet"

            raw_data = {"Metadata_Well": ["A01"], "Cells_Intensity_MeanIntensity_GFP": [1.5]}
            for col in DEPRECATED_METADATA_COLUMNS:
                raw_data[col] = ["legacy"]
                raw_data[f"Metadata_{col}"] = ["legacy_meta"]
            pd.DataFrame(raw_data).to_parquet(raw_path, index=False)

            pm_data = {
                "well_position": ["A01"],
                "gene_allele": ["G_Ala1Val"],
                "symbol": ["G"],
                "node_type": ["allele"],
            }
            for col in DEPRECATED_METADATA_COLUMNS:
                pm_data[col] = ["legacy_pm"]
            pd.DataFrame(pm_data).to_csv(pm_path, sep="\t", index=False)

            annotate_with_platemap(str(raw_path), str(pm_path), str(out_path))
            annotated = pd.read_parquet(out_path)
            for col in DEPRECATED_METADATA_COLUMNS:
                self.assertNotIn(col, annotated.columns)
                self.assertNotIn(f"Metadata_{col}", annotated.columns)

            self.assertEqual(utils.find_feat_cols(pd.DataFrame(raw_data)), ["Cells_Intensity_MeanIntensity_GFP"])
            self.assertEqual(utils.find_meta_cols(pd.DataFrame(raw_data)), ["Metadata_Well"])


if __name__ == "__main__":
    unittest.main()
