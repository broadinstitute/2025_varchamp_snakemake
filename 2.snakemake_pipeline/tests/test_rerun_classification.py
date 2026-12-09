"""Check classification-only wiring using the real shared metric calculation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classification.rerun_classification import rerun_classification


class RerunTests(unittest.TestCase):
    def test_all_three_outputs_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "inputs/test_Batch_13/final.parquet"
            original = final.with_name("full.parquet")
            def workflow(*args, **kwargs):
                self.assertEqual(args[:2], (str(final), str(original)))
                self.assertEqual(kwargs["plate_layout"], "single_rep")
                pairs = [(args[3], args[4]), (args[6], args[7]),
                         (kwargs["info_output_path_control_gfp"], kwargs["preds_output_path_control_gfp"])]
                for info_path, pred_path in pairs:
                    pd.DataFrame([{
                        "Classifier_ID": "P_A_B", "Plate": "P", "Metadata_Feature_Type": "GFP",
                        "Metadata_Control": False, "allele_0": "G_Ala1Val", "allele_1": "G",
                        "well_0": "A", "well_1": "B", "trainsize_0": 20, "trainsize_1": 20,
                        "testsize_0": 2, "testsize_1": 2,
                    }]).to_csv(info_path, index=False)
                    pd.DataFrame({"Classifier_ID": ["P_A_B"] * 4, "Metadata_Feature_Type": ["GFP"] * 4,
                                  "Label": [0, 0, 1, 1], "Prediction": [.1, .2, .8, .9]}).to_parquet(pred_path)
            with patch("classification.rerun_classification.run_classify_workflow", side_effect=workflow):
                rerun_classification(str(final), str(original), root / "output", "single_rep")
            output = root / "output/test_Batch_13"
            for suffix in ["", "_gfp_adj", "_control_gfp_adj"]:
                self.assertEqual(pd.read_csv(output / f"metrics{suffix}.csv").AUROC.tolist(), [1.0])
            self.assertTrue((output / "classification_summary.json").exists())
            with self.assertRaises(FileExistsError):
                rerun_classification(str(final), str(original), root / "output", "single_rep")


if __name__ == "__main__":
    unittest.main()
