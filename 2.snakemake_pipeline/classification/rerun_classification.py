"""Rerun standard, GFP-adjusted and GFP-control classification from existing profiles.

Use launch_provenance.py to bind committed source and hash both profile inputs.
Writes a new run directory; never overwrites historical results or recomputes profiles.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classification.classify import run_classify_workflow
from classification.analysis import calculate_class_metrics
from launch_provenance import digest_file


def rerun_classification(input_path, input_path_orig, output_dir, plate_layout, cc_threshold=20):
    batch = Path(input_path).parent.name
    if "Batch_" not in batch or not batch.split("Batch_")[-1].isdigit():
        raise ValueError("Input must be inside its named Batch_N directory")
    if plate_layout not in {"single_rep", "multi_rep"} or cc_threshold < 1:
        raise ValueError("Invalid layout or cell threshold")
    destination = Path(output_dir) / batch
    destination.mkdir(parents=True, exist_ok=False)
    def path(stem, suffix, extension):
        return str(destination / f"{stem}{suffix}.{extension}")
    run_classify_workflow(
        input_path, input_path_orig,
        path("feat_importance", "", "csv"), path("classifier_info", "", "csv"), path("predictions", "", "parquet"),
        path("feat_importance", "_gfp_adj", "csv"), path("classifier_info", "_gfp_adj", "csv"), path("predictions", "_gfp_adj", "parquet"),
        path("filtered_cells", "_gfp_adj", "parquet"), cc_threshold=cc_threshold, plate_layout=plate_layout,
        feat_output_path_control_gfp=path("feat_importance", "_control_gfp_adj", "csv"),
        info_output_path_control_gfp=path("classifier_info", "_control_gfp_adj", "csv"),
        preds_output_path_control_gfp=path("predictions", "_control_gfp_adj", "parquet"),
        filtered_cell_path_control=path("filtered_cells", "_control_gfp_adj", "parquet"),
    )
    counts = {}
    for suffix in ["", "_gfp_adj", "_control_gfp_adj"]:
        metrics = calculate_class_metrics(path("classifier_info", suffix, "csv"), path("predictions", suffix, "parquet"), path("metrics", suffix, "csv"))
        if not metrics.height or not metrics["AUROC"].is_finite().all():
            raise ValueError(f"Missing or nonfinite metrics: {suffix}")
        counts[suffix or "standard"] = metrics.height
    (destination / "classification_summary.json").write_text(json.dumps({
        "batch": batch, "plate_layout": plate_layout, "cc_threshold": cc_threshold,
        "metric_rows": counts, "input_policy": "Reuse hash-pinned profiles; no new preprocessing lineage is claimed",
        "artifacts": {p.name: digest_file(p) for p in sorted(destination.iterdir()) if p.is_file()},
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--input_path_orig", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--plate_layout", required=True, choices=["single_rep", "multi_rep"])
    parser.add_argument("--cc_threshold", type=int, default=20)
    rerun_classification(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
