import sys
import os
import itertools
import json
import numpy as np
import pandas as pd
import cupy as cp
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
sys.path.append("..")
from utils import find_feat_cols, find_meta_cols

# Constants
FEAT_TYPE_SET = ["GFP", "DNA", "AGP", "Mito", "Morph"] ##, "DNA", "AGP", "Mito", "Morph", temporarily disable other channels
INTENSITY_COLUMNS = {c: f"Cells_Intensity_MeanIntensity_{c}" for c in ["GFP", "DNA", "AGP", "Mito"]}
BASELINE_FEATURES = {
    "CellCount": ["Cells_Count_PerSite"],
    **{f"Intensity_{c}": [column] for c, column in INTENSITY_COLUMNS.items()},
    "Intensity_Morph": [INTENSITY_COLUMNS[c] for c in ["DNA", "AGP", "Mito"]],
    "Intensity_ALL": list(INTENSITY_COLUMNS.values()),
}
_GPU_CYCLE = itertools.count()

# GPU Management
def get_available_gpu():
    """Get a GPU device ID bounded to at most 3 of 4 GPUs via round-robin."""
    try:
        num_gpus = min(3, cp.cuda.runtime.getDeviceCount())
        if num_gpus <= 0:
            return None
        return next(_GPU_CYCLE) % num_gpus
    except Exception:
        return None


"""
    Util functions for annotations
"""
def control_type_helper(col_annot: str):
    """ helper func for annotating column "Metadata_control" """
    ## Only TC, NC, PC are used for constructing the null distribution because of multiple duplicates 
    if col_annot in ["TC", "NC", "PC"]:
        return True
    ## else labeled as not controls
    elif col_annot in ["disease_wt", "allele", "cPC", "cNC"]:
        return False
    else:
        return None


def add_control_annot(dframe):
    """annotating column "Metadata_control" """
    if "Metadata_control" not in dframe.columns:
        dframe["Metadata_control"] = dframe["Metadata_node_type"].apply(
            lambda x: control_type_helper(x)
        )
    return dframe


"""
    QC functions for filter out imaging wells with low cell counts
"""
def drop_low_cc_wells(dframe, cc_thresh, log_file):
    # Drop wells with cell counts lower than the threshold
    dframe["Metadata_Cell_ID"] = dframe.index
    cell_count = (
        dframe.groupby(["Metadata_Plate", "Metadata_Well"])["Metadata_Cell_ID"]
        .count()
        .reset_index(name="Metadata_Cell_Count")
    )
    ## get the cell counts per well per plate
    dframe = dframe.merge(
        cell_count,
        on=["Metadata_Plate", "Metadata_Well"],
    )
    dframe_dropped = (
        dframe[dframe["Metadata_Cell_Count"] < cc_thresh]
    )
    ## keep track of the alleles in a log file
    log_file.write(f"Number of wells dropped due to cell counts < {cc_thresh}: {len((dframe_dropped['Metadata_Plate']+dframe_dropped['Metadata_Well']+dframe_dropped['Metadata_gene_allele']).unique())}\n")
    dframe_dropped = dframe_dropped.drop_duplicates(subset=["Metadata_Plate", "Metadata_Well"])
    if (dframe_dropped.shape[0] > 0):
        for idx in dframe_dropped.index:
            log_file.write(f"{dframe_dropped.loc[idx, 'Metadata_Plate']}, {dframe_dropped.loc[idx, 'Metadata_Well']}:{dframe_dropped.loc[idx, 'Metadata_gene_allele']}\n")
            # print(f"{dframe_dropped.loc[idx, 'Metadata_Plate']}, {dframe_dropped.loc[idx, 'Metadata_Well']}:{dframe_dropped.loc[idx, 'Metadata_gene_allele']}\n")
    ## keep only the wells with cc >= cc_thresh
    dframe = (
        dframe[dframe["Metadata_Cell_Count"] >= cc_thresh]
        .drop(columns=["Metadata_Cell_Count"])
        .reset_index(drop=True)
    )
    return dframe


def get_classifier_features(dframe: pd.DataFrame, feat_type: str):
    """Helper function to get dframe containing protein or non-protein features"""
    if feat_type in BASELINE_FEATURES:
        # Exact allowlists keep rescued intensities out of the standard feature sets.
        return dframe[find_meta_cols(dframe) + BASELINE_FEATURES[feat_type]].copy()
    assert feat_type in FEAT_TYPE_SET, f"ONLY features in {FEAT_TYPE_SET} are allowed"
    feat_col = find_feat_cols(dframe)
    meta_col = find_meta_cols(dframe)

    if feat_type == "GFP":
        feat_col = [
            i
            for i in feat_col
            if (feat_type.lower() in i.lower())
            and ("Brightfield" not in i) ## excluding Brightfield features
        ]
    elif feat_type == "Morph":
        feat_col = [
            i
            for i in feat_col
            if ("GFP" not in i) and ("Brightfield" not in i) and ("TxControl" not in i)
        ]
    else:
        feat_col = [
            i
            for i in feat_col
            if (feat_type.lower() in i.lower())
            and ("Brightfield" not in i) and ("GFP" not in i) and ("TxControl" not in i) ## excluding Brightfield features and GFP features for other channel
        ]

    dframe = pd.concat([dframe[meta_col], dframe[feat_col]], axis=1)
    return dframe


def baseline_fold_issue(train, test, target="Label"):
    """The existing training support policy, plus requiring both held-out classes."""
    for frame, label in [(train, "training"), (test, "test")]:
        if not frame[target].isin([0, 1]).all():
            raise ValueError("Nonbinary classifier labels")
        if any(not frame[target].eq(value).any() for value in [0, 1]):
            return f"missing_{label}_class"
    ratio = train[target].eq(0).sum() / train[target].eq(1).sum()
    if ratio > 100 or ratio < 0.01:
        return "extreme_training_imbalance"
    return None


def record_baseline_fold(result, log, feature, comparison, control):
    """Record every attempted strict-mode fold, including expected support exclusions."""
    fold, values = next(iter(result.items()))
    issue = values[3] if len(values) == 4 else None
    if issue is None and (values[1] is None or values[2] is None):
        raise RuntimeError("Supported fold returned no classifier or predictions")
    log.write("BASELINE_FOLD " + json.dumps({
        "Metadata_Feature_Type": feature, "comparison": comparison, "fold": str(fold),
        "Metadata_Control": control, "status": "unsupported" if issue else "completed",
        "reason": issue, "Classifier_ID": None if issue else str(values[1].Classifier_ID.iloc[0]),
    }) + "\n")
    return issue is None


"""
    Implementation of XGBoost Classifiers
"""
def classifier_gpu(df_train, df_test, log_file, target="Label", shuffle=False):
    """
    This function train and test a classifier on the single-cell profiles from ref. and var. alleles.
    """

    feat_col = find_feat_cols(df_train)
    feat_col.remove(target)

    # Get available GPU device
    gpu_id = get_available_gpu()
    use_gpu = gpu_id is not None

    num_pos = df_train[df_train[target] == 1].shape[0]
    num_neg = df_train[df_train[target] == 0].shape[0]

    unique_plates = ",".join(sorted(df_train['Metadata_Plate'].unique()))
    gene_symbols = ",".join(sorted(df_train['Metadata_symbol'].unique()))
    wells = ",".join(sorted(df_train['Metadata_well_position'].unique()))

    if (num_pos == 0) or (num_neg == 0):
        log_file.write(f"Missing positive/negative labels for {gene_symbols} in wells: {wells} from plates {unique_plates}\n")
        log_file.write(f"Size of pos: {num_pos}, Size of neg: {num_neg}\n")
        print(f"Size of pos: {num_pos}, Size of neg: {num_neg}")
        feat_importances = pd.Series(np.nan, index=df_train[feat_col].columns)
        return feat_importances, None, None

    scale_pos_weight = num_neg / num_pos

    if (scale_pos_weight > 100) or (scale_pos_weight < 0.01):
        log_file.write(f"Extreme class imbalance for {gene_symbols} in wells: {wells} from plates {unique_plates}\n")
        log_file.write(f"Scale_pos_weight: {scale_pos_weight}, Size of pos: {num_pos}, Size of neg: {num_neg}\n")
        print(
            f"Scale_pos_weight: {scale_pos_weight}, Size of pos: {num_pos}, Size of neg: {num_neg}"
        )
        feat_importances = pd.Series(np.nan, index=df_train[feat_col].columns)
        return feat_importances, None, None

    # Prepare data and run XGBoost on GPU (inside device context so fit & predict match ordinal)
    x_train_np = df_train[feat_col].to_numpy()
    x_test_np = df_test[feat_col].to_numpy()
    y_train_np = df_train[target].values
    y_test_np = df_test[target].values
    if shuffle:
        y_train_np = np.random.permutation(y_train_np.copy())

    if use_gpu:
        try:
            with cp.cuda.Device(gpu_id):
                x_train = cp.asarray(x_train_np)
                x_test = cp.asarray(x_test_np)
                y_train = cp.asarray(y_train_np)
                xgb_params = {
                    "objective": "binary:logistic",
                    "n_estimators": 150,
                    "tree_method": "hist",
                    "device": f"cuda:{gpu_id}",
                    "n_jobs": 2,
                    "learning_rate": 0.05,
                    "scale_pos_weight": scale_pos_weight,
                }
                model = xgb.XGBClassifier(**xgb_params)
                model.fit(x_train, y_train, verbose=False)
                pred_score = model.predict_proba(x_test)[:, 1]
                if hasattr(pred_score, "get"):
                    pred_score = pred_score.get()
        except Exception as e:
            log_file.write(f"GPU training failed on cuda:{gpu_id}: {e}, falling back to CPU\n")
            use_gpu = False

    if not use_gpu:
        xgb_params = {
            "objective": "binary:logistic",
            "n_estimators": 150,
            "tree_method": "hist",
            "learning_rate": 0.05,
            "scale_pos_weight": scale_pos_weight,
            "n_jobs": 2,
        }
        model = xgb.XGBClassifier(**xgb_params)
        model.fit(x_train_np, y_train_np, verbose=False)
        pred_score = model.predict_proba(x_test_np)[:, 1]

    y_train_cpu = y_train_np
    y_test_cpu = y_test_np

    # Return classifier info
    info_0 = df_test[df_test["Label"] == 0].iloc[0]
    info_1 = df_test[df_test["Label"] == 1].iloc[0]
    class_ID = (
        info_0["Metadata_Plate"]
        + "_"
        + info_0["Metadata_well_position"]
        + "_"
        + info_1["Metadata_well_position"]
    )

    classifier_df = pd.DataFrame({
        "Classifier_ID": [class_ID],
        "Plate": [info_0["Metadata_Plate"]],
        "trainsize_0": [sum(y_train_cpu == 0)],
        "testsize_0": [sum(y_test_cpu == 0)],
        "well_0": [info_0["Metadata_well_position"]],
        "allele_0": [info_0["Metadata_gene_allele"]],
        "trainsize_1": [sum(y_train_cpu == 1)],
        "testsize_1": [sum(y_test_cpu == 1)],
        "well_1": [info_1["Metadata_well_position"]],
        "allele_1": [info_1["Metadata_gene_allele"]],
    })

    # Store feature importance
    feat_importances = pd.Series(
        model.feature_importances_, index=df_train[feat_col].columns
    )

    # Return cell-level predictions
    cellID = df_test.apply(
        lambda row: f"{row['Metadata_Plate']}_{row['Metadata_well_position']}_{row['Metadata_ImageNumber']}_{row['Metadata_ObjectNumber']}",
        axis=1,
    ).to_list()

    pred_df = pd.DataFrame({
        "Classifier_ID": class_ID,
        "CellID": cellID,
        "Label": y_test_cpu,
        "Prediction": pred_score,
    })

    return feat_importances, classifier_df, pred_df


def classifier(df_train, df_test, log_file, target="Label", shuffle=False):
    """Run GPU-accelerated XGBoost classifier (bounded to <=3 GPUs) with automatic CPU fallback."""
    return classifier_gpu(df_train, df_test, log_file, target=target, shuffle=shuffle)