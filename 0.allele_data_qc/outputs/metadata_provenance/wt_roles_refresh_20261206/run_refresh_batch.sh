#!/usr/bin/env bash
# Run through pixi run --locked; source is frozen and all outputs are isolated.
set -euo pipefail
case "${1:-}" in
  13) batch=2025_01_27_Batch_13 ;;
  14) batch=2025_01_28_Batch_14 ;;
  *) echo 'Only affected batches 13 and 14 are authorized' >&2; exit 2 ;;
esac
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
RUNROOT="$ROOT/2.snakemake_pipeline/outputs/wt_role_refresh_20261206"
cd "$RUNROOT/workspace/2.snakemake_pipeline"
STATE="$RUNROOT/batch${1}_exit.json"
test ! -e "$STATE"
export CUDA_VISIBLE_DEVICES=0,1,2
export POLARS_MAX_THREADS=8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
trap 'code=$?; printf "{\"exit_code\":%s,\"finished_utc\":\"%s\",\"requires_post_run_verification\":true}\n" "$code" "$(date -u +%FT%TZ)" > "$STATE"' EXIT
python launch_provenance.py --batch "$1" -- snakemake \
  --snakefile "inputs/snakemake_files/Snakefile_batch${1}" \
  --cores 64 --rerun-incomplete
pipeline=profiles_tcdropped_filtered_var_mad_outlier_featselect_filtcells
python launch_provenance.py --batch "$batch" -- python classification/classify_gfp_filtered_control_cmd.py \
  --input_path "outputs/batch_profiles/$batch/$pipeline.parquet" \
  --input_path_orig "outputs/batch_profiles/$batch/profiles_tcdropped_filtered_var_mad_outlier.parquet" \
  --output_base_dir "outputs/classification_analyses/$batch" \
  --pipeline_name "$pipeline" --plate_layout single_rep --cc_threshold 20
