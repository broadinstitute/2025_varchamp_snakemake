import preprocess
import os
import hashlib
from pathlib import Path
import pandas as pd

inputs = config["input_dir"]
outputs = config["output_dir"]
batch = config["Metadata_Batch"]
backend_dir = os.environ.get("VARCHAMP_BACKEND_DIR") or f"{inputs}/single_cell_profiles"
_barcode_df = pd.read_csv(f"{inputs}/metadata/platemaps/{batch}/barcode_platemap.csv")
_valid_plates = set(_barcode_df["Assay_Plate_Barcode"])
plates = sorted([
    p for p in os.listdir(f"{backend_dir}/{batch}/")
    if p in _valid_plates and "widefield" not in p
])

rule parquet_convert:
    input:
        f"{backend_dir}/{batch}/{{plate}}/{{plate}}.sqlite"
    output:
        f"{outputs}/single_cell_profiles/{batch}/{{plate}}_raw.parquet"
    threads: max(1, int(workflow.cores * 0.1))
    benchmark:
        f"{outputs}/benchmarks/{batch}/parquet_convert_{{plate}}.bwa.benchmark.txt"
    run:
        preprocess.convert_parquet(*input, *output, thread=int(threads))


rule annotate:
    input:
        profile=f"{outputs}/single_cell_profiles/{batch}/{{plate}}_raw.parquet",
        barcode=f"{inputs}/metadata/platemaps/{batch}/barcode_platemap.csv",
        platemap=lambda wildcards: f"{inputs}/metadata/platemaps/{batch}/platemap/{preprocess.get_platemap(f'{inputs}/metadata/platemaps/{batch}/barcode_platemap.csv', wildcards.plate)}.txt"
    output:
        f"{outputs}/single_cell_profiles/{batch}/{{plate}}_annotated.parquet"
    params:
        # Content hashes invalidate cached annotations even when copy tools preserve old mtimes.
        metadata_sha256=lambda wildcards, input: [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [input.barcode, input.platemap]]
    benchmark:
        f"{outputs}/benchmarks/{batch}/annotate_{{plate}}.bwa.benchmark.txt"
    run:
        preprocess.annotate_with_platemap(input.profile, input.platemap, *output)


rule aggregate:
    input:
        expand(
            f"{outputs}/single_cell_profiles/{batch}/{{plate}}_annotated.parquet",
            batch=batch, 
            plate=plates)
    output:
        f"{outputs}/batch_profiles/{batch}/profiles.parquet"
    benchmark:
        f"{outputs}/benchmarks/{batch}/aggregate.bwa.benchmark.txt"
    run:
        preprocess.aggregate(input, *output)