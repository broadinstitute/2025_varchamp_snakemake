'''Download and prepare data.'''
from cytotable import convert
from parsl.config import Config
from parsl.executors import ThreadPoolExecutor
import random
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import tempfile
import threading

COLUMNS = (
    "TableNumber",
    "ImageNumber",
    "ObjectNumber",
    "Metadata_Well",
    "Metadata_Plate",
    "Parent_Cells",
    "Parent_Nuclei",
    "Cytoplasm_Parent_Cells",
    "Cytoplasm_Parent_Nuclei",
)

COMMANDS =  """
            WITH Image_Filtered AS (
                SELECT
                    Metadata_TableNumber,
                    Metadata_ImageNumber,
                    Metadata_Well,
                    Metadata_Plate
                FROM
                    read_parquet('image.parquet')
                )
            SELECT
                *
            FROM
                Image_Filtered AS image
            JOIN read_parquet('cytoplasm.parquet') AS cytoplasm ON
                cytoplasm.Metadata_TableNumber = image.Metadata_TableNumber
                AND cytoplasm.Metadata_ImageNumber = image.Metadata_ImageNumber
            JOIN read_parquet('cells.parquet') AS cells ON
                cells.Metadata_TableNumber = cytoplasm.Metadata_TableNumber
                AND cells.Metadata_ImageNumber = cytoplasm.Metadata_ImageNumber
                AND cells.Metadata_ObjectNumber = cytoplasm.Metadata_Cytoplasm_Parent_Cells
            JOIN read_parquet('nuclei.parquet') AS nuclei ON
                nuclei.Metadata_TableNumber = cytoplasm.Metadata_TableNumber
                AND nuclei.Metadata_ImageNumber = cytoplasm.Metadata_ImageNumber
                AND nuclei.Metadata_ObjectNumber = cytoplasm.Metadata_Cytoplasm_Parent_Nuclei
            """



def _stop_when_parent_exits():
    # SIGTERM/parent death bypasses the parent's finally block.
    wait([mp.parent_process().sentinel])
    os._exit(1)


def _convert_worker(input_file, output_file, cols, chunk_size, joins, thread):
    threading.Thread(target=_stop_when_parent_exits, daemon=True).start()
    hash_str = str(random.getrandbits(128))
    parsl_config = Config(
        executors=[
            ThreadPoolExecutor(
                max_threads=int(thread)
            )
        ],
        run_dir=f'./runinfo/{hash_str}'
    )
    convert(
        source_path=input_file,
        dest_path=output_file,
        identifying_columns=cols,
        dest_datatype='parquet',
        chunk_size=chunk_size,
        preset="cell-health-cellprofiler-to-cytominer-database",
        joins=joins,
        reload_parsl_config=True,
        parsl_config=parsl_config
    )


def convert_parquet(
    input_file,
    output_file,
    cols=COLUMNS,
    chunk_size=150000,
    joins=COMMANDS,
    thread=2,
):
    """Convert sqlite profiles to parquet in an isolated process to avoid Parsl singleton conflicts."""
    destination = Path(output_file)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a completed conversion; failed/cancelled jobs retain the old file.
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as temporary:
        staged = str(Path(temporary) / destination.name)
        proc = mp.get_context("spawn").Process(
            target=_convert_worker,
            args=(input_file, staged, cols, chunk_size, joins, int(thread)),
        )
        try:
            proc.start()
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"convert_parquet failed for {input_file} with exit code {proc.exitcode}")
            os.replace(staged, destination)
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join()
