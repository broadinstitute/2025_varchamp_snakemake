"""Filter cells and wells"""
import polars as pl
from metadata_columns import deprecated_columns


def filter_cells(
    input_path: str,
    output_path: str,
    TC: list,
    NC: list,
    PC: list,
    cPC: list,
    profiles_path: str | None = None,
) -> None:
    # filter cells based on nuclear:cellular area
    profiles_path = profiles_path or input_path.replace(
        "profiles_tcdropped_filtered_var_mad_outlier_featselect", "profiles"
    )

    cell_IDs = (
        pl.scan_parquet(profiles_path)
        .select([
            "Metadata_well_position",
            "Metadata_Plate",
            "Metadata_ImageNumber",
            "Metadata_ObjectNumber",
            "Nuclei_AreaShape_Area",
            "Cells_AreaShape_Area",
        ])
        .with_columns(
            (pl.col("Nuclei_AreaShape_Area") / pl.col("Cells_AreaShape_Area")).alias(
                "Nucleus_Cell_Area"
            ),
            pl.concat_str(
                [
                    "Metadata_Plate",
                    "Metadata_well_position",
                    "Metadata_ImageNumber",
                    "Metadata_ObjectNumber",
                ],
                separator="_",
            ).alias("Metadata_CellID"),
        )
        .filter(
            (pl.col("Nucleus_Cell_Area") > 0.1) & (pl.col("Nucleus_Cell_Area") < 0.4)
        )
        .collect()
    )
    cell_IDs = cell_IDs.select("Metadata_CellID").to_series().to_list()

    # read in input data
    dframe = (
        pl.scan_parquet(input_path)
        .with_columns(
            pl.concat_str(
                [
                    "Metadata_Plate",
                    "Metadata_well_position",
                    "Metadata_ImageNumber",
                    "Metadata_ObjectNumber",
                ],
                separator="_",
            ).alias("Metadata_CellID")
        )
        .filter(pl.col("Metadata_CellID").is_in(cell_IDs))
        .collect()
    )

    # Also clean cached profiles produced before deprecated construct fields were removed.
    dframe = dframe.drop(deprecated_columns(dframe.columns))

    # filter wells with NA (allele mixture or empty)
    dframe = dframe.filter(~pl.col("Metadata_symbol").is_null())

    # Create new Metadata_node_type annotations
    dframe = dframe.drop([
        "Metadata_node_type"
    ]).with_columns(
        pl.when(pl.col("Metadata_symbol") == pl.col("Metadata_gene_allele"))
        .then(pl.lit("disease_wt"))
        .otherwise(pl.lit("allele"))
        .alias("Metadata_node_type")
    )

    # Add control annotations
    dframe = dframe.with_columns(
        pl.when(pl.col("Metadata_gene_allele").is_in(TC))
        .then(pl.lit("TC"))
        .otherwise(pl.col("Metadata_node_type"))
        .alias("Metadata_node_type")
    )

    dframe = dframe.with_columns(
        pl.when(pl.col("Metadata_gene_allele").is_in(PC))
        .then(pl.lit("PC"))
        .otherwise(pl.col("Metadata_node_type"))
        .alias("Metadata_node_type")
    )

    dframe = dframe.with_columns(
        pl.when(pl.col("Metadata_gene_allele").is_in(NC))
        .then(pl.lit("NC"))
        .otherwise(pl.col("Metadata_node_type"))
        .alias("Metadata_node_type")
    )

    dframe = dframe.with_columns(
        pl.when(pl.col("Metadata_gene_allele").is_in(cPC))
        .then(pl.lit("cPC"))
        .otherwise(pl.col("Metadata_node_type"))
        .alias("Metadata_node_type")
    )
    
    dframe.write_parquet(output_path)
