"""Original construct annotations are not identities of sequencing-reassigned wells."""
DEPRECATED_METADATA_COLUMNS = frozenset({
    "aa_change", "nt_change_cdna", "ccsb_mutation_id", "orf_id_wt",
    "clone_ID", "symbol_original",
})


def deprecated_columns(columns):
    return [c for c in columns if c.removeprefix("Metadata_") in DEPRECATED_METADATA_COLUMNS]
