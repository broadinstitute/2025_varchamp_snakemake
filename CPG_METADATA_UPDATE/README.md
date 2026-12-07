# Metadata files for Erin to replace in CPG

**Replace only the 23 files listed below: 22 platemaps and B7's barcode map.** No files have been uploaded yet; this is the proposed replacement list for approval.

Click a file to open its replacement in this branch. Copy it **as-is**, keeping the same filename and relative path.

- **Replacement files in this repository:** `2.snakemake_pipeline/inputs/metadata/platemaps/`
- **Destination in CPG:** `s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/platemaps/`

The paths in the table are relative to those two locations. For example, row 1 replaces CPG's `2024_01_23_Batch_7/barcode_platemap.csv` with the repository file at that same relative path.

## The 23 files to swap, one by one

**“Column cleanup”** means removing obsolete fields where present: `aa_change`, `nt_change_cdna`, `ccsb_mutation_id`, `orf_id_wt`, `clone_ID`, `symbol_original`. Other changes are stated separately below.

| # | File to replace — click for replacement | What changes |
|---|---|---|
| 1 | [`2024_01_23_Batch_7/barcode_platemap.csv`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_01_23_Batch_7/barcode_platemap.csv) | Row order only; barcode-to-platemap assignments unchanged. |
| 2 | [`2024_01_23_Batch_7/platemap/B7A1R1_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_01_23_Batch_7/platemap/B7A1R1_P1.txt) | Column cleanup only. |
| 3 | [`2024_01_23_Batch_7/platemap/B7A1R1_P2.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_01_23_Batch_7/platemap/B7A1R1_P2.txt) | Column cleanup only. |
| 4 | [`2024_01_23_Batch_7/platemap/B7A1R1_P3.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_01_23_Batch_7/platemap/B7A1R1_P3.txt) | Column cleanup only. |
| 5 | [`2024_01_23_Batch_7/platemap/B7A1R1_P4.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_01_23_Batch_7/platemap/B7A1R1_P4.txt) | Column cleanup; standardize PMP22 and ALK labels. |
| 6 | [`2024_02_06_Batch_8/platemap/B8A1R2_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_02_06_Batch_8/platemap/B8A1R2_P1.txt) | Column cleanup only. |
| 7 | [`2024_02_06_Batch_8/platemap/B8A1R2_P2.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_02_06_Batch_8/platemap/B8A1R2_P2.txt) | Column cleanup only. |
| 8 | [`2024_02_06_Batch_8/platemap/B8A1R2_P3.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_02_06_Batch_8/platemap/B8A1R2_P3.txt) | Column cleanup only. |
| 9 | [`2024_02_06_Batch_8/platemap/B8A1R2_P4.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_02_06_Batch_8/platemap/B8A1R2_P4.txt) | Column cleanup; standardize PMP22 and ALK labels. |
| 10 | [`2024_12_09_Batch_11/platemap/B11A1R1_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_12_09_Batch_11/platemap/B11A1R1_P1.txt) | Column cleanup; KLHL3/MVK spelling fixes; carry forward the MVK QC exclusion. |
| 11 | [`2024_12_09_Batch_12/platemap/B12A1R2_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2024_12_09_Batch_12/platemap/B12A1R2_P1.txt) | Column cleanup; KLHL3/MVK spelling fixes; carry forward the MVK QC exclusion. |
| 12 | [`2025_01_27_Batch_13/platemap/B13A7A8P1_R1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_01_27_Batch_13/platemap/B13A7A8P1_R1.txt) | Column cleanup; correct SHOC2/RAF1 wild-type roles. |
| 13 | [`2025_01_27_Batch_13/platemap/B13A7A8P2_R1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_01_27_Batch_13/platemap/B13A7A8P2_R1.txt) | Column cleanup; correct LMNA wild-type role. |
| 14 | [`2025_01_28_Batch_14/platemap/B14A7A8P1_R2.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_01_28_Batch_14/platemap/B14A7A8P1_R2.txt) | Column cleanup; correct SHOC2/RAF1 wild-type roles. |
| 15 | [`2025_01_28_Batch_14/platemap/B14A7A8P2_R2.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_01_28_Batch_14/platemap/B14A7A8P2_R2.txt) | Column cleanup; correct LMNA wild-type role. |
| 16 | [`2025_03_17_Batch_15/platemap/B15A1A2P1_R1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_03_17_Batch_15/platemap/B15A1A2P1_R1.txt) | Column cleanup; correct ALK positive-control roles; align auxiliary B16 plate ID with its existing filename (`_R1`). |
| 17 | [`2025_03_17_Batch_16/platemap/B16A1A2P1_R1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_03_17_Batch_16/platemap/B16A1A2P1_R1.txt) | Column cleanup; correct ALK positive-control roles; align auxiliary B16 plate ID with its existing filename (`_R1`). |
| 18 | [`2025_06_10_Batch_18/platemap/B18A8A10R1_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_06_10_Batch_18/platemap/B18A8A10R1_P1.txt) | Column cleanup; standardize 67 GBA labels' capitalization. |
| 19 | [`2025_06_10_Batch_18/platemap/B18A8A10R1_P2.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_06_10_Batch_18/platemap/B18A8A10R1_P2.txt) | Column cleanup only; USP10 labels unchanged. |
| 20 | [`2025_06_10_Batch_19/platemap/B19A8A10R1_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_06_10_Batch_19/platemap/B19A8A10R1_P1.txt) | Column cleanup; standardize 67 GBA labels' capitalization. |
| 21 | [`2025_06_10_Batch_19/platemap/B19A8A10R1_P2.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2025_06_10_Batch_19/platemap/B19A8A10R1_P2.txt) | Column cleanup only; USP10 labels unchanged. |
| 22 | [`2026_01_05_Batch_20/platemap/B20_A11_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2026_01_05_Batch_20/platemap/B20_A11_P1.txt) | Column cleanup; omit two unannotated records without imaging-well coordinates. |
| 23 | [`2026_01_05_Batch_21/platemap/B21_A11_P1.txt`](../2.snakemake_pipeline/inputs/metadata/platemaps/2026_01_05_Batch_21/platemap/B21_A11_P1.txt) | Column cleanup; omit two unannotated records without imaging-well coordinates. |

## Leave everything else alone

- **Do not replace** `barcode_platemap.csv` for B8, B11, B12, B13, B14, B15, B16, B18, B19, B20 or B21. These 11 files are unchanged.
- Do not upload anything from `CPG_METADATA_UPDATE/` itself: it contains instructions and audit records, not replacement metadata.
- Do not change images, profiles, analysis results, or other batches. No directory-wide sync or deletions.

## Applying the update

1. Obtain approval for this exact [manifest](manifest.json), and confirm consumers can handle the removed columns. Use the authorized CPG publication process; earlier upload approvals do not cover this package.
2. Log a dry-run comparing current CPG objects with the manifest's before-hashes/ETags/versions. Stop if anything has changed. After approval, conditionally replace only the 23 files above, preserving required object settings; stop on errors rather than retrying with another identity.
3. Read back all 34 manifest objects, verify their proposed SHA256s (including the 11 unchanged files), and record resulting versions and completion/failure in the provenance log.

**Source files:** revised payload sealed by the checksums below; supersedes [`84ddcd2`](https://github.com/broadinstitute/2025_varchamp_snakemake/commit/84ddcd2f222e34a64e860128ef37b25dd5c81f93) with only the B16 auxiliary-ID correction. A new publication approval is required. Optional details: [per-file differences](FILE_CHANGES.md), [checksums](CHECKSUMS.sha256), [internal audit evidence](evidence/), and [provenance log on main](https://github.com/broadinstitute/2025_varchamp_snakemake/blob/main/docs/provenance/cpg_metadata_handoff_20261207.json).
