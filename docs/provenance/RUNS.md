# Run & Metadata Provenance Index

## Canonical Metadata Verification (2026-12-08)

- **PR #9 (`27c64be`, merged into `main`)**: Verified **34/34** manifest objects in
  `2.snakemake_pipeline/inputs/metadata/platemaps/` against live anonymous CPG S3 downloads
  (`https://cellpainting-gallery.s3.amazonaws.com/cpg0020-varchamp/broad/workspace/metadata/platemaps/...`):
  exact SHA-256 and byte-length match on all 34 objects (`0` mismatches, `0` errors).
- Finalized scope covers Batches 7, 8, 11, 12, 13, 14, 15, 16, 18, 19, 20, and 21 with retired
  construct columns removed, B15/B16 `imaging_plate_R2` canonicalized to `B16A1A2P1_R1`,
  and B18/B19 `GBA_*` alleles normalized to Title case.

## Historical Tagged Classification Run (Pre-Handoff Cached Profiles)

These immutable tags preserve the historical cached-profile classification & baseline queue
for auditability without importing its ~33 MB evidence bundle onto `main`:

| Role | Git Tag / Ref | Commit SHA | Status |
| --- | --- | --- | --- |
| Execution source | `runs/classification-20261207-source` | `040fd2290d2f3f8a6a01350f349993dea51f747a` | Historical (pre-PR #9 cached-profile run) |
| Compact results & verification bundle | `runs/classification-20261207-results` | `d3167d4e845af7948b0725d96ba2100b1b58eae1` | Historical (archived snapshot; superseded by clean end-to-end 1% rerun) |

- Scope covered: Batches 7, 8, 11, 12, 13, 14, 15, 16, 18, and 19 (`220` output artifacts across
  7 minimal baselines + standard/`gfp_adj`/`control_gfp_adj` runs; Batches 20/21 not included).
- Known limitation resolved on `main`: legacy `strict=False` standard runners dropped 35
  baseline-supported folds (B13: 16 `SHOC2`, B14: 16 `SHOC2`, B15: 3 `SMAD3_Glu239Lys`);
  that fold-eligibility/error-handling defect and single-plate feature intersection bug are fixed on `main`.
- **Current status:** Retained strictly as historical reference; full clean end-to-end 1%
  re-execution (Batches 7, 8, 11, 12, 13, 14, 15, 16; skipping 18/19 and 20/21) moves to the
  automated workflow in `varchamp_imaging`.

## Clean `main` Snakemake Dry-Run Verification (1% Batches)

Clean-checkout `snakemake -n` DAG validation across the eight 1% batches against finalized
CPG platemaps and live backend SQLite inputs (`VARCHAMP_BACKEND_DIR=/work/oppy/datasets/cpg0020-varchamp/broad/workspace/backend`):

| Batch | SQLite Plates (`parquet_convert`) | Total DAG Jobs (`metrics.csv` + `metrics_gfp_adj.csv`) | Status |
| --- | --- | --- | --- |
| `2024_01_23_Batch_7` | 16 | 45 | Dry-run OK (exit 0) |
| `2024_02_06_Batch_8` | 16 | 45 | Dry-run OK (exit 0) |
| `2024_12_09_Batch_11` | 1 | 15 | Dry-run OK (exit 0) |
| `2024_12_09_Batch_12` | 1 | 15 | Dry-run OK (exit 0) |
| `2025_01_27_Batch_13` | 8 | 29 | Dry-run OK (exit 0) |
| `2025_01_28_Batch_14` | 8 | 29 | Dry-run OK (exit 0) |
| `2025_03_17_Batch_15` | 4 | 21 | Dry-run OK (exit 0) |
| `2025_03_17_Batch_16` | 4 | 21 | Dry-run OK (exit 0) |
