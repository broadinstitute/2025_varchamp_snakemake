# CPG metadata maintenance handoff — 7 December 2026

**Status: prepared for review; not approved for upload and not uploaded.**

This is a metadata-only transport branch. It removes obsolete duplicate annotations, standardizes documented spellings, and carries forward reviewed reference/control annotations. It does **not** replace images, measurements, profiles, classifiers, or historical reports. There is no finding here of imaging-data loss; this is also **not** a claim that every historical annotation or statistical result is correct.

**Final metadata/evidence payload commit:** [`84ddcd2f222e34a64e860128ef37b25dd5c81f93`](https://github.com/broadinstitute/2025_varchamp_snakemake/commit/84ddcd2f222e34a64e860128ef37b25dd5c81f93)  
**Delivery branch:** `metadata/cpg-maintainer-handoff-20261207`  
**Permanent delivery record on main:** [`docs/provenance/cpg_metadata_handoff_20261207.json`](https://github.com/broadinstitute/2025_varchamp_snakemake/blob/main/docs/provenance/cpg_metadata_handoff_20261207.json)

The payload commit is deliberately separate from this subsequent README commit: a file cannot contain its own commit hash. The main-branch record identifies both commits. Git delivery is not CPG publication. The payload commit was pushed and its remote ref verified. The subsequent README/final-review delivery commit is documentation-only; both commit IDs are recorded on main. No S3 write was attempted for this handoff.

## Scope and contents

B7/8/11/12/13/14/15/16/18/19/20/21: **22 platemaps and 12 barcode maps**, all at their existing CPG keys under:

```
s3://cellpainting-gallery/cpg0020-varchamp/broad/workspace/metadata/platemaps/
```

All 34 current remote objects were downloaded anonymously and preserved byte-for-byte for review. **23 require replacement; 11 are byte-identical and must not be rewritten.** B17 is outside this handoff.

- [manifest.json](manifest.json): exact local paths, CPG keys, source commits, SHA256s, remote ETags/version headers, and every cell/column/row difference.
- [FILE_CHANGES.md](FILE_CHANGES.md): human-readable explanation for every file.
- [CHECKSUMS.sha256](CHECKSUMS.sha256): seals 120 payload, code, audit and initial-review files. It excludes itself, this later README and the subsequent `handoff_review_passed.txt`; the latter two are bound by the delivery commit and main ledger.
- [coverage/coverage.json](coverage/coverage.json): complete cohort audit with source hashes and explicit exceptions.
- [coverage/every_metadata_variant_well.csv](coverage/every_metadata_variant_well.csv): membership checks for every retained variant-bearing well.
- [coverage/every_report_allele.csv](coverage/every_report_allele.csv): exact/alias-aware matches, batch-pair checks, and retained metadata roles for every report row.
- [coverage/all_metadata_wells_including_controls.csv](coverage/all_metadata_wells_including_controls.csv): all 7,274 mapped rows, including references, controls and unannotated mapped wells.
- [evidence/source_before/](evidence/source_before/) and [evidence/remote_before/](evidence/remote_before/): recovery copies, **not upload payloads**.
- [evidence/reviews/](evidence/reviews/): independent source, cohort and final handoff reviews.

The branch starts from `origin/main` at `47809d8309d8932f93e4353c78ba2e5f9d09a40b`. Only metadata and handoff evidence are added; unrelated runtime/configuration changes are not imported. **Do not execute the analysis pipeline or regenerate maps with the baseline exporter on this transport branch.** Executable pipeline updates remain on `fix/committed-runtime-baselines` / PR #8, stacked on metadata/provenance PR #7.

## What changes, and why

### Retired duplicate/legacy fields

Remove whichever of these fields exist: `aa_change`, `nt_change_cdna`, `ccsb_mutation_id`, `orf_id_wt`, `clone_ID`, `symbol_original` (including `Metadata_` equivalents).

`gene_allele`, `symbol`, `node_type`, and physical well/source/destination coordinates remain the authoritative exported annotations. The retired fields include empty or conflicting historical identifiers; reconstructing finalized labels from them would reintroduce ambiguity. All deleted values remain recoverable in the before snapshots. Other columns are not silently discarded.

This is an intentional schema change: consumers requiring retired fields must be updated before publication. The corresponding downstream reader migration is in `carpenter-shen-lab/varchamp_imaging` PR #10; the relevant PRs have not been merged. Do not restore stale identifiers as a compatibility workaround.

### B7–16: carry forward reviewed changes, without revising policy

The 24 payload files for these eight batches match the committed analysis source `aafd054` byte-for-byte. This includes the earlier approved alias/QC decisions and exactly ten later WT-role corrections:

- B7/B8: `WTPMP22 → PMP22`; `ALKT1151M → ALK_Thr1151Met`.
- B11/B12: `KLH3`/`KHL3 → KLHL3`; `MVK_Thr243IIe → MVK_Thr243Ile`.
- **Existing MVK exclusion remains:** G11/G12/H11/H12 in each B11/B12 map retain their rows, but the previously excluded `MVK_IIe268Thr` annotations remain blank. This is an explicit prior QC decision, not formatting and not a new deletion in this handoff. That variant has no retained historical imaging measurement; do not restore it to force agreement with another assay's catalog.
- B13/B14: SHOC2 B23 and RAF1 A06/C06/N17 on P1; LMNA O05 on P2: `allele → disease_wt`, with identities unchanged.
- B15/B16: existing ALK positive-control role corrections at I09/I10/J09/J10 are retained. Existing TPM1 WT assignments remain unchanged.
- All 68 owner-retained control-policy differences are preserved by copying the reviewed files unchanged. No new broad WT/control normalization was applied.

Relative to CPG, these previously reviewed changes account for **86 retained-cell edits**. They are documented semantic/QC changes, so the complete package must not be described as exclusively cosmetic.

### B18/B19: GBA spelling; no speculative USP10 reassignment

Each P1 map has **67 case-only GBA label changes** (134 total), e.g. `GBA_ALA215ASP → GBA_Ala215Asp`. Residues, positions, gene symbols, roles and well coordinates are unchanged. `GBA` is not renamed to `GBA1`.

Seven mixed-case/uppercase label pairs coincide after normalization in each batch: 150 raw GBA variant labels become 143 canonical labels, while all 160 GBA variant wells remain. [The well-level alias ledger](coverage/case_aliases_by_well.csv) and `case_alias_collisions` in the coverage JSON record every case. **Do not rename or combine historical metric rows and call them recomputed results:** future genotype-level grouping/statistics require regeneration.

In each P2 map, retain G13=`USP10_Thr513Arg`, I13=`USP10_Thr509Arg`, and E13=`USP10` WT. The deprecated `aa_change` values disagree with those finalized labels, but no construct-specific evidence supports swapping them. Their shared legacy mutation identifiers do not resolve physical clone identity. The contradiction is archived and disclosed, not interpreted away. Sequence/alignment evidence tied to the two source wells and a declared reference transcript/protein is required before biological reassignment.

Other legacy position/identifier conflicts (PDE4C, RABGEF1, POMT1, PSEN1, TGIF1) are detailed in the independent source audit. They do not justify overriding finalized identities.

### B20/B21: preserve the established upstream maps

Only the two maps and two barcode files are taken from `origin/feature/batch-20-21` at `253755110d92b2a83302f1eb726377a1520e32f6`. The source auditor independently matched them to upstream VarChAMP-data commit `c209edb55d3292dd9895263bbfd38280f142887c`; unrelated scripts/configs are not merged.

- Remove the four deprecated fields present in each map; no variant/reference identity or role is changed.
- Preserve **214 variants (108 PIGN + 106 others), 38 disease references and 28 technical controls per batch**, plus the unannotated mapped K11 row.
- Two records per map lack an imaging well and all gene/allele/role annotations. They contain only source-template destinations `PIGN_GREGOR_Y2H_P02/F06` and `PIGN_GREGOR_Y2H_P03/F06`. These four records are **quarantined, not interpreted as imaging wells**: their complete bytes/values remain in source snapshots and `unassigned_source_rows` in the manifest. The upload maps have 281 valid, unique mapped rows each instead of 283 records. No named allele or assigned imaging well is removed. Do not invent coordinates from `dest_well`.
- The source audit recommended preserving these placeholders in a minimal copy. This handoff instead separates the invalid-coordinate records so the upload tables satisfy well-key validation, while retaining all source information in recovery evidence. K11 is not quarantined.
- Preserve the existing `eGFP` TC spelling and all acquisition barcodes/dates. The January directory names do not authorize renaming November acquisition barcodes. Future analysis configuration must recognize the existing TC labels.

## Cohort reconciliation: exact limits

**The requested universal unified-table membership cannot be certified.** The early-batch maps contain 1,345 distinct `node_type=allele` labels; **973 occur in the current unified table and 372 do not**. Every absence predates this cleanup. Removing valid metadata alleles to match an analysis subset would be incorrect.

Conversely, all requested report rows map to metadata in their reported batch pair:

| Source | Rows | Exact label matches to payload | After documented aliases |
|---|---:|---:|---:|
| Current `imaging_analyses_classification_summary_one_perc.csv` | 846 | 845 | 846 |
| Current `imaging_analyses_classification_summary_all.csv` | 1,327 | 1,260 | 1,327 |
| Actual historical imported imaging snapshot (`imaging_phenotype_summary.tsv`) | 794 | 794 | 794 |
| Separate B20/B21 summary | 214 | 214 | 214 |

Aliases are only the already reviewed MVK typo and the listed GBA case conversions. There are no guessed isoform/residue-position aliases. Report labels that are controls in a particular batch, such as GSS_Arg125Cys in B13/B14, remain controls in this audit; roles are exposed in the crosswalk rather than silently relabeled.

The files called “one-percent” and “all” are not interchangeable with the 794-row imported snapshot:

- `_all = 846 one-percent rows + 161 additional B13/B14 CCM2 rows + 320 B18/B19 rows`.
- The historical 846→794 selection is reproducible from its owning notebook: 18 historical annotation-join failures, two sequencing-selection failures, then 32 missing required GFP phenotype scores.
- Of the 794 imported labels, 38 are explicitly excluded as predicted splice variants in the current unified pipeline; **756/756 retained imaging-measured variants and 736/736 GFP-adjusted measured variants remain present in this metadata**.
- The 372 metadata labels absent from unified comprise 64 alias-normalized one-percent-report labels and 308 additional metadata labels outside that report. The independent cohort audit explains the 64 report-label absences: 38 splice exclusions, 13 unresolved historical annotation joins after the MVK alias, and 13 missing required GFP phenotype scores. These are cohort-selection facts, not newly lost experiments.
- `_all` has **no B20/B21 result rows**. Its three overlapping labels come from other batches; 211 of the separate report's 214 variant names are absent globally. B18–21 are not required to belong to the one-percent unified cohort.
- B20/B21's existing generator can label single-replicate results `both_batches=true`. The independent audit identifies affected variants/channels. **Presence in that summary is not evidence of replication in both batches.** No hit calls were changed here.

The existing semantic validator reports **zero errors**. It still reports 650 excluded/unannotated wells retaining a `node_type`, and 34 `EGFP` transfection-control rows with no `symbol`; both warning multisets are identical to the committed source. These are disclosed inherited placeholders/control annotations, not newly lost or conflicting variant identities. No labels or roles were inferred to silence warnings.

All **4,726 variant-bearing source well entries** survive the new cleanup, after explicit case normalization. This no-additional-loss check is relative to the already-reviewed local metadata, not an assertion that the prior MVK exclusion never occurred. Historical reports and the sibling unified table were not edited.

**Required review decisions:** accept the documented cohort-scope exceptions rather than the false universal-membership premise; acknowledge unresolved physical-identity evidence and the GBA grouping consequence; then approve this exact manifest. This package itself is not upload authorization.

## Instructions for the CPG maintainer

1. Review this README, every entry in `FILE_CHANGES.md`, the full manifest and independent reviews. Review the MVK exclusion and role corrections as semantic changes, not merely removed columns.
2. Obtain the pinned payload commit in a separate checkout; do not merge unrelated pipeline branches or overwrite a working checkout:
   ```bash
   git fetch origin metadata/cpg-maintainer-handoff-20261207
   git worktree add --detach ../varchamp-cpg-review 84ddcd2f222e34a64e860128ef37b25dd5c81f93
   cd ../varchamp-cpg-review
   sha256sum -c CPG_METADATA_UPDATE/CHECKSUMS.sha256
   python3 CPG_METADATA_UPDATE/test_handoff.py
   ```
   Tests require Python 3.10+. The metadata payload and checksums do not require an analysis run. Preparation/audit scripts are retained for reproducibility, not to regenerate this approved package in place.
3. Obtain fresh owner/maintainer approval tied to the **exact manifest SHA256 and payload commit**. Earlier eight-batch approvals are superseded; this is a new 12-batch, 34-object review.
4. Use the maintainer's approved publication process and authorized identity. This handoff does not establish write permission. The earlier administrator `PutObject` failed with `AccessDenied`; no subsequent upload was attempted. **Do not retry that failed authorization, change profiles/policies, or use an identity fallback on the author's behalf.**
5. Before writing, perform and log a matching dry-run: verify local hashes, exact key scope, and fresh remote byte hashes/ETags/version IDs for **all 34** objects against the snapshots. Abort on any drift or unavailable object. A successful dry-run does not prove write permission.
6. Only after approval, conditionally replace the **23 changed objects**, using the expected current ETag/version safeguards and retaining required object headers and bucket controls. Do not write the 11 unchanged objects. Stop on any error; retain receipts and partial-apply state. **No recursive sync, deletions, profile uploads, or uploads of README/evidence/source-before files.**
7. The existing eight-batch publisher's old manifest is **not** an apply plan for this expanded scope. Do not reuse it or bypass its scope checks; the maintainer must use a reviewed process covering this exact new manifest.
8. Independently download/read back **all 34 current objects** and compare their bytes with the proposed SHA256s. Retain resulting version IDs, ETags, timestamps, request receipts and failures. Only then record publication as complete.
9. Record actual publication or failure in a new immutable receipt commit on the handoff branch and append a provenance event on main. Keep the source/payload/delivery commits, approved manifest hash, dry-run record and readback hashes. Do not amend old evidence or claim completion before successful readback.

This handoff does not certify an analysis release or resolve the earlier full release audit's references to historical B13/B14 raw-profile paths. Corrected versioned unpruned profiles exist separately; original paths were not silently replaced. Downstream outputs have not been regenerated.

No automated uploader is included here. The archived remote copies and per-object differences support recovery planning, but any rollback is a separate authorized operation.

## Last night's computations: verified snapshot, not a release claim

[evidence/run_status_final_20261207.json](evidence/run_status_final_20261207.json) records the independently checked state at **2026-12-07 14:21:55 UTC**:

- Earlier isolated B13/B14 refreshes exited 0 at 07:18:03 and 07:27:55 UTC. Their provenance completion records report no changed inputs. This is not a new full validation of every old output.
- **All ten seven-feature baseline jobs completed.** All recorded artifact byte counts/SHA256s were checked; all AUROCs were finite/in-range; all seven sets' attempted folds, exclusions and completed metric rows reconcile with the real-input preflight.
- Standard/GFP-adjusted/GFP-control reruns for **B8 and B12** completed and their recorded artifacts/metrics were checked. Other batches were still running/queued at this snapshot; no all-batch completion claim is made.
- Standard comparison coverage still needs review because legacy handlers can skip individual comparisons. No numerical or hit-call equivalence is asserted.
- Jobs use frozen source `040fd2290d2f3f8a6a01350f349993dea51f747a` and pre-handoff profile labels. They are **not** regenerated analyses of the new merged GBA naming groups. No running inputs were mutated.

No downstream notebooks or new production jobs were launched for this handoff. Historical outputs remain historical.
