# Reviewed classification-only refresh

Production source: `040fd2290d2f3f8a6a01350f349993dea51f747a`, frozen in the dedicated `source_final` checkout named in `run_plan.json`.

## What is and is not recomputed

- B7/8/11/12/13/14/15/16/18/19; multi-replicate layout only for B11/12.
- Seven add-on XGBoost feature sets: CellCount, Intensity_GFP/DNA/AGP/Mito/Morph/ALL. The latter two combine mean intensities, not morphological descriptors.
- Standard, GFP-adjusted and GFP-adjusted-control classifiers also rerun from cached profiles, into separate new destinations. No SQLite conversion, normalization, feature selection, raw-image measurement or downstream notebook execution.
- All historical selected profiles/cohorts are retained. Only B13/B14 unpruned inputs use the independently verified corrected refresh artifacts. The refreshed B14 feature-selection output is deliberately not adopted: it exchanged one correlated descriptor.
- Baseline unsupported folds have explicit support reasons and a ledger; all seven sets must attempt the same folds/exclusions and every completed fold must appear in metrics. The default standard-runner failure behavior is unchanged. Post-run comparison keys match all 30 historical metric tables, but 35 baseline-supported folds are absent from standard results; see the completion record below.
- These model runs performed no S3 writes or merges. Their frozen pre-handoff labels are not the subsequently published CPG metadata.

## Evidence and gates

`run_plan.json` pins all 20 input profiles and the exact production source. `initial_preflight_9634f13/` preserves the earlier plan; only the final source/checkout and review references changed. Data pins are unchanged.

- `pipeline_tests_final.txt`: 22 synthetic tests, including real CPU models, both layouts, support exclusions and injected unexpected failures.
- `metadata_tests.txt`: metadata regression tests (mocked AWS, not publication evidence).
- `cuda_smoke.json`: three small real CUDA fits, no CPU fallback; model implementation unchanged by later eligibility edits.
- `profile_verification.json` and `verify_profiles.py`: B13/B14 identity/measurement verification and feature-selection discrepancy.
- `real_fold_support.json`: all ten batches passed an actual-metadata splitter preflight. **No model training, predictions or metrics were produced.** Dummy predictor/classifier and discarded Arrow tables are explicit in the committed checker.
- Independent initial/final review reports are retained, including found defects and their subsequent resolution.

The one-shot recipe requires committed recipe/plan bytes and the explicit plan SHA256. It waits for the previously launched B13/B14 processes and captured descendants, checks input pins, and launches at most two jobs with disjoint 64-CPU affinities and GPUs 0–2. Each worker runs the seven-feature baseline phase for its five batches before its standard reruns. Current resource readings are logged before each invocation. The nested launch wrapper records committed executable inputs, complete profile hashes before/after, and completion/failure evidence.

Execution receipts/logs live under `2.snakemake_pipeline/outputs/reviewed_classification_20261207/run/`; their presence and contents, not this preparation README, establish execution status. Finishing commands is not final scientific validation: verify coverage and outputs before adoption. Historical preprocessing helper lineage is not retroactively attested, and numerical/hit-call equivalence is not claimed.

## Verified completion — 2026-12-08

All 10 baseline and 10 standard/GFP/control jobs completed by **2026-12-07 19:19:15 UTC**, using source **`040fd229`**, not the later metadata handoff or a new branch tip.

- [Completion manifest](completed_20261208/result_manifest.json): exact launch records, source-snapshot checks, 220 verified run artifacts, and earlier B13/B14 refresh pins. [Input verification](completed_20261208/input_verification.json) rechecks all 20 profiles (137 GB).
- [Compact results](completed_20261208/results/): original metric tables, fold ledgers and logs compressed losslessly, plus baseline AUROC summaries. Large predictions, feature importance and profiles remain externally stored and hash-pinned; Git is not their backup.
- [Coverage](completed_20261208/standard_coverage.json): historical comparison keys preserved, but **35 baseline-only supported folds** (B13:16, B14:16, B15:3). Use matched folds for direct baseline comparisons; logged legacy skips remain visible.
- Earlier B13/B14 refreshes retain their observed launch HEADs and separately verified runtime `393be15`. Only corrected unpruned profiles were adopted; refreshed selected profiles/results remain historical. No new downstream runs or hit calls.
