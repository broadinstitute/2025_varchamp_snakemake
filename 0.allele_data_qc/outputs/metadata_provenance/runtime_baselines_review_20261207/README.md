# Reviewed classification-only refresh

Production source: `040fd2290d2f3f8a6a01350f349993dea51f747a`, frozen in the dedicated `source_final` checkout named in `run_plan.json`.

## What is and is not recomputed

- B7/8/11/12/13/14/15/16/18/19; multi-replicate layout only for B11/12.
- Seven add-on XGBoost feature sets: CellCount, Intensity_GFP/DNA/AGP/Mito/Morph/ALL. The latter two combine mean intensities, not morphological descriptors.
- Standard, GFP-adjusted and GFP-adjusted-control classifiers also rerun from cached profiles, into separate new destinations. No SQLite conversion, normalization, feature selection, raw-image measurement or downstream notebook execution.
- All historical selected profiles/cohorts are retained. Only B13/B14 unpruned inputs use the independently verified corrected refresh artifacts. The refreshed B14 feature-selection output is deliberately not adopted: it exchanged one correlated descriptor.
- Baseline unsupported folds have explicit support reasons and a ledger; all seven sets must attempt the same folds/exclusions and every completed fold must appear in metrics. The default standard-runner failure behavior is unchanged, so its output coverage still needs review.
- No S3 writes or merges; earlier publication approval remains superseded. B18/19 metadata publication remains deferred.

## Evidence and gates

`run_plan.json` pins all 20 input profiles and the exact production source. `initial_preflight_9634f13/` preserves the earlier plan; only the final source/checkout and review references changed. Data pins are unchanged.

- `pipeline_tests_final.txt`: 22 synthetic tests, including real CPU models, both layouts, support exclusions and injected unexpected failures.
- `metadata_tests.txt`: metadata regression tests (mocked AWS, not publication evidence).
- `cuda_smoke.json`: three small real CUDA fits, no CPU fallback; model implementation unchanged by later eligibility edits.
- `profile_verification.json` and `verify_profiles.py`: B13/B14 identity/measurement verification and feature-selection discrepancy.
- `real_fold_support.json`: all ten batches passed an actual-metadata splitter preflight. **No model training, predictions or metrics were produced.** Dummy predictor/classifier and discarded Arrow tables are explicit in the committed checker.
- Independent initial/final review reports are retained, including found defects and their subsequent resolution.

The one-shot recipe requires committed recipe/plan bytes and the explicit plan SHA256. It waits for the previously launched B13/B14 processes and captured descendants, checks input pins, and launches at most two jobs with disjoint 64-CPU affinities and GPUs 0–2. Each worker runs its five baselines before its standard reruns. Current resource readings are logged before each invocation. The nested launch wrapper records committed executable inputs, complete profile hashes before/after, and completion/failure evidence.

Execution receipts/logs will live under `2.snakemake_pipeline/outputs/reviewed_classification_20261207/run/`; their presence and contents, not this preparation README, establish execution status. Finishing commands is not final scientific validation: verify coverage and outputs before adoption. Historical preprocessing helper lineage is not retroactively attested, and numerical/hit-call equivalence is not claimed.
