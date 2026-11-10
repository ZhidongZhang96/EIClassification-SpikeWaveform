# Faraut workflow implementation record

Current usage is documented in the [loader layer](../src/data/README.md) and
[Faraut source README](../src/data/faraut/README.md). Earlier sections below
record previous layouts; the final section records the current source-folder API.

The approved design is a Python loader/exporter followed by a separately run
MATLAB classifier. Load all released unit data, preserve source values and
ambiguities, classify both phases and both regions using unchanged reference
helpers, and retain one CSV row per unit and phase. Positive-centered,
misaligned, invalid, incomplete-tail, failed, and tied cases remain unclassified.
No additional quality or ensemble-vote cutoffs apply.

## Progress

- Setup: inspected the repository and reference checkout; no initial repository
  commit, package, or test suite existed. Created feature branch
  `feat/faraut-classification` without changing existing untracked user files.
- Ruling: work in this checkout on the feature branch because creating a linked
  worktree would require first committing the user's existing untracked files.
  Cost: new implementation files share the current working directory.
- Loader tests written first: initial pytest failed because `faraut` did not exist.
- Preflight: loader/export and MATLAB share schema 1.0, unit identity, raw
  timestamps in microseconds, 100 kHz waveforms in microvolts, and separate
  learning/recognition records. Model is the helper-local SVM bundle.
- Loader and MAT export: four initial fixture tests passed; full archive load
  returned 1,521 released units from 678 channel files. Prepared MAT exported.
- Environment: SciPy/pytest and editable loader installed in ei-classification;
  Signal Processing and Statistics/Machine Learning toolboxes installed into
  existing MATLAB R2025b Update 1 with official MathWorks Package Manager.
- MATLAB: seven tests passed, including direct original-helper predictions,
  incomplete REP, polarity/alignment, failures, ties, and CSV output. Full
  archive run started after these checks.
- Final review identified one Important preservation issue: malformed matrices
  were flattened and complex values cast to real in the Python waveform view.
  Added two loader/export regressions; both failed for the reported reasons.
  Fixed preservation without changing current-archive real vector inputs.
- Final review fix verified: both regressions passed in the full Python suite
  (7 passed, one CSV acceptance test pending the running batch). MATLAB's seven
  tests passed again with matrix/complex rejection cases included.
- Additional invalid-feature regression reproduced a flat-trough source-helper
  quirk: a vector-valued duration escaped into a scalar CSV field. The test
  failed on scalar shape; the wrapper now retains available scalar features and
  rejects nonscalar durations without breaking the batch. Reference code stays
  unchanged. This correction does not alter scalar feature predictions.
- Final review declined to judge biological E/I validity from NS/BS labels.
  Ruling: retain NS/BS labels and explicitly describe their putative nature;
  the implementation does not validate biological transmitter identity.
  Cost: downstream biological interpretation still requires independent evidence.

## Required verification

Fixture joins and raw-data preservation; MAT roundtrip; MATLAB eligibility,
errors, ties, and original-helper equivalence; complete archive counts and CSV
coverage; reference checkout unchanged. Completion requires real MATLAB model
predictions and a Python-readable first CSV.

## First-run verification and artifacts (before layout migration)

- Original MATLAB batch exited successfully after 643.4 seconds of processing,
  writing all 3,042 phase rows from 1,521 units.
- CSV: 675 classified, 2,225 polarity review, 82 alignment review, 55 invalid
  shape, five incomplete repolarization. Learning labels: 223 NS and 104 BS;
  recognition labels: 243 NS and 105 BS. 358 units labelled in at least one phase.
- Prepared MAT artifact: `data/processed/faraut_units.mat` (53,057,526 bytes).
  Full-archive roundtrip verified every spike row, waveform and anatomy record
  against the final loader, including the source ordering and placeholders.
- CSV artifact: `results/faraut_classification.csv`, readable with Python csv.
- Final MATLAB suite: eight passed, zero failed, including the scalar-feature
  regression. Final Python suite: nine passed, zero skipped; CSV hashes verified
  independently with Python hashlib against actual model/helper/input files.
- Model SHA-256: `ad98e3732f93c398768328ca3ffe62bdb6cc07fbfa48e2b0d4ca94fa7607a755`.
- Reference checkout verified clean. Existing notebook untouched. No merge,
  push, or user-file commits performed; changes remain on the feature branch.

## Repository-relative paths and Python-first layout

The user's follow-up requested relative saved source references, a clear data
and source-code layout, and Python use of the completed results. The written
MATLAB scripts are now external/reproduction material rather than a required
downstream analysis step.

- Python loader: `src/ei_classification/data/faraut.py`, with an optional
  `repository_root` argument and runtime root detection. The `src/faraut.py`
  compatibility entry point retains the previous import and CLI.
- Written MATLAB scripts: `matlab/`. Upstream `external/cellclassifier` stays
  unchanged. The existing notebook stays in place.
- Both generated data artifacts now live in `data/processed/`; the CSV moved
  from the former root `results/` directory.
- MAT schema 1.1 saves repository-relative POSIX source/release references and
  `path_base='repository'`; absolute runtime roots are not serialized.
- The CSV saves relative source/model/prepared paths. Its new
  `classification_input_sha256` retains the exact original run input hash;
  `prepared_mat_sha256` identifies the current path-migrated cache.
- Ruling: keep MAT plus CSV, without another dataset format. SciPy reads this
  prepared MAT directly in about 0.524 seconds on the current machine; a second
  cache adds synchronization work without a current need. Cost: callers use
  SciPy for the optional prepared cache rather than a second storage library.
- Before replacing artifacts, compared every non-path unit field (including
  all raw arrays and source records) to the original prepared MAT, and every
  original CSV value other than paths/current-cache hash to the completed run.
  All 1,521 units and 3,042 phase rows matched. No full classification rerun.
- Current cache SHA-256:
  `a5268fc9ea939d50ade898c4db73bc6abdedeba42d6a2d605d4330bb56e08ab2`.
- Original classification input SHA-256 remains
  `729c6c09465188372dee62a6157201cdc89bbf7de2a2603e936955dc7dedce69`.
- Read-only review found the unanchored `data/` ignore rule also hid the new
  source package, and the relocated MATLAB entry point needed to add its own
  folder before changing directories. The ignore rule is now `/data/`, with
  `git check-ignore` verifying source visibility and generated-data exclusion.
  A fixture invoking the MATLAB entry point directly from `matlab/` failed on
  missing sibling lookup, then passed after adding the script folder to the
  temporary path. No upstream reference files were changed.
- Final verification: 11 Python tests and eight MATLAB tests passed, including
  copied-repository relative-path resolution, all current artifact hashes and
  arrays, the migrated completed CSV, and the relocated MATLAB entry point.
  Both primary/legacy Python imports and CLIs work; the editable distribution
  reports version 0.2.0 from outside the repository.

## Source-specific loader folders

The user moved the Faraut loader, README and written MATLAB references into
`src/data/faraut/` and designated `src/data/` as the data loader layer. Adopted
that arrangement without restoring the earlier package or MATLAB folders.

- Public source package: `data.faraut`. `load_raw()` reads original unit files;
  `prepare()` writes a reusable snapshot; `load_processed()` restores the same
  typed unit records without the raw download; `load_classifications()` reads
  the completed CSV independently. Lower-level raw loader/export APIs remain.
- Default artifacts: `data/proceed/faraut/faraut_units.mat` and
  `data/proceed/faraut/faraut_classification.csv`. The literal directory name
  `proceed` follows the user's request. Existing MAT bytes/hash were preserved;
  CSV migration changed only its `prepared_mat_file` path, not prediction values.
- Source docs now cover publication/repository links, experiment and units,
  file organization, identities, processing rules, module responsibilities,
  raw/prepared/result loading, and reference reproduction. Root/layer READMEs
  provide the source index and conventions for adding further source folders.
- Preparation verifies an existing classification's cohort, source hashes and
  anatomy/warning summaries before replacing outputs. Matching results retain
  their labels, features, votes, statuses and original run identity while the
  current cache hash/path is refreshed. Changed data require a different output
  directory rather than silently reusing old labels.
- Fixture round trips cover missing raw files, scalar records and spike rows,
  malformed matrices/complex means, duplicate timestamp-copy contradictions,
  result-only loading, and safe cache refresh. All 20 Python tests passed.
- Real-archive preparation in a temporary directory retained all 1,521 units,
  3,042 phase rows and 675 labels, preserving every classification field except
  the current cache path/hash. Delivered MAT hash remains
  `a5268fc9ea939d50ade898c4db73bc6abdedeba42d6a2d605d4330bb56e08ab2`.
- MATLAB fixture checks reproduced the moved-script repository lookup failure,
  then passed after switching to ancestor lookup of `pyproject.toml`. Eight
  reference tests passed; no full classification rerun was required.
- Editable distribution refreshed to version 0.3.0. A built wheel contains the
  source modules, independent READMEs and written MATLAB references, with no
  dataset/model artifacts bundled. A fresh read-only review approved the work
  with no consequential findings and independently confirmed all 20 Python tests.
