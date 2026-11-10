# Faraut: human medial temporal lobe unit data

**TODO: To be cleaned and revised.**

This source package reads the Faraut release, prepares reusable unit records,
and loads those saved records and the completed NS/BS classification in Python.
The MATLAB scripts in this folder are retained for reference and reproduction.

## Source and experiment

- Data descriptor: [Faraut et al., Scientific Data (2018)](https://doi.org/10.1038/sdata.2018.10).
- Dataset repository: [Dryad](https://doi.org/10.5061/dryad.46st5).
- Original experiment: [Rutishauser et al., Nature Neuroscience (2015)](https://doi.org/10.1038/nn.4041).
- Local release: `RecogMemory_MTL_release_v2`, downloaded under the folder named
  `Faraut, et al. 2019`. The directory's year is retained; the descriptor was published in 2018.

> No label from the dataset itself. [Mosher et al. (2020)](https://doi.org/10.1016/j.celrep.2020.02.027) classify it into broad spike (BS) and narrow spike (NS), which are considered to be putative E/I spike. The feature used are standard waveform features, including **extremum amplitude (AMP), half-width time (HW), trough-topeak time (TPW), and repolarization time (REP)**. The classifier also allows heart motion information for better classification.

Participants first viewed images in a learning block and later judged images
as old or new in a recognition block. The unit data cover human hippocampus
and amygdala. Learning and recognition waveform means describe the same unit
in different blocks, so they are not additional neurons.

The current archive contains 678 channel files, 63 session/task directories,
and 1,521 released units: 620 hippocampal and 901 amygdala. This unit loader
exposes electrophysiology, anatomy and recording quality. Behavioral trials
and image stimuli remain in the raw release for separate task analysis.

Channel files are stored as
`Data/sorted/<session>/<task>/A<channel>_cells.mat` and contain spike rows,
both mean-waveform phases, and `IsolDist_SNR`. Area mappings are stored in
`Data/events/<session>/<task>/brainArea.mat`.

## Files and responsibilities

| Code file | Responsibility |
| --- | --- |
| `faraut.py` | Decode raw channel/anatomy MAT files, join identities, preserve source records and warnings, and provide the MAT serializer. |
| `processed.py` | Prepare the saved dataset, restore typed unit records, and load completed classifications as a pandas DataFrame. |
| `__init__.py` | Expose the source package's public functions and data types. |
| `__main__.py` | Run preparation with `python -m data.faraut`. |
| `classify_faraut.m` | Reference wrapper that generated the phase-specific CSV using upstream MATLAB helpers. |
| `faraut_classify_waveform.m` | Reference implementation of waveform eligibility and per-waveform status handling. |

Paths below are relative to the repository root:

```text
data/raw/Human/Faraut, et al. 2019/RecogMemory_MTL_release_v2/  raw release
data/proceed/faraut/faraut_units.mat                     prepared unit records
data/proceed/faraut/faraut_classification.csv            completed results
```

The raw download is left in place. Preparation writes only to the source's
`data/proceed/faraut/` directory, or an explicitly supplied `processed_dir`.
The MAT representation remains schema 1.1, with repository-relative saved
paths and `path_base='repository'`.

## Loading existing data in Python

Install the project once from the repository root:

```sh
conda activate ei-classification
python -m pip install -e '.[test]'
```

Normal use reads the already prepared files:

```python
from data.faraut import load_processed, load_classifications

dataset = load_processed()
results = load_classifications()  # pandas DataFrame, including unclassified rows.
by_unit_phase = results.set_index(['unit_id', 'phase'])

unit = dataset.units[0]
times_us = unit.spike_times_us
times_s = unit.spike_times_s
learning_waveform = unit.mean_waveform_learn
recognition_waveform = unit.mean_waveform_recog
recognition_result = by_unit_phase.loc[(unit.unit_id, 'recog')]
classified = results.loc[results['status'].eq('classified')]
counts = classified.groupby(['phase', 'cell_type']).size()
```

`load_processed()` returns a `FarautDataset` containing `FarautUnit` records,
the same Python representation returned by raw loading. It requires only the
prepared MAT file, not the raw download. It restores single-unit/single-spike
shapes and retains malformed waveform shapes, complex values, source records,
missing metrics, and warnings.

`load_classifications()` returns a pandas DataFrame with one row per unit and
phase, the saved column/row order, and a default integer index. Features,
counts, anatomy codes, quality metrics and vote fractions are numeric; missing
measurements are NaN. Text columns retain their original strings, including
`''` for unclassified labels and empty warnings. No rows are filtered. Feature
names specify units: `amplitude_uv` is in microvolts, and `half_width_ms`,
`trough_to_peak_ms` and `repolarization_ms` are in milliseconds.

This reader needs only the CSV and works without the MAT cache, raw files,
MATLAB, or model assets. Pandas is installed with the project's dependencies.
Loading does not modify either saved artifact; preparation retains the
original numeric text when refreshing CSV provenance.

Both readers accept `processed_dir` and `repository_root`. Relative directory
arguments are interpreted against the repository root. For example:

```python
dataset = load_processed(repository_root='/path/to/repository')
```

The repository root is normally detected from the working directory or installed
source location. Saved source references resolve as
`dataset.repository_root / unit.source_file`.

## Preparing raw data

```python
from data.faraut import load_raw, prepare

raw = load_raw()          # Read the original release without saving anything.
prepared_path = prepare() # Read raw data and save data/proceed/faraut/faraut_units.mat.
```

Or run from the repository root:

```sh
python -m data.faraut
```

To use another location:

```sh
python -m data.faraut \
  --repository-root /path/to/repository \
  --raw-dir /path/to/RecogMemory_MTL_release_v2 \
  --processed-dir data/proceed/faraut_alternative
```

`prepare(raw_dir=None, processed_dir=None, *, repository_root=None)` returns
the saved MAT path. It reads raw data, joins the source records, records data
warnings, and serializes the reusable representation. It does not assign new
labels or launch MATLAB. `load_faraut(release_dir, ...)` and
`export_faraut_mat(dataset, output_path)` remain available as lower-level APIs.

Preparation can refresh a cache that already has completed classifications.
Before writing, it checks the unit/phase cohort, raw channel hashes, and stored
anatomy/warning summaries against that table. When they match, labels, features,
votes, statuses, run time, and original classification-input hash are retained;
only current-cache/source path metadata and the cache hash are refreshed.
If the data do not match, preparation stops before replacing either file and
asks for a different `processed_dir`. This prevents old labels being silently
attached to changed recordings.

### Processing and identity rules

Units are enumerated from `spikes`, not from historical quality clusters:

- Column 1 of `spikes` is the released unit ID; column 2 is the original sorting cluster ID; column 3 is the timestamp in microseconds.
- Each phase's waveform and `IsolDist_SNR` record is joined independently by original cluster ID.
- Anatomy is joined by channel plus released unit ID, matching the released analysis code. Original-cluster disagreements are flagged.
- The stable `unit_id` combines session, task, channel and released unit ID.

Preparation preserves complete per-unit spike rows, timestamp ordering and
duplicates, both original mean waveforms, all matching source records,
quality/anatomy ambiguities, relative source paths/hashes, and warning flags.
It does not sort/deduplicate spikes, filter or resample means, flip polarity,
subtract a baseline, or apply extra quality cutoffs. A missing waveform becomes
an empty vector; a scalar placeholder remains length one. Conflicting waveform
candidates remain in their source records without an arbitrary selection.
Ambiguous quality summaries are NaN, while their original records are retained.

Waveforms are already sampled at **100,000 Hz**, in **microvolts**. Timestamps
are **microseconds on the original recording clock**. `spike_times_s` divides
by one million and does not reset time zero. Quality metrics include SNR and
isolation distance, which can be nonfinite or ambiguous. Cached loading checks
the duplicate timestamp copy against the original spike rows rather than
silently choosing between contradictory representations.

## Completed classification and provenance

The existing CSV retains 3,042 unit/phase rows. Of these, 675 have labels and
2,367 remain unclassified under the agreed compatibility checks:

| Phase | NS | BS | Unclassified | Total |
| --- | ---: | ---: | ---: | ---: |
| Learning | 223 | 104 | 1,194 | 1,521 |
| Recognition | 243 | 105 | 1,173 | 1,521 |

Unclassified reasons are polarity review (2,225), alignment review (82), invalid
shape (55), and incomplete repolarization (5). In total, 358 units have a label
in at least one phase. The label, four waveform features, vote fractions,
status/reason, quality/warning summaries, source identifiers, and provenance
are present in each CSV row.

The original classifier is from [Mosher et al., Cell Reports (2020)](https://doi.org/10.1016/j.celrep.2020.02.027)
and [rutishauserlab/cellclassifier](https://github.com/rutishauserlab/cellclassifier).
NS and BS are putative waveform classes, inferred by standard waveform features including **extremum amplitude (AMP), half-width time (HW), trough-topeak time (TPW), and repolarization time (REP)**. The classifier also allows additional heart motion information. 
Vote fractions measure agreement among
1,000 classifiers, not calibrated biological-class probabilities. Results stay
separate by phase; no consensus label is inferred.

`classification_input_sha256` identifies the exact input of the original
classification run. `prepared_mat_sha256` identifies the current prepared
artifact, and `prepared_mat_file` locates it relative to the repository. They
can differ because the cache's path metadata was migrated after the completed
run. Preserving the original input hash does not imply reclassification.

The retained reference wrapper uses a negative dominant extremum at samples
92–98 around the helper's sample-95 trough convention, 256 finite real samples,
and fully observed repolarization. Incompatible waves retain empty labels and
statuses. No additional SNR, isolation-distance or vote-fraction cutoffs apply.
The upstream reference files and existing prediction values are unchanged.

## Optional MATLAB reproduction

MATLAB is unnecessary for normal raw/prepared/result loading. Reproduction
requires the upstream `external/cellclassifier` checkout, its helper-local
`eap_svm_classifiers.mat`, and licensed Signal Processing and Statistics and
Machine Learning toolboxes. From the repository root:

```matlab
addpath('src/data/faraut');
classify_faraut('data/proceed/faraut/faraut_units.mat', ...
               'data/proceed/faraut/faraut_classification.csv');
```

The written wrapper finds the repository root from `pyproject.toml`, calls the
unchanged upstream helpers, and restores the caller's MATLAB environment.
Heartbeat-based BS1/BS2 classification is outside the available unit input.

## Checks

```sh
python -m pytest -q
/Applications/MATLAB_R2025b.app/bin/matlab -batch \
  "r=runtests('tests/test_faraut_matlab.m'); assertSuccess(r);"
```

Python checks cover joins, raw-to-prepared round trips, cached loading without
raw files, malformed inputs, label/provenance preservation, stale-label
protection, relative paths, and the full archive. MATLAB checks use small
fixtures for the retained reference code; they do not repeat the full run.
