"""Faraut preparation and loading of repository-local processed artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .faraut import (
    FarautDataset, FarautUnit, _records, _relative_path, _repository_root,
    export_faraut_mat, load_faraut,
)

RAW_DIRECTORY = Path("data/raw/Human/Faraut, et al. 2019/RecogMemory_MTL_release_v2")
PROCESSED_DIRECTORY = Path("data/proceed/faraut")
UNITS_FILENAME = "faraut_units.mat"
CLASSIFICATIONS_FILENAME = "faraut_classification.csv"
_NUMERIC_CLASSIFICATION_COLUMNS = (
    "channel", "released_unit_id", "original_cluster_id", "brain_area_code",
    "n_spikes_total", "snr", "isolation_distance", "ns_vote_fraction",
    "bs_vote_fraction", "amplitude_uv", "half_width_ms", "trough_to_peak_ms",
    "repolarization_ms",
)


def _paths(repository_root, processed_dir=None):
    repo = (Path(repository_root).expanduser().resolve() if repository_root is not None
            else _repository_root(Path.cwd()))
    directory = Path(processed_dir) if processed_dir is not None else PROCESSED_DIRECTORY
    directory = directory.expanduser()
    if not directory.is_absolute():
        directory = repo / directory
    return repo, directory.resolve()


def load_raw(raw_dir=None, *, repository_root=None) -> FarautDataset:
    """Read original release files; default to this source's raw-data directory."""
    repo, _ = _paths(repository_root)
    directory = Path(raw_dir).expanduser() if raw_dir is not None else RAW_DIRECTORY
    if not directory.is_absolute():
        directory = repo / directory
    return load_faraut(directory, repository_root=repo)


def _vector(value):
    array = np.array(value, copy=True)
    return array.reshape(1) if array.ndim == 0 else array


def _strings(value):
    return tuple(str(item) for item in np.asarray(value, dtype=object).reshape(-1))


def _restore_unit(record) -> FarautUnit:
    spikes = np.atleast_2d(np.array(record["spike_records"], copy=True))
    if (spikes.ndim != 2 or spikes.shape[1] < 3 or not np.isrealobj(spikes)
            or not np.issubdtype(spikes.dtype, np.number)):
        raise ValueError("spike_records must be a real numeric matrix with at least three columns")
    if not np.array_equal(spikes[:, 2], _vector(record["spike_times_us"]), equal_nan=True):
        raise ValueError("spike_times_us disagrees with the original spike_records")
    anatomy = np.asarray(record["anatomy_records"])
    anatomy = np.atleast_2d(anatomy) if anatomy.size else np.empty((0, 4))
    if anatomy.ndim != 2 or anatomy.shape[1] != 4:
        raise ValueError("anatomy_records must have four columns")
    source = str(record["source_file"])
    if Path(source).is_absolute():
        raise ValueError("source_file must be repository-relative")
    original_id = float(record["original_cluster_id"])
    return FarautUnit(
        unit_id=str(record["unit_id"]), session=str(record["session"]), task=str(record["task"]),
        channel=int(record["channel"]), released_unit_id=int(record["released_unit_id"]),
        original_cluster_id=int(original_id) if np.isfinite(original_id) else None,
        original_cluster_ids=tuple(int(value) for value in _vector(record["original_cluster_ids"])),
        spike_records=spikes, mean_waveform_learn=_vector(record["mean_waveform_learn"]),
        mean_waveform_recog=_vector(record["mean_waveform_recog"]),
        waveform_records_learn=_records(record["waveform_records_learn"]),
        waveform_records_recog=_records(record["waveform_records_recog"]),
        anatomy_records=anatomy, brain_area_code=float(record["brain_area_code"]),
        brain_area=str(record["brain_area"]), quality_records=_records(record["quality_records"]),
        snr=float(record["snr"]), isolation_distance=float(record["isolation_distance"]),
        source_file=source, source_file_sha256=str(record["source_file_sha256"]),
        data_warnings=_strings(record["data_warnings"]),
    )

# TODO: extract as a public util function, e.g., read_mat
def load_processed(processed_dir=None, *, repository_root=None) -> FarautDataset:
    """Restore typed unit records from data/proceed/faraut, without raw files.

    Shape-squeezed MATLAB vectors/structs are restored to the same Python
    representation as load_raw, including malformed waveforms and warnings.
    Relative paths are interpreted against repository_root, not the MAT folder.
    """
    repo, directory = _paths(repository_root, processed_dir)
    path = directory / UNITS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; call data.faraut.prepare() to create it")
    content = loadmat(path, simplify_cells=True)
    metadata = content["metadata"]
    if (str(metadata["schema_version"]) != "1.1" or metadata.get("path_base") != "repository"
            or metadata["waveform_sampling_rate_hz"] != 100000
            or metadata["waveform_amplitude_unit"] != "uV"
            or metadata["spike_timestamp_unit"] != "us"):
        raise ValueError(f"Unsupported Faraut prepared schema or measurement units in {path}")
    release = Path(str(metadata["release_dir"]))
    if release.is_absolute():
        raise ValueError(f"release_dir must be repository-relative in {path}")
    try:
        units = [_restore_unit(record) for record in _records(content["units"])]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid prepared Faraut unit in {path}: {error}") from error
    if len(units) != int(metadata["unit_count"]) or len({unit.unit_id for unit in units}) != len(units):
        raise ValueError(f"Prepared unit count or identity mismatch in {path}")
    return FarautDataset(units, (repo / release).resolve(), int(metadata["source_file_count"]), repo)


def _read_classifications(path):
    """Keep original CSV text intact when refreshing cache provenance."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing completed classification table: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def load_classifications(
    processed_dir: str | Path | None = None,
    *,
    repository_root: str | Path | None = None,
) -> pd.DataFrame:
    """Load completed unit/phase results as a pandas DataFrame.

    This reader needs only the CSV, so labels can be used without raw files,
    the prepared unit cache, MATLAB, or the upstream model checkout.

    Args:
        processed_dir: Folder containing the CSV. Defaults to
            ``data/proceed/faraut``; relative paths use the repository root.
        repository_root: Repository path, detected automatically when omitted.

    Returns:
        A DataFrame with one row per unit and phase, in saved CSV order, and
        a default RangeIndex. Unit/session identifiers, anatomy names, phase,
        status, NS/BS label, warnings, and provenance remain text; empty text
        remains ``''``.
        Counts, codes, quality metrics, votes, and waveform features are
        numeric, with missing measurements as NaN. Amplitudes are microvolts,
        waveform durations are milliseconds, and votes are fractions.

    Raises:
        FileNotFoundError: The completed CSV does not exist.
        ValueError: A numeric result column contains nonnumeric text.
    """
    _, directory = _paths(repository_root, processed_dir)
    fields, rows = _read_classifications(directory / CLASSIFICATIONS_FILENAME)
    results = pd.DataFrame(rows, columns=fields)
    for column in results.columns.intersection(_NUMERIC_CLASSIFICATION_COLUMNS):
        results[column] = pd.to_numeric(
            results[column].replace({"": np.nan, "NaN": np.nan, "nan": np.nan})
        )
    return results


def _validate_classifications(dataset, rows):
    units = {unit.unit_id: unit for unit in dataset.units}
    keys = [(row["unit_id"], row["phase"]) for row in rows]
    expected = {(unit_id, phase) for unit_id in units for phase in ("learn", "recog")}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Existing classification cohort differs from raw data; choose another processed_dir")
    for row in rows:
        unit = units[row["unit_id"]]
        matches = row.get("source_file_sha256") == unit.source_file_sha256
        matches &= row.get("brain_area", unit.brain_area) == unit.brain_area
        matches &= row.get("data_warnings", "|".join(unit.data_warnings)) == "|".join(unit.data_warnings)
        for name, value in (("original_cluster_id", unit.original_cluster_id),
                            ("brain_area_code", unit.brain_area_code)):
            if name in row:
                try:
                    actual = float(row[name]) if row[name] else np.nan
                    wanted = float(value) if value is not None else np.nan
                    matches &= actual == wanted or (np.isnan(actual) and np.isnan(wanted))
                except ValueError:
                    matches = False
        if not matches:
            raise ValueError(f"Existing classification does not match raw unit {unit.unit_id}; choose another processed_dir")
        if not (row.get("classification_input_sha256") or row.get("prepared_mat_sha256")):
            raise ValueError("Existing classification lacks its input hash; choose another processed_dir")


def prepare(raw_dir=None, processed_dir=None, *, repository_root=None) -> Path:
    """Read raw data and save a prepared MAT under data/proceed/faraut.

    Preparation normalizes representation, joins records, and records warnings;
    it does not run MATLAB or assign new labels. If an existing classification
    belongs to these same raw units, retain its predictions and original run
    identity and refresh only its current-cache path/hash. Mismatching labels
    abort before either artifact is replaced; use a separate output directory.
    """
    repo, directory = _paths(repository_root, processed_dir)
    dataset = load_raw(raw_dir, repository_root=repo)
    labels = directory / CLASSIFICATIONS_FILENAME
    fields, rows = _read_classifications(labels) if labels.is_file() else ([], [])
    if rows:
        _validate_classifications(dataset, rows)
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(suffix=".mat", dir=directory)
    os.close(descriptor)
    temporary = Path(name)
    temporary_csv = None
    output = directory / UNITS_FILENAME
    try:
        export_faraut_mat(dataset, temporary)
        if rows:
            digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            for name in ("prepared_mat_file", "prepared_mat_sha256", "classification_input_sha256"):
                if name not in fields:
                    fields.append(name)
            units = {unit.unit_id: unit for unit in dataset.units}
            for row in rows:
                row["classification_input_sha256"] = (row.get("classification_input_sha256")
                                                       or row["prepared_mat_sha256"])
                row["prepared_mat_file"] = _relative_path(output, repo)
                row["prepared_mat_sha256"] = digest
                if "source_file" in row:
                    row["source_file"] = units[row["unit_id"]].source_file
            descriptor, name = tempfile.mkstemp(suffix=".csv", dir=directory)
            temporary_csv = Path(name)
            with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        temporary.replace(output)
        if temporary_csv is not None:
            temporary_csv.replace(labels)
    finally:
        temporary.unlink(missing_ok=True)
        if temporary_csv is not None:
            temporary_csv.unlink(missing_ok=True)
    return output


def main():
    parser = argparse.ArgumentParser(description="Prepare Faraut raw data in data/proceed/faraut")
    parser.add_argument("--raw-dir", type=Path, help="Raw release directory; defaults to data/raw/Human/Faraut...")
    parser.add_argument("--processed-dir", type=Path, help="Output folder; defaults to data/proceed/faraut")
    parser.add_argument("--repository-root", type=Path, help="Repository root; normally detected")
    args = parser.parse_args()
    output = prepare(args.raw_dir, args.processed_dir, repository_root=args.repository_root)
    print(f"Prepared Faraut data: {output}")
