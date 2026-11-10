"""Read the Faraut recognition-memory release independently of MATLAB.

The loader preserves source values for Python analysis. Optional MATLAB export
supports reproduction of the completed classification. Waveform ``clust``
fields use original cluster IDs, not released unit IDs in ``spikes`` column 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.io import loadmat, savemat

AREA_NAMES = {1: "right_hippocampus", 2: "left_hippocampus",
              3: "right_amygdala", 4: "left_amygdala"}
Record = dict[str, Any]


@dataclass
class FarautUnit:
    """One released unit; arrays retain source ordering and numerical values."""

    unit_id: str
    session: str
    task: str
    channel: int
    released_unit_id: int
    original_cluster_id: int | None
    original_cluster_ids: tuple[int, ...]
    spike_records: np.ndarray
    mean_waveform_learn: np.ndarray
    mean_waveform_recog: np.ndarray
    waveform_records_learn: tuple[Record, ...]
    waveform_records_recog: tuple[Record, ...]
    anatomy_records: np.ndarray
    brain_area_code: float
    brain_area: str
    quality_records: tuple[Record, ...]
    snr: float
    isolation_distance: float
    source_file: str
    source_file_sha256: str
    data_warnings: tuple[str, ...]

    @property
    def spike_times_us(self) -> np.ndarray:
        """Absolute source timestamps, including any duplicates or disorder."""
        return self.spike_records[:, 2]

    @property
    def spike_times_s(self) -> np.ndarray:
        """Seconds on the same recording clock, without resetting time zero."""
        return self.spike_times_us / 1_000_000.0


@dataclass
class FarautDataset:
    units: list[FarautUnit]
    release_dir: Path
    source_file_count: int
    repository_root: Path
    waveform_sampling_rate_hz: int = 100_000
    waveform_amplitude_unit: str = "uV"
    schema_version: str = "1.1"


def _repository_root(release_dir: Path) -> Path:
    for start in (release_dir, Path.cwd(), Path(__file__).parent):
        for candidate in (start, *start.parents):
            if (candidate / ".git").exists():
                return candidate.resolve()
    raise ValueError("Cannot detect the working repository; pass repository_root explicitly")


def _relative_path(path: str | Path, repository_root: Path) -> str:
    path = Path(path)
    if path.is_absolute():
        path = Path(os.path.relpath(path, repository_root))
    return path.as_posix()


def _records(value: Any) -> tuple[Record, ...]:
    if isinstance(value, dict):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    array = np.asarray(value)
    if array.size == 0:
        return ()
    if array.dtype == object and all(isinstance(x, dict) for x in array.flat):
        return tuple(array.flat)
    raise ValueError("Expected a MATLAB struct array")


def _matching(records: tuple[Record, ...], cluster_ids: tuple[int, ...]) -> tuple[Record, ...]:
    return tuple(record for record in records
                 if float(record["clust"]) in cluster_ids)


def _waveform(records: tuple[Record, ...], phase: str, warnings: list[str]) -> np.ndarray:
    if len(records) != 1:
        warnings.append(("missing_" if not records else "ambiguous_") + "waveform_" + phase)
        return np.empty(0, dtype=float)
    # simplify_cells already gives real MATLAB vectors a one-dimensional view.
    # Preserve malformed matrices and complex values for downstream rejection.
    wave = np.array(records[0]["m_waveform"], copy=True)
    if wave.ndim == 0:
        wave = wave.reshape(1)  # Retain a scalar placeholder as a length-one vector.
    valid = (wave.ndim == 1 and wave.size == 256 and
             np.issubdtype(wave.dtype, np.number) and np.isrealobj(wave) and
             np.all(np.isfinite(wave)))
    if not valid:
        warnings.append("invalid_waveform_" + phase)
    return wave


def load_faraut(release_dir: str | Path, *, repository_root: str | Path | None = None) -> FarautDataset:
    """Load ``RecogMemory_MTL_release_v2`` and return complete unit records.

    ``release_dir`` is the directory containing ``Data/sorted`` and
    ``Data/events``. Source references are relative to ``repository_root``;
    by default it is detected from the release's ancestors, then the current
    directory, then this package's location. Runtime ``release_dir`` and
    ``repository_root`` remain resolved Paths, but only relative paths are saved.
    Missing or conflicting per-unit records are preserved and
    flagged. Unreadable channel files and malformed spike matrices raise an
    error with their source path rather than silently losing unknown units.
    """
    root = Path(release_dir).expanduser().resolve()
    repo = (Path(repository_root).expanduser().resolve() if repository_root is not None
            else _repository_root(root))
    sorted_dir = root / "Data" / "sorted"
    files = list(sorted_dir.glob("*/*/A*_cells.mat"))
    if not files:
        raise FileNotFoundError(f"No A*_cells.mat channel files found in {sorted_dir}")
    channel_pattern = re.compile(r"A(\d+)_cells\.mat\Z")
    files = [path for path in files if channel_pattern.fullmatch(path.name)]
    files.sort(key=lambda path: (path.parent.parent.name, path.parent.name,
                                int(channel_pattern.fullmatch(path.name)[1])))
    units = []
    anatomy_cache: dict[tuple[str, str], np.ndarray] = {}
    for source in files:
        session, task = source.parent.parent.name, source.parent.name
        channel = int(channel_pattern.fullmatch(source.name)[1])
        try:
            data = loadmat(source, simplify_cells=True)
            spikes = np.asarray(data["spikes"], dtype=float)
            if spikes.size == 0:
                continue
            spikes = np.atleast_2d(spikes)
            if spikes.shape[1] < 3 or not np.all(np.isfinite(spikes[:, :2])):
                raise ValueError("spikes must have finite unit/cluster IDs and at least three columns")
            if not np.all(spikes[:, :2] == np.floor(spikes[:, :2])):
                raise ValueError("unit and cluster IDs must be integers")
            phases = {phase: _records(data.get("meanWaveform_" + phase, []))
                      for phase in ("learn", "recog")}
            quality = _records(data.get("IsolDist_SNR", []))
        except Exception as error:
            raise ValueError(f"Cannot load channel file {source}: {error}") from error
        key = (session, task)
        if key not in anatomy_cache:
            anatomy_path = root / "Data/events" / session / task / "brainArea.mat"
            if anatomy_path.is_file():
                area = np.asarray(loadmat(anatomy_path, simplify_cells=True)["brainArea"], dtype=float)
                area = np.atleast_2d(area) if area.size else np.empty((0, 4))
                if area.shape[1] != 4:
                    raise ValueError(f"Expected four columns in {anatomy_path}")
                anatomy_cache[key] = area
            else:
                anatomy_cache[key] = np.empty((0, 4))
        all_anatomy = anatomy_cache[key]
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        for released_id in sorted(np.unique(spikes[:, 0]).astype(int)):
            rows = spikes[spikes[:, 0] == released_id].copy()
            cluster_ids = tuple(int(x) for x in np.unique(rows[:, 1]))
            original_id = cluster_ids[0] if len(cluster_ids) == 1 else None
            warnings: list[str] = []
            if original_id is None:
                warnings.append("ambiguous_original_cluster")
            times = rows[:, 2]
            if not np.all(np.isfinite(times)):
                warnings.append("nonfinite_spike_times")
            if np.any(np.diff(times) < 0):
                warnings.append("unsorted_spike_times")
            if np.unique(times).size != times.size:
                warnings.append("duplicate_spike_times")
            wave_records = {phase: _matching(phases[phase], cluster_ids) for phase in phases}
            waves = {phase: _waveform(wave_records[phase], phase, warnings) for phase in phases}
            matched_quality = _matching(quality, cluster_ids)
            snr = isolation = np.nan
            if not matched_quality:
                warnings.append("missing_quality")
            elif len(matched_quality) != 1 or original_id is None:
                warnings.append("ambiguous_quality")
            else:
                snr = float(matched_quality[0].get("SNR", np.nan))
                isolation = float(matched_quality[0].get("IsolDist", np.nan))
                if not np.isfinite(snr):
                    warnings.append("nonfinite_snr")
                if not np.isfinite(isolation):
                    warnings.append("nonfinite_isolation_distance")
            anatomy = all_anatomy[(all_anatomy[:, 0] == channel) &
                                 (all_anatomy[:, 1] == released_id)].copy()
            area_code = np.nan
            if len(anatomy) == 1:
                area_code = float(anatomy[0, 3])
                if original_id is None or anatomy[0, 2] != original_id:
                    warnings.append("anatomy_cluster_mismatch")
            else:
                warnings.append("missing_anatomy" if not len(anatomy) else "ambiguous_anatomy")
            area_name = AREA_NAMES.get(area_code, "unknown")
            if len(anatomy) == 1 and area_name == "unknown":
                warnings.append("unknown_brain_area")
            units.append(FarautUnit(
                unit_id=f"{session}/{task}/A{channel}/{released_id}", session=session,
                task=task, channel=channel, released_unit_id=int(released_id),
                original_cluster_id=original_id, original_cluster_ids=cluster_ids,
                spike_records=rows, mean_waveform_learn=waves["learn"],
                mean_waveform_recog=waves["recog"], waveform_records_learn=wave_records["learn"],
                waveform_records_recog=wave_records["recog"], anatomy_records=anatomy,
                brain_area_code=area_code, brain_area=area_name, quality_records=matched_quality,
                snr=snr, isolation_distance=isolation, source_file=_relative_path(source, repo),
                source_file_sha256=digest, data_warnings=tuple(warnings)))
    return FarautDataset(units, root, len(files), repo)


def _struct_array(records: list[Record] | tuple[Record, ...]) -> np.ndarray:
    if not records:
        return np.empty((0, 0))
    keys = list(dict.fromkeys(key for record in records for key in record))
    array = np.empty((1, len(records)), dtype=[(key, object) for key in keys])
    for index, record in enumerate(records):
        for key in keys:
            array[key][0, index] = record.get(key, np.empty((0, 0)))
    return array


def export_faraut_mat(dataset: FarautDataset, output_path: str | Path) -> None:
    """Export unit structs readable by ``classify_faraut.m`` and MATLAB ``load``."""
    rows = []
    for unit in dataset.units:
        record = dict(vars(unit))
        record["source_file"] = _relative_path(unit.source_file, dataset.repository_root)
        record["original_cluster_id"] = (unit.original_cluster_id
                                         if unit.original_cluster_id is not None else np.nan)
        record["original_cluster_ids"] = np.asarray(unit.original_cluster_ids, dtype=float)
        record["spike_times_us"] = unit.spike_times_us.reshape(-1, 1)
        for key in ("quality_records", "waveform_records_learn", "waveform_records_recog"):
            record[key] = _struct_array(record[key])
        record["data_warnings"] = np.asarray(unit.data_warnings, dtype=object).reshape(1, -1)
        rows.append(record)
    metadata = {
        "schema_version": dataset.schema_version,
        "release_dir": _relative_path(dataset.release_dir, dataset.repository_root),
        "path_base": "repository",
        "source_file_count": dataset.source_file_count,
        "unit_count": len(dataset.units),
        "waveform_sampling_rate_hz": dataset.waveform_sampling_rate_hz,
        "waveform_amplitude_unit": dataset.waveform_amplitude_unit,
        "spike_timestamp_unit": "us",
        "spike_timestamp_clock": "original_recording_clock",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    savemat(output, {"units": _struct_array(rows), "metadata": metadata},
            do_compression=True, long_field_names=True, oned_as="row")


