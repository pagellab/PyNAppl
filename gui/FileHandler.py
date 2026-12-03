__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import os
from pathlib import Path

import numpy as np
import tempfile

from data_processing.pypore import Pyporedata


def safe_path_list(paths):
    """Normalize file paths from lists, numpy arrays, or single path values."""
    if paths is None:
        return []
    if isinstance(paths, (str, os.PathLike)):
        return [str(paths)]
    try:
        return [str(path) for path in list(paths) if str(path)]
    except TypeError:
        text = str(paths)
        return [text] if text else []


def resolve_event_step_plots_dir(source_paths, *, subdir="event_detection_steps"):
    """Return the output directory used for per-event detection step plots."""
    paths = safe_path_list(source_paths)
    if paths:
        base = Path(paths[0]).resolve().parent
    else:
        base = Path.home() / "PyNAppl"
    return (base / subdir).resolve()


def get_processing_parameters(self) -> dict | None:
    """
    Read decimation, filter, and adaptive-threshold fields from the main window.

    Returns
    -------
    dict or None
        Parameter keys understood by ``Pyporedata.resampleDecimate`` /
        ``determine_thresholds``, or ``None`` when inputs are non-numeric.
    """
    try:
        decimationFactor = int(self.decimation_input.text() or 50)
        f_pass_kHz = float(self.lowpass_input.text() or 100)
        min_blockage_ratio = float(self.blockage_input.text() or 5) / 100
        deviation_sigma = float(self.deviation_input.text() or 2)
    except ValueError:
        self.console.append("Invalid input values — please check.")
        return None
    return {
        "decimationFactor": decimationFactor,
        "f_pass_kHz": f_pass_kHz,
        "min_blockage_ratio": min_blockage_ratio,
        "deviation_sigma": deviation_sigma,
    }

def extract_short_name(path):
    """
    Return the trailing timestamp token from a Chimera ``.log`` filename.

    Example: ``3_dsDNA-4nM_4M-LiCl_400mV_20250305_160658.log`` → ``\"160658\"``.
    """
    filename = os.path.basename(path)
    parts = filename.split("_")
    if parts and parts[-1].endswith(".log"):
        timestamp = parts[-1].replace(".log", "")
        return timestamp
    return filename  # fallback: no recognizable timestamp suffix



def refresh_lists(self):
    """Refresh active/inactive QListWidgets from the controller's sets."""
    self.loaded_files_list.clear()
    self.removed_files_list.clear()

    self.loaded_files_list.addItems(sorted(self.active_files))
    self.removed_files_list.addItems(sorted(self.inactive_files))

def _compute_resampled_file_edges(pyporedata):
    """Compute per-file index edges for `pyporedata.resampled`."""
    settings = getattr(pyporedata, "resample_settings", None)
    if not isinstance(settings, dict):
        return None
    decimation_factor = settings.get("decimationFactor")
    if decimation_factor is None or decimation_factor <= 0:
        return None

    sample_rate_res = float(pyporedata.sampleRate) / float(decimation_factor)
    edges = [0]
    acc = 0.0
    for length_seconds in pyporedata.file_lengths:
        acc += float(length_seconds) * sample_rate_res
        edges.append(int(round(acc)))
    if hasattr(pyporedata, "resampled") and pyporedata.resampled is not None:
        edges[-1] = len(pyporedata.resampled)
    return edges

def _attach_resampled_subset(source_data, target_data, selected_indices):
    """
    Copy the matching resampled slices from source_data to target_data.
    Keeps a cache of per-file resampled content to avoid re-resampling.
    """
    if (
        source_data is None
        or not hasattr(source_data, "resampled")
        or source_data.resampled is None
    ):
        return

    settings = getattr(source_data, "resample_settings", None)
    if not isinstance(settings, dict):
        return

    res_edges = _compute_resampled_file_edges(source_data)
    if not res_edges:
        return

    if not selected_indices:
        target_data.resampled = None
        target_data.resample_settings = dict(settings)
        return

    contiguous = (selected_indices[-1] - selected_indices[0] + 1) == len(selected_indices)
    if contiguous:
        start = res_edges[selected_indices[0]]
        end = res_edges[selected_indices[-1] + 1]
        target_data.resampled = source_data.resampled[start:end]
    elif len(selected_indices) == 1:
        i = selected_indices[0]
        target_data.resampled = source_data.resampled[res_edges[i] : res_edges[i + 1]]
    else:
        chunks = [
            np.asarray(source_data.resampled[res_edges[i] : res_edges[i + 1]])
            for i in selected_indices
        ]
        target_data.resampled = np.concatenate(chunks) if chunks else np.asarray([])

    target_data.resample_settings = dict(settings)

def extract_active_pyporedata_by_indices(full_data, active_indices):
    """Build a new Pyporedata object containing files from active_indices."""
    if full_data is None:
        return None
    if active_indices is None:
        return None
    if len(active_indices) == 0:
        return None

    # If all files are active (and in original order), return the original object.
    if active_indices == list(range(len(full_data.files))):
        return full_data

    active_files = []
    active_lengths = []
    active_edges = []
    active_raw_parts = []
    offset = 0

    for i in active_indices:
        start, end = full_data.file_edges[i]
        segment = full_data.data[start:end]
        length = end - start

        active_raw_parts.append(segment)
        active_files.append(full_data.files[i])
        active_lengths.append(length)
        active_edges.append((offset, offset + length))

        offset += length

    if not active_raw_parts:
        return None
    contiguous = (active_indices[-1] - active_indices[0] + 1) == len(active_indices)
    total_points = int(sum(end - start for start, end in (full_data.file_edges[i] for i in active_indices)))
    if contiguous:
        start = full_data.file_edges[active_indices[0]][0]
        end = full_data.file_edges[active_indices[-1]][1]
        active_data = full_data.data[start:end]
    elif len(active_raw_parts) == 1:
        active_data = active_raw_parts[0]
    else:
        # For very large non-contiguous selections, avoid huge in-RAM concatenate.
        # Build a disk-backed memmap buffer instead.
        use_memmap = total_points * 4 >= 1 * 1024**3  # >= 1 GiB float32 equivalent
        if use_memmap:
            tmp = tempfile.NamedTemporaryFile(prefix="pynappl_active_", suffix=".bin", delete=False)
            active_data = np.memmap(tmp.name, dtype="float32", mode="w+", shape=(total_points,))
            cursor = 0
            for part in active_raw_parts:
                part_arr = np.asarray(part, dtype="float32")
                n = len(part_arr)
                active_data[cursor:cursor + n] = part_arr
                cursor += n
            # Keep temp file metadata attached so object stays inspectable/debuggable.
            memmap_temp_path = tmp.name
            tmp.close()
        else:
            active_data = np.concatenate(active_raw_parts)
    active_lengths = np.asarray(active_lengths) / full_data.sampleRate

    pp = Pyporedata(
        files=active_files,
        file_lengths=active_lengths,
        file_edges=active_edges,
        biasVoltage=full_data.biasVoltage,
        sampleRate=full_data.sampleRate,
        data=active_data,
        closedloop_gain=full_data.closedloop_gain,
        unit=full_data.unit,
    )
    # Keep active-subset data consistent with the current selection by forcing
    # a fresh resample step later in the workflow (no reused resampled slices).
    if "memmap_temp_path" in locals():
        pp.register_temp_file(memmap_temp_path)
    return pp


def extract_active_pyporedata(full_data, active_filenames):
    """Build a new Pyporedata object that contains only active files."""

    raw_shorts = [extract_short_name(f) for f in full_data.files]
    active_filename_set = set(active_filenames)
    active_indices = [
        i for i, short_name in enumerate(raw_shorts)
        if short_name in active_filename_set
    ]
    return extract_active_pyporedata_by_indices(full_data, active_indices)


def extract_preview_pyporedata(full_data, max_files=10):
    """Create a preview dataset that contains only the first max_files files."""

    if full_data is None:
        return None

    n_files = min(max_files, len(full_data.files))
    if n_files == 0:
        return None

    preview_files = full_data.files[:n_files]
    preview_file_lengths = np.asarray(full_data.file_lengths[:n_files])
    preview_original_edges = full_data.file_edges[:n_files]

    data_start = preview_original_edges[0][0]
    data_end = preview_original_edges[-1][1]
    preview_data = full_data.data[data_start:data_end]

    preview_edges = []
    offset = 0

    for start, end in preview_original_edges:
        length = end - start
        preview_edges.append((offset, offset + length))
        offset += length

    preview_pp = Pyporedata(
        files=preview_files,
        file_lengths=preview_file_lengths,
        file_edges=preview_edges,
        biasVoltage=full_data.biasVoltage,
        sampleRate=full_data.sampleRate,
        data=preview_data,
        closedloop_gain=full_data.closedloop_gain,
        unit=full_data.unit,
    )
    _attach_resampled_subset(full_data, preview_pp, list(range(n_files)))
    return preview_pp
