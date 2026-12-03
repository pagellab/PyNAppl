__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import numpy as np


def _sum_and_count(arrays):
    """
    Aggregate sum and element count over many 1D arrays without concatenating them.

    Parameters
    ----------
    arrays : iterable of ndarray
        One-dimensional chunks; empty arrays are skipped.

    Returns
    -------
    total_sum : float
        Sum of all elements.
    total_count : int
        Number of elements summed.
    """
    total_sum = 0.0
    total_count = 0
    for arr in arrays:
        if arr.size == 0:
            continue
        total_sum += float(np.sum(arr, dtype=np.float64))
        total_count += int(arr.size)
    return total_sum, total_count


def _population_std_streaming(arrays):
    """
    Population standard deviation (ddof=0) merged from chunked 1D arrays.

    Uses Welford-style merging of per-chunk mean and sum of squared deviations
    so memory stays proportional to chunk size, not total length.

    Parameters
    ----------
    arrays : iterable of ndarray
        One-dimensional chunks; empty arrays are skipped.

    Returns
    -------
    float
        Standard deviation of the combined population, or 0.0 if no samples.
    """
    n_total = 0
    mean = 0.0
    m2 = 0.0

    for arr in arrays:
        if arr.size == 0:
            continue

        n_chunk = int(arr.size)
        chunk_mean = float(np.mean(arr, dtype=np.float64))
        # population variance * n for this chunk
        chunk_m2 = float(np.var(arr, dtype=np.float64) * n_chunk)

        if n_total == 0:
            n_total = n_chunk
            mean = chunk_mean
            m2 = chunk_m2
            continue

        delta = chunk_mean - mean
        new_total = n_total + n_chunk
        mean += delta * (n_chunk / new_total)
        m2 += chunk_m2 + (delta * delta) * (n_total * n_chunk / new_total)
        n_total = new_total

    if n_total == 0:
        return 0.0
    return float(np.sqrt(m2 / n_total))


def compute_resampled_edges(pyporedata):
    """
    Build index boundaries of each file within the concatenated resampled trace.

    Parameters
    ----------
    pyporedata : Pyporedata
        Must expose ``resampled``, ``file_lengths``, ``sampleRate``, and
        ``resample_settings`` with a valid ``decimationFactor``.

    Returns
    -------
    list of int
        Length ``len(files) + 1``; slice ``resampled[edges[i]:edges[i+1]]`` is
        file ``i``. Last edge is clamped to ``len(resampled)``.

    Raises
    ------
    ValueError
        If resampled data, settings, or decimation factor are missing or invalid.
    """

    if not hasattr(pyporedata, "resampled") or pyporedata.resampled is None:
        raise ValueError("Resampled data is missing.")

    if not hasattr(pyporedata, "resample_settings"):
        raise ValueError("Resample settings are missing.")

    settings = pyporedata.resample_settings
    if not isinstance(settings, dict):
        raise ValueError("Resample settings are invalid.")

    decimation_factor = settings.get("decimationFactor")
    if decimation_factor is None or decimation_factor <= 0:
        raise ValueError("Decimation factor is invalid.")

    sr_res = pyporedata.sampleRate / decimation_factor

    edges = [0]
    acc = 0.0

    for length_seconds in pyporedata.file_lengths:
        acc += float(length_seconds) * sr_res
        edges.append(int(round(acc)))

    edges[-1] = len(pyporedata.resampled)
    return edges


def run_baseline_qc(
    pyporedata,
    negative_threshold,
    mean_threshold,
    std_threshold,
    progress_callback=None,
):
    """
    Two-phase quality control on concatenated multi-file data.

    Phase 1 flags files with any raw sample below ``negative_threshold``.
    Phase 2 compares per-file mean (raw) and resampled noise (std) against
    globals computed only from phase-1-clean files.

    Parameters
    ----------
    pyporedata : Pyporedata
        Active dataset; ``resampled`` must already exist (same decimation as UI).
    negative_threshold : float
        Raw current threshold (same unit as ``pyporedata.data``); any dip below
        flags the file (e.g. spike / loss of pore).
    mean_threshold : float
        Relative deviation of per-file mean from ``mean_global`` above which the
        file is flagged (ratio, not percent).
    std_threshold : float
        Ratio of per-file resampled std to ``std_global`` above which the file is
        flagged when ``std_global`` is not tiny; special-case logic applies when
        ``std_global < 0.75``.
    progress_callback : callable, optional
        If set, called with an int percent in ``[5, 95]`` during the two phases.

    Returns
    -------
    dict
        ``flagged_files`` : list of str paths needing review.
        ``file_results`` : list of per-file dicts with keys including ``index``,
        ``is_flagged``, ``severity`` (``\"red\"`` / ``\"yellow\"``), ``reason``,
        statistics, and time span ``start`` / ``end`` in seconds.
        ``mean_global``, ``std_global`` : floats or ``None`` if nothing passed
        phase 1.

    Raises
    ------
    ValueError
        If ``pyporedata`` is None or ``resampled`` is missing.
    """

    if pyporedata is None:
        raise ValueError("Active data is missing.")

    if not hasattr(pyporedata, "resampled") or pyporedata.resampled is None:
        raise ValueError("Active data must be resampled before QC.")

    res_edges = compute_resampled_edges(pyporedata)

    file_results = []
    phase1_clean_indices = []

    cumulative_time = np.cumsum(pyporedata.file_lengths)
    file_start_times = np.concatenate(([0.0], cumulative_time[:-1]))
    file_end_times = cumulative_time

    total_files = max(1, len(pyporedata.files))

    # Phase 1
    for i, file_path in enumerate(pyporedata.files):
        start_raw, end_raw = pyporedata.file_edges[i]
        raw = pyporedata.data[start_raw:end_raw]

        is_negative_spike = np.any(raw < negative_threshold)

        result = {
            "file_path": file_path,
            "index": i,
            "is_flagged": False,
            "severity": None,
            "reason": "",
            "mean_file": None,
            "std_file": None,
            "mean_global": None,
            "std_global": None,
            "std_ratio": None,
            "start": float(file_start_times[i]),
            "end": float(file_end_times[i]),
        }

        if is_negative_spike:
            result["is_flagged"] = True
            result["severity"] = "red"
            result["reason"] = "negative spike"
        else:
            phase1_clean_indices.append(i)

        file_results.append(result)
        if progress_callback:
            # Phase 1 maps to 5..45
            progress_callback(5 + int(((i + 1) / total_files) * 40))

    if not phase1_clean_indices:
        return {
            "flagged_files": [r["file_path"] for r in file_results if r["is_flagged"]],
            "file_results": file_results,
            "mean_global": None,
            "std_global": None,
        }

    # Build global clean statistics over the full phase-1-clean measurement,
    # without materializing one giant concatenated array.
    raw_clean_iter = (
        pyporedata.data[pyporedata.file_edges[i][0] : pyporedata.file_edges[i][1]]
        for i in phase1_clean_indices
    )
    raw_sum, raw_count = _sum_and_count(raw_clean_iter)
    mean_global = float(raw_sum / raw_count) if raw_count > 0 else 0.0

    res_clean_iter = (
        pyporedata.resampled[res_edges[i] : res_edges[i + 1]]
        for i in phase1_clean_indices
    )
    std_global = _population_std_streaming(res_clean_iter)
    if progress_callback:
        progress_callback(55)

    # Phase 2
    clean_total = max(1, len(phase1_clean_indices))
    for clean_i, i in enumerate(phase1_clean_indices):
        result = file_results[i]

        start_raw, end_raw = pyporedata.file_edges[i]
        raw = pyporedata.data[start_raw:end_raw]

        start_res, end_res = res_edges[i], res_edges[i + 1]
        res = pyporedata.resampled[start_res:end_res]

        if res.size == 0:
            result["is_flagged"] = True
            result["severity"] = "red"
            result["reason"] = "empty resampled slice"
            result["mean_global"] = mean_global
            result["std_global"] = std_global
            continue

        mean_file = float(np.mean(raw))
        std_file = float(np.std(res))

        if mean_global == 0:
            mean_deviation_fraction = 0.0
            cond_mean = False
        else:
            mean_deviation_fraction = abs((mean_file - mean_global) / mean_global)
            cond_mean = mean_deviation_fraction > mean_threshold

        if std_global < 0.75:
            if std_global == 0:
                cond_std = std_file > 0.75
                std_ratio = None
            else:
                std_ratio = std_file / std_global
                cond_std = std_ratio > std_threshold
        else:
            std_ratio = std_file / std_global if std_global != 0 else None
            cond_std = std_file > 0.75

        result["mean_file"] = mean_file
        result["std_file"] = std_file
        result["mean_global"] = mean_global
        result["std_global"] = std_global
        result["std_ratio"] = std_ratio

        reasons = []
        if cond_mean:
            reasons.append("mean deviation")
        if cond_std:
            reasons.append("high noise")

        if reasons:
            result["is_flagged"] = True
            result["severity"] = "yellow"
            result["reason"] = "; ".join(reasons)

        if progress_callback:
            # Phase 2 maps to 55..95
            progress_callback(55 + int(((clean_i + 1) / clean_total) * 40))

    flagged_files = [r["file_path"] for r in file_results if r["is_flagged"]]

    return {
        "flagged_files": flagged_files,
        "file_results": file_results,
        "mean_global": mean_global,
        "std_global": std_global,
    }

