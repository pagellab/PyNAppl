#!/usr/bin/env python
"""Scripts for loading nanopore data from different amplifier data"""

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"




import concurrent.futures
import tempfile
import threading
import time
from multiprocessing import cpu_count
from os.path import splitext

import numpy as np

from data_processing.pypore import Pyporedata
from utils.Utils import parse_memlimit

from fileimport.abf import AbfDataCount, AbfSamplerate, ImportAbfRaw
from fileimport.chimera import ChimeraDataCount, ChimeraSamplerate, ImportChimeraRaw


def countDataPoints(fileList, sum_=True):
    """
    Count samples per file (or total) based on the first file's extension.

    Parameters
    ----------
    fileList : str or list of str
        One or more paths; all must share the same extension.
    sum_ : bool, default True
        If True, return the total count across files; if False, return a list of
        per-file counts in input order.

    Returns
    -------
    int or ndarray
        Total points when ``sum_`` is True; otherwise per-file counts.

    Raises
    ------
    ValueError
        If the list is empty or the extension is unsupported.
    """
    if isinstance(fileList, str):
        fileList = [fileList]
    if not fileList:
        raise ValueError("No files provided for data point counting.")

    _, ext = splitext(fileList[0])
    match ext.lower():
        case ".abf" | ".abf1":
            return AbfDataCount(fileList, sum_=sum_)
        case ".log":
            return ChimeraDataCount(fileList, sum_=sum_)
        case _:
            raise ValueError(f"Unsupported file extension: {ext}")


def getSamplerate(fileList):
    """
    Return the acquisition sample rate inferred from the first path's extension.

    Parameters
    ----------
    fileList : str or list of str
        Non-empty list of paths sharing one extension (``.log`` or ``.abf``).

    Returns
    -------
    float
        Samples per second reported by the vendor-specific loader.

    Raises
    ------
    ValueError
        If the list is empty or the extension is unsupported.
    """

    if type(fileList) is str:
        fileList = [fileList]

    if not fileList:
        raise ValueError("No files provided to determine sample rate.")

    _, ext = splitext(fileList[0])
    match ext.lower():
        case ".abf" | ".abf1":
            return AbfSamplerate(fileList)
        case ".log":
            return ChimeraSamplerate(fileList)
        case _:
            raise ValueError(f"Unsupported file extension: {ext}")


def loadRawFile(file, invert="auto"):
    """
    Load a single recording and return the vendor-specific metadata dict.

    Parameters
    ----------
    file : str
        Path to one ``.log`` (Chimera) or ``.abf`` file.
    invert : bool or ``\"auto\"``, default ``\"auto\"``
        Passed through to the concrete importer for sign correction.

    Returns
    -------
    dict
        Must include ``sweepData``, ``biasVoltage``, ``sampleRate``,
        ``closedloop_gain``, and ``unit`` keys compatible with ``Pyporedata``.

    Raises
    ------
    ValueError
        If the extension is unsupported.
    """

    _, ext = splitext(file)
    match ext.lower():
        case ".abf" | ".abf1":
            return ImportAbfRaw(file, invert=invert)
        case ".log":
            return ImportChimeraRaw(file, invert=invert)
        case _:
            raise ValueError(f"Unsupported file extension: {ext}")


def loadFilesParallel(
    fileList,
    invert="auto",
    verbose=False,
    memlimit="100M",
    cores=0,
    progress_callback=None,
    log_callback=None,
    preview_callback=None,
    preview_file_count=10,
    preview_wait_callback=None,
):
    """
    Load many recordings into one concatenated ``Pyporedata`` (RAM or memmap).

    Counts samples first, allocates a contiguous float32 buffer (or temp-backed
    memmap when over ``mem``), loads files serially or with a thread pool, and
    optionally emits an early preview dataset to the GUI.

    Parameters
    ----------
    fileList : str or list of str
        Paths sharing the same extension.
    invert : str or bool, default ``\"auto\"``
        Sign handling forwarded to ``loadRawFile``.
    verbose : bool
        Print timing / per-file status when no ``log_callback`` is supplied.
    memlimit : str or int
        Parsed by ``parse_memlimit``; beyond this size a ``np.memmap`` file is used.
    cores : int
        Worker threads; ``0`` means ``cpu_count()`` capped by file count.
    progress_callback : callable, optional
        Receives integer percent complete while filling ``raw``.
    log_callback : callable, optional
        Receives human-readable timing strings when ``verbose`` is True.
    preview_callback : callable, optional
        Invoked once with a ``Pyporedata`` built from the first ``preview_file_count`` files.
    preview_file_count : int
        Number of leading files that must be present before preview fires.
    preview_wait_callback : callable, optional
        If set, called immediately after ``preview_callback`` (UI barrier hook).

    Returns
    -------
    Pyporedata
        Concatenated experiment with ``file_edges`` aligned to ``raw``.
    """

    if type(fileList) is str:
        fileList = [fileList]
    if not fileList:
        raise ValueError("No files provided for loading.")

    t0 = time.perf_counter()
    if verbose and log_callback:
        log_callback("Counting data points...")
    datapoint_list = countDataPoints(fileList, sum_=False)
    t_count_done = time.perf_counter()

    datapoint_list = np.asarray([0] + datapoint_list, dtype="int64")
    datapoints = datapoint_list.sum()

    if verbose and log_callback:
        log_callback(f"Counting data points: {datapoints}")

    # data is stored as 32 bit float and reserves 4 bytes per datapoint.
    # if memory limit is exceeded, data should be loaded to an external temp file to
    # reduce RAM load

    if datapoints * 4 > parse_memlimit(memlimit):
        temp_raw = tempfile.NamedTemporaryFile()
        if verbose and log_callback:
            log_callback(
                f"expected size of data in memory: {datapoints * 4:,} Byte\nSaving data to temporary file: {temp_raw.name}"
            )

        raw = np.memmap(temp_raw, dtype="float32", mode="w+", shape=(datapoints,))
    else:
        raw = np.empty(datapoints)
    file_starts = np.cumsum(datapoint_list[:-1])
    file_ends = file_starts + datapoint_list[1]
    file_edges = list(zip(file_starts, file_ends))

    start_ids = np.cumsum(datapoint_list)[:-1]
    stop_ids = np.cumsum(datapoint_list)[1:]

    first_out = loadRawFile(fileList[0], invert=invert)
    raw[start_ids[0] : stop_ids[0]] = first_out["sweepData"]
    t_first_loaded = time.perf_counter()

    preview_n = max(1, min(int(preview_file_count), len(fileList)))
    loaded_indices = {0}
    preview_emitted = False

    # Build a lightweight ``Pyporedata`` spanning only the first ``preview_n`` files.
    def build_preview_data():
        preview_files = fileList[:preview_n]
        preview_file_lengths = datapoint_list[1 : preview_n + 1] / first_out["sampleRate"]
        preview_edges = file_edges[:preview_n]
        preview_end = preview_edges[-1][1]
        preview_signal = raw[:preview_end]
        return Pyporedata(
            files=preview_files,
            file_lengths=preview_file_lengths,
            file_edges=preview_edges,
            biasVoltage=first_out["biasVoltage"],
            sampleRate=first_out["sampleRate"],
            data=preview_signal,
            closedloop_gain=first_out["closedloop_gain"],
            unit=first_out["unit"],
        )

    # Fire ``preview_callback`` once all preview-range files have been written into ``raw``.
    def emit_preview_if_ready():
        nonlocal preview_emitted
        if preview_emitted or preview_callback is None:
            return
        if all(idx in loaded_indices for idx in range(preview_n)):
            preview_emitted = True
            preview_callback(build_preview_data())
            if preview_wait_callback is not None:
                preview_wait_callback()

    if not cores:
        cpus = cpu_count()
    else:
        cpus = cores
    cpus = max(1, min(cpus, len(fileList)))
    if verbose:
        print(f"Loading {len(fileList)} file(s).")
        print(f"Using {cpus} core(s).")
        start_time = time.time()

    ###############################################################################################################
    #                                                                                                             #
    #      @@@@@@@@@@@@@                                                                                          #
    #     @@@@@@@@@@@@@@@    @@@@@@    @@@@@@@@@@      *@@@@@@   @@@@@@@    @@@@@@@    @@@@@@@@@@ @@@@@@@         #
    #    %@@@@@@@@@@@@@@@   @@@@@@@   @@@@@@@@@@@@@   @@@@@@@    @@@@@@    @@@@@@@    @@@@@@@@@@ @@@@@@@          #
    #    @@@@@@@   @@@@@   @@@@@@@@   @@@@@@@@@@@@@  @@@@@@@@   @@@@@@     @@@@@@    @@@@@@@@@@ ,@@@@@@           #
    #   @@@@@@@(@@@@@@   @@@@@@@@@*  @@@@@@  @@@@  &@@@@@@@@@  @@@@@@     @@@@@@    /@@@@@@@@@  @@@@@@            #
    #  @@@@@@@@@@@      @@@  @@@@@  @@@@@@@@@@    @@@  @@@@@  &@@@@@     @@@@@@     @@@@@&     @@@@@@             #
    # @@@@@@@         @@@@@@@@@@@@ @@@@@@ @@@@@ %@@@@@@@@@@@  @@@@@@@@@ @@@@@@@@@@ @@@@@@@@@  @@@@@@@@@%          #
    #                                                                                                             #
    ###############################################################################################################

    # Load one file slice into the shared ``raw``/memmap buffer (thread entry point).
    def load_worker(file, start_id, stop_id, target, invert, verbose):
        """
        Worker that loads ``file`` and writes ``sweepData`` into ``target[start:stop]``.

        Parameters
        ----------
        file : str
            Path passed to ``loadRawFile``.
        start_id, stop_id : int
            Half-open slice indices inside ``target``.
        target : ndarray or memmap
            Shared output buffer for all files.
        invert : str or bool
            Sign handling forwarded to ``loadRawFile``.
        verbose : bool
            Prints a short status line when True.
        """

        out = loadRawFile(file, invert=invert)

        target[start_id:stop_id] = out["sweepData"]
        if verbose:
            print(f"loaded file {file}", end="\r")

    ###############################################################################################################
    #                                                                                                             #
    ###############################################################################################################

    if cpus == 1:  # Serial loading
        ##### serial execution #####
        emit_preview_if_ready()
        if progress_callback:
            progress_callback(int((1 / len(fileList)) * 100))

        for i, file in enumerate(fileList[1:], start=1):
            load_worker(file, start_ids[i], stop_ids[i], raw, invert, verbose)
            loaded_indices.add(i)
            emit_preview_if_ready()
            if progress_callback:
                percent = int((i + 1) / len(fileList) * 100)
                progress_callback(percent)
        if verbose:
            print()
            print(f"single thread: {time.time() - start_time:.3f}s")

    else:  # Parallel loading
        ##### parallel execution #####
        completed = 1
        lock = threading.Lock()

        if progress_callback:
            progress_callback(int((completed / len(fileList)) * 100))

        # Wrap ``load_worker`` to update progress and preview state under a lock.
        def wrapped_worker(file_idx, file, start_id, stop_id, target, invert, verbose):
            nonlocal completed
            load_worker(file, start_id, stop_id, target, invert, verbose)
            with lock:
                loaded_indices.add(file_idx)
                emit_preview_if_ready()
                completed += 1
                if progress_callback:
                    percent = int(completed / len(fileList) * 100)
                    progress_callback(percent)

        with concurrent.futures.ThreadPoolExecutor(cpus) as executor:
            for i, file in enumerate(fileList[1:], start=1):
                executor.submit(
                    wrapped_worker,
                    i,
                    file,
                    start_ids[i],
                    stop_ids[i],
                    raw,
                    invert,
                    verbose,
                )

        if verbose:
            print()
            print(f"Loaded all data: {time.time() - start_time:.3f}s")

    if verbose and log_callback:
        t_end = time.perf_counter()
        log_callback(
            "Load timing [s] "
            f"count={t_count_done - t0:.3f}, "
            f"first_file={t_first_loaded - t_count_done:.3f}, "
            f"remaining={t_end - t_first_loaded:.3f}, "
            f"total={t_end - t0:.3f}"
        )

    return Pyporedata(
        files=fileList,
        file_lengths=datapoint_list[1:] / first_out["sampleRate"],
        file_edges=file_edges,
        biasVoltage=first_out["biasVoltage"],
        sampleRate=first_out["sampleRate"],
        data=raw,
        closedloop_gain=first_out["closedloop_gain"],
        unit=first_out["unit"],
    )
