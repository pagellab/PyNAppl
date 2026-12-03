#!/usr/bin/env python
"""Scripts for loading nanopore data from the VC-100 amplifier data provided in
matlab format.
"""

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"

import concurrent.futures
import gc
import os
import tempfile
import warnings
from pathlib import Path
from multiprocessing import cpu_count

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, signal
from scipy.optimize import curve_fit

from utils.filter1d import (
    BesselFilterPSD,
    lowpass,
    lowpass_setup,
    quick_derivative_1d,
    pad_array_mean,
    tv1d_denoise,
    step_fit_trend,
)
from data_processing.event import Event, EventContainer
from utils.Utils import parse_memlimit
from plotting.plot import gauss
from plotting.event_detection_export import (
    DEFAULT_MAX_EVENTS,
    compute_shared_view,
    prepare_step_plots_output_dir,
    save_step1_find_edges_event_plots,
    save_step2_refine_edges_event_plots,
    save_step3_ssa_edges_event_plots,
)



class Pyporedata:
    """Class defining collected data for a single experiment on a current
    amplifier such as the CHIMERA VC-100
    ---------------------------------------------------------------------------

    Parameter
    ----------
    files: list of String
        list of log-files loaded for the experiment

    file_lengths: list of float
        length of each file in seconds

    biasVoltage: float
        bias Voltage applied across the membrane

    sampleRate: float
        sample rate of the current amplifier (for the VC-100 this is
        4.166.666 Hz)

    data: numpy ndarray of float
        current reading of the amplifier recorded with given samplerate

    closedloop_gain: float
        gain that was used to correct the data to the actual values of measured
        current

    unit: String
        unit of current (A or nA)

    """

    def __init__(
        self,
        files,
        file_lengths,
        file_edges,
        biasVoltage,
        sampleRate,
        data,
        closedloop_gain,
        unit,
    ):

        self.files = files
        self.file_lengths = file_lengths
        self.total_time = sum(file_lengths)
        self.file_edges = file_edges
        self.biasVoltage = biasVoltage
        self.sampleRate = sampleRate
        self.data = data
        self.resampled = data
        self.resample_settings = False
        self.size = len(data)
        self.closedloop_gain = closedloop_gain
        self.unit = unit
        self._owned_temp_files = []

    # Remember backing-store paths (e.g. memmap temp files) for later cleanup.
    def register_temp_file(self, path):
        if path and path not in self._owned_temp_files:
            self._owned_temp_files.append(path)

    # Release memmap views pointing at owned paths, delete files, and drop registry entries.
    def cleanup_temp_files(self):
        for path in list(self._owned_temp_files):
            delete_success = False
            try:
                # Detach ``arr`` from disk if it is a memmap backed by ``target_path``.
                def _release_if_matches(arr, target_path):
                    if not (isinstance(arr, np.memmap) and hasattr(arr, "filename")):
                        return arr
                    if os.path.abspath(str(arr.filename)) != os.path.abspath(target_path):
                        return arr
                    try:
                        arr.flush()
                    except Exception:
                        pass
                    try:
                        if hasattr(arr, "_mmap") and arr._mmap is not None:
                            arr._mmap.close()
                    except Exception:
                        pass
                    return None

                if isinstance(self.data, np.memmap) and hasattr(self.data, "filename"):
                    released = _release_if_matches(self.data, path)
                    if released is None:
                        self.data = np.asarray([], dtype="float32")
                if isinstance(self.resampled, np.memmap) and hasattr(self.resampled, "filename"):
                    released = _release_if_matches(self.resampled, path)
                    if released is None:
                        self.resampled = np.asarray([], dtype="float32")
                gc.collect()
                os.remove(path)
                delete_success = True
            except Exception as exc:
                _ = exc
            finally:
                if delete_success and path in self._owned_temp_files:
                    self._owned_temp_files.remove(path)

    def get_data(self, file):
        """
        Return the current that was measured for a single file. file edges are
        stored when loading multiple files.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        file: str
            path to file-of-interest
        """
        i = self.files.index(file)
        return self.data[self.file_edges[i][0] : self.file_edges[i][1]]

    # Minimal string used for debugging (does not dump the full trace).
    def __str__(self):
        return f"file_lengths {self.file_lengths}, total_time {self.total_time}"

    def push_data(self, pp):
        """
        This function
            is meant to be used to add a single file to the end, while removing the
            first file from the data.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        pp: PyPoreData
            data to be attached to the end of the current Pyporedata.
        """
        # Initially, verify the appended file matches acquisition metadata.

        if (
            self.biasVoltage != pp.biasVoltage
            or self.sampleRate != pp.sampleRate
            or self.closedloop_gain != pp.closedloop_gain
            or self.unit != pp.unit
        ):
            warnings.warn("data not recorded at comparable conditions", UserWarning)

        self.files = np.concatenate((self.files[1:], pp.files))
        self.data = np.concatenate((self.data[self.file_edges[0][1] :], pp.data))
        self.file_edges = np.concatenate((self.file_edges[1:], pp.file_edges))
        # self.files, self.file_lengths, self.file_edges, self.biasVoltage, self.sampleRate, self.data, self.size, self.closedloop_gain, self.unit

    def resampleDecimate(
        self,
        decimationFactor=0,
        f_pass_kHz=False,
        f_stop_kHz=None,
        lp_type="butterworth",
        n_pad=0,
        chunkSize=10485760,
        chunkOverlap=1024,
        memlimit="100M",
        verbose=False,
        cores=0,
        progress_callback=None,
    ):
        """
        Low-pass filter and decimate the full raw trace in chunked, memory-safe mode.

        High-level stages:
        1) Resolve filter configuration from ``decimationFactor`` / ``f_pass_kHz``.
        2) Allocate output in RAM or memmap depending on ``memlimit``.
        3) Iterate over chunks with overlap and optional edge padding.
        4) Per chunk: optional low-pass -> decimation -> bounds-checked write.
        5) Persist settings in ``self.resample_settings`` for downstream consistency
           checks in GUI/workers.

        Parameter interaction notes:
        - ``decimationFactor`` controls output sample count and effective bandwidth.
        - ``f_pass_kHz`` controls anti-alias filtering aggressiveness. If omitted,
          it is derived from ``sampleRate / decimationFactor``.
        - ``chunkOverlap`` and ``n_pad`` are edge-artifact controls: larger values
          are more stable near chunk boundaries but slightly increase runtime.
        - ``memlimit`` switches storage to memmap for large traces.
        - ``progress_callback`` emits coarse percent across chunks.

        Caveat:
        Despite older wording, decimation here is stride-based subsampling after
        optional low-pass (not mean aggregation).
        ---------------------------------------------------------------------------

        Parameters
        ----------
        decimationFactor: int, default = 0
            The downsampling factor used for resampling. If not provided, the data
            will only be lowpass filtered!

        f_pass_kHz: float, default = False
            The critical passband frequency in kHz. For a Butterworth filter, this
            is the point at which the gain drops to 1/sqrt(2) that of the passband
            (the “-3 dB point”).

        f_stop_kHz: float, default = None
            The critical stopband frequency in kHz.

        n_pad: int
            number of windows (width = decimationFactor) to add to both ends of the
            list to reduce edge effects during resampling

        chunkSize: int
            size of individual chunks for resampling. Chunking is necessary for data
            larger than memory.

        chunkOverlap: int
            to avoid edge effects, chunks overlap and only the central part of the
            resampled chunk will be included in the actual resampled data

        memlimit: int or str
            maximum size of array in memory before resampled numpy array is stored
            as numpy memmap. memlimit ois parsed by parse_memlimit.Can be e.g.:
            100M, 2G, 1e6..

        verbose: boolean, default = False
            print information to console during runtime

        cores: int, default = 0
            number of parallel threads to use for resampling. If 0, the number of
            threads will equal the number of available cpus.

        Returns
        -------
        None
            Updates ``self.resampled`` and ``self.resample_settings`` in place.
        """
        self.resampled = None

        # if no passpand frequency is provided, calculate it from DF
        if not f_pass_kHz:
            if decimationFactor <= 1:
                raise ValueError(
                    "either decimationFactor or f_pass_kHz need to be provided."
                )
            else:  # delete?
                # pass band frequency                                                                                   # delete?
                f_pass_kHz = self.sampleRate / decimationFactor / 1000  # delete?

        if f_stop_kHz is None:  # delete?
            # stop band frequency                                                                                       # delete?
            f_stop_kHz = min(f_pass_kHz / 4, f_pass_kHz * 8)  # delete?

        # all chunks are treated with overlaps. The initial chunk doesn't have any overlap to the left
        # chunk overlap should be a multiple of decimationfactor to avoid weird edge effects or missing
        # datapoints.
        if decimationFactor:
            chunkOverlap = decimationFactor * (chunkOverlap // decimationFactor)

        start_shift = 0
        first_iteration = True

        # temporary file for resampled data
        resampled_size = int(np.ceil(self.data.size / decimationFactor))

        if resampled_size * 4 > parse_memlimit(memlimit):
            temp_resample = tempfile.NamedTemporaryFile()
            if verbose:
                print(
                    f"expected size of resampled data in memory: {resampled_size * 4:,} Byte\nSaving resampled data to temporary file:",
                    temp_resample.name,
                )
            resample_memmap = np.memmap(
                temp_resample, dtype="float32", mode="w+", shape=(resampled_size,)
            )
        else:
            resample_memmap = np.empty(resampled_size)

        if not cores:
            cpus = cpu_count()
        else:
            cpus = cores

        # actual chunkSize and chunkOverlap size needs to be a multiple of the decimation factor
        chunkSize = (chunkSize // decimationFactor) * decimationFactor
        chunkOverlap = (chunkOverlap // decimationFactor) * decimationFactor

        # iterate over all chunks
        chunk_start_ids = list(range(0, len(self.data), chunkSize))
        total_chunks = len(chunk_start_ids)
        if verbose:
            print(f"Data resampling in {total_chunks} chunks")

        if f_pass_kHz <= self.sampleRate / 2000:
            lp_order = lowpass_setup(self.sampleRate, f_pass_kHz, f_stop_kHz, lp_type)
        else:
            lp_order = False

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

        def resample_worker(
            input_,
            idx,
            lp_order,
            chunkSize,
            start_shift,
            decimationFactor,
            n_pad,
            target,
            verbose,
            lp_type="butterworth",
        ):
            """
            Resample one data chunk:
            - Optional mean padding at chunk edges
            - Optional low-pass filtering
            - Downsampling by subsampling (no extra running mean)
            - Bounds-checked write into the shared output buffer
            """

            if verbose:
                print(
                    f"📦 Worker: idx={idx}, input_len={len(input_)}, df={decimationFactor}"
                )

            # --- Padding ---
            if n_pad > 0:
                window = max(50, n_pad * decimationFactor)
                padded = pad_array_mean(input_, window)
            else:
                padded = input_

            # --- Optional low-pass filter ---
            if lp_order:
                filtered = lowpass(padded, lp_order=lp_order, lp_type=lp_type)
            else:
                filtered = padded

            # --- Strip padding ---
            if n_pad > 0:
                sliced = filtered[window // 2 : -window // 2]
            else:
                sliced = filtered

            # --- Downsampling: subsample only (no running mean) ---
            if decimationFactor > 1:
                resampled_ = sliced[start_shift::decimationFactor]
                resampled_ = resampled_[
                    : chunkSize // decimationFactor
                ]  # Clamp length to an integer number of decimated samples
            else:
                resampled_ = sliced[start_shift : start_shift + chunkSize]

            # --- Target slice in the shared output array ---
            write_start = idx // decimationFactor
            write_end = write_start + len(resampled_)

            # --- Avoid writing past buffer end ---
            if write_end > len(target):
                overflow = write_end - len(target)
                if verbose:
                    print(
                        f"Cutting last {overflow} samples from resampled_ to avoid overflow"
                    )
                resampled_ = resampled_[:-overflow]
                write_end = len(target)

            # --- Write chunk ---
            target[write_start:write_end] = resampled_

            if verbose:
                print(
                    f"→ rote {len(resampled_)} samples to target[{write_start}:{write_end}]"
                )

        ###############################################################################################################
        #                                                                                                             #
        ###############################################################################################################

        total_chunks = len(chunk_start_ids)
        last_resample_percent = -1

        for i, idx in enumerate(chunk_start_ids):
            left = max(0, idx - start_shift)
            right = min(len(self.data), idx + chunkSize + chunkOverlap)
            input_ = self.data[left:right]

            resample_worker(
                input_=input_,
                idx=idx,
                lp_order=lp_order,
                chunkSize=chunkSize,
                start_shift=start_shift,
                decimationFactor=decimationFactor,
                n_pad=n_pad,
                target=resample_memmap,
                verbose=verbose,
                lp_type=lp_type,
            )

            if progress_callback:
                percent = int(((i + 1) / total_chunks) * 100)
                if percent != last_resample_percent:
                    last_resample_percent = percent
                    progress_callback(percent)

            if first_iteration:
                start_shift = chunkOverlap
                first_iteration = False
        if verbose:
            print()
        try:
            resample_memmap.flush()
        except AttributeError:
            pass

        self.resampled = resample_memmap
        self.resample_settings = {
            "decimationFactor": decimationFactor,
            "f_pass_kHz": f_pass_kHz,
            "f_stop_kHz": f_stop_kHz,
            "n_pad": n_pad,
            "chunkSize": chunkSize,
            "chunkOverlap": chunkOverlap,
        }

        if self.resampled is None:
            print("No resampling performed — no data?")
        else:
            print("Resample finished, length:", len(self.resampled))

    def noiseAnalysis(self, bessel=True):
        """
        calculate the power spectral density function and ERMS-noise of an input
        signal. Calculations are based on functions analogous to MATLAB script by
        CHIMERA INSTRUMENTS LLC.
        Welch's method for PSD calculation are applied.
        An additional bessel filter (as in the MATLAB script) can be applied.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        bessel : bool, default True
            If True, apply the high-frequency PSD correction used in the CHIMERA
            reference workflow.

        Returns
        -------
        freq : ndarray
            One-sided frequency axis in Hz (DC bin removed before return).
        psd : ndarray
            Input-referred power spectral density (A^2/Hz style after scaling).
        rms : ndarray
            Cumulative integrated RMS noise versus ``freq`` (same length contract
            as ``integrate.cumtrapz`` output).

        """
        # width of welch window (1/8th of the sample size as per default by matlab)
        window = int(np.ceil(len(self.data) / 8))
        # nfft should be the next power of 2 of window width
        nfft = 1 << (window - 1).bit_length()

        # calculate power spectral density analogous to MatLab
        freq, psd = signal.welch(
            -1 * (self.data - np.mean(self.data)),
            window=signal.windows.hamming(window),
            fs=self.sampleRate,
            nfft=nfft,
            nperseg=window,
            return_onesided=True,
            detrend=False,
        )
        # calculate cumulative root-mean-squared noise along the frequency band
        # (cumulative sum of powers)

        psd = psd / (len(self.data) / self.sampleRate)
        # SciPy 1.14 removed ``cumtrapz``; it was renamed to ``cumulative_trapezoid``.
        _cumulative_trapezoid = getattr(
            integrate, "cumulative_trapezoid", getattr(integrate, "cumtrapz", None)
        )
        rms = np.sqrt(_cumulative_trapezoid(psd, freq))

        # remove DC term (at freq = 0Hz)
        freq = freq[1:]
        psd = psd[1:]

        # apply bessel filter (high frequency correction)
        if bessel:
            psd = BesselFilterPSD(freq, psd)
        return freq, psd, rms

    def determine_thresholds(
        self,
        deviation_sigma=2.576,
        min_blockage_ratio=0.1,
        chunk_length_sec=1,
        chunk_overlap_percent=5,
        base="resampled",
        verbose=False,
        progress_callback=None,
        progress_range=(5, 30),
    ):
        """
        Estimate adaptive baseline and threshold vectors on a resampled signal.

        For each overlapping chunk, a Gaussian is fit to the current histogram.
        The threshold is chosen conservatively as:

        ``min(mean - deviation_sigma * sigma, (1 - min_blockage_ratio) * mean)``

        Chunk-wise means and thresholds are then interpolated back to a full-length
        time axis, yielding arrays that align with ``base``.
        ---------------------------------------------------------------------------

        Parameters
        ----------

        deviation_sigma: float, default = 2.576
            Minimum difference of event level in number of standard deviations
            (σ from gauss fit). 2.576σ corresponds to 99% of the distribution

        min_blockage_ratio: float, default = 0.33
            Minimum ratio of blockage_depth to average noise (before and after event)

        chunk_length_sec: float, default = 1
            length of data chunks to be averaged and analysed for threshold
            determination

        chunk_overlap_percent: float, default = 5
            overlap of chunks in percent

        verbose: boolean, default = False
            print information to console during runtime

        Returns
        -------
        adaptive_mean: numpy.ndarray of float
            Interpolated baseline estimate over the entire analysis span.

        adaptive_threshold: numpy.ndarray of float
            Interpolated cutoff used later by ``find_edges``.

        """

        if base == "resampled":
            resampled = self.resampled
        else:
            resampled = base

        # iterate over all chunks
        decimationFactor = int(self.data.size / resampled.size)
        chunkSize_threshold = chunk_length_sec * int(self.sampleRate / decimationFactor)
        chunkOverlap_threshold = int(chunk_overlap_percent * chunkSize_threshold / 100)
        chunk_start_ids = [i for i in range(0, len(resampled), chunkSize_threshold)]

        if verbose:
            print(
                f"chunk length: {chunkSize_threshold * decimationFactor / self.sampleRate:.2f}s, chunk overlap {100 * chunkOverlap_threshold / chunkSize_threshold:.1f}%"
            )

        thresholds = []
        means = []
        # all chunks are treated with overlaps. The initial chunk doesn't have any overlap to the left

        start_shift = 0
        stop_shift = chunkSize_threshold + chunkOverlap_threshold
        first_iteration = True

        total_chunks = max(1, len(chunk_start_ids))
        last_threshold_percent = -1
        for i, idx in enumerate(chunk_start_ids):
            if verbose:
                print(
                    f"calculating threshold for chunk {i + 1} of {len(chunk_start_ids)} chunk(s)",
                    end="\r",
                )

            input_ = resampled[idx - start_shift : idx + stop_shift]
            hist, binedges = np.histogram(input_, bins=2**9)
            bins = np.mean(np.vstack([binedges[0:-1], binedges[1:]]), axis=0)
            hist = hist / max(hist)

            popt = [1, np.mean(input_), np.std(input_)]

            try:
                popt, pcov = curve_fit(
                    gauss,
                    bins,
                    hist,
                    p0=popt,
                    bounds=[(0, -np.inf, 0), (np.inf, np.inf, np.inf)],
                )
                mean = popt[1]
                sigma = popt[2]
            except Exception:
                mean = np.mean(input_)
                sigma = np.std(input_)
            threshold = min(
                mean - deviation_sigma * sigma, (1 - min_blockage_ratio) * mean
            )

            means.append(mean)
            thresholds.append(threshold)

            if first_iteration:
                start_shift = chunkOverlap_threshold
                first_iteration = False

            if progress_callback:
                start_p, end_p = progress_range
                percent = start_p + int(
                    ((i + 1) / total_chunks) * max(0, end_p - start_p)
                )
                if percent != last_threshold_percent:
                    last_threshold_percent = percent
                    progress_callback(percent)

        if verbose:
            print()  # TODO: whats the purpose?

        x = np.linspace(0, self.total_time, len(resampled))
        adaptive_mean = np.interp(x, np.linspace(0, self.total_time, len(means)), means)
        adaptive_threshold = np.interp(
            x, np.linspace(0, self.total_time, len(thresholds)), thresholds
        )

        return adaptive_mean, adaptive_threshold

    def find_edges(
        self,
        adaptive_mean,
        adaptive_threshold,
        min_spacing=0.1,
        min_duration=0.01,
        max_duration=1000,
        base="resampled",
        verbose=False,
        event_end_first_above=False,
    ):
        """Detect candidate event intervals from adaptive threshold crossings.

        Pipeline:
        1) Build boolean mask ``resampled < adaptive_threshold``.
        2) Detect transition indices with a shifted XOR-style comparison.
        3) Pair transitions into start/end rows.
        4) Merge close candidates when ``min_spacing`` is set.
        5) Compute quick descriptors (duration, depth, area) and filter by
           ``min_duration``/``max_duration`` before expensive refinement.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        adaptive_mean: numpy.ndarray of float
            Interpolated array of mean values over the entire analysis.

        adaptive_threshold: numpy.ndarray of float
            Interpolated array of thresholds over the entire analysis.

        min_spacing: float, default = .1
            Minimum spacing of two consecutive events in milliseconds. Events that are
            closer will be consideredf as a single event

        min_duration: float, default = 0.01
            Minimum duration of an event in milliseconds. Default is at 10 µs,
            which would correspond to ~ 10 datapoints

        max_duration: float, default = 1000
            Maximum duration of events in milliseconds. Events longer than this are
            considered a blockage.

        verbose: boolean, default = False
            Print information to console during runtime

        Returns
        -------
        edge_df: pandas.DataFrame
            Candidate events with timing and coarse metrics. This dataframe is the
            contract consumed by ``refine_event_edges``.

        """

        # apply threshold as a bit mask
        # shift event mask by one and identify unequal bits
        # event_mask:         000000000000011111111110000000111111111111110000000111000
        # shifted event_mask: 000000000000111111111100000001111111111111100000001110000
        # edges (rise, fall):             ˅         ˄      ˅             ˄     ˅   ˄
        # edge_mask           000000000000100000000010000001000000000000010000010001000

        if base == "resampled":
            resampled = self.resampled
        else:
            resampled = base
        event_mask = np.less(np.asarray(resampled), np.asarray(adaptive_threshold))

        sample_count = int(event_mask.size)
        edge_mask = np.empty(sample_count, dtype=bool)
        if sample_count == 0:
            edge_mask = event_mask
        elif sample_count == 1:
            edge_mask[0] = False
        else:
            # Same edges as ``np.roll(event_mask, -1) != event_mask``, including wrap.
            edge_mask[:-1] = event_mask[:-1] != event_mask[1:]
            edge_mask[-1] = bool(event_mask[-1] != event_mask[0])

        indices = np.flatnonzero(edge_mask)
        if sample_count > 1:
            time_scale = self.total_time / (sample_count - 1)
        else:
            time_scale = 0.0

        # create a dataframe that contains all edges
        # start_idx: last sample above the threshold; end_idx: last sample below
        # the threshold. With ``event_end_first_above`` the end is shifted by one
        # sample to the first sample above the threshold instead.
        end_offset = 1 if event_end_first_above else 0
        max_idx = sample_count - 1
        n_pairs = len(indices) // 2
        if n_pairs == 0:
            edge_df = pd.DataFrame(
                columns=["start_idx", "start_t", "end_idx", "end_t"]
            )
        else:
            start_idx = indices[: n_pairs * 2 : 2]
            end_idx = indices[1 : n_pairs * 2 : 2].astype(np.int64, copy=True)
            end_idx += end_offset
            np.minimum(end_idx, max_idx, out=end_idx)
            if sample_count > 1:
                start_t = start_idx.astype(np.float64, copy=False) * time_scale
                end_t = end_idx.astype(np.float64, copy=False) * time_scale
            else:
                start_t = np.zeros(n_pairs, dtype=np.float64)
                end_t = np.zeros(n_pairs, dtype=np.float64)
            edge_df = pd.DataFrame(
                {
                    "start_idx": start_idx,
                    "start_t": start_t,
                    "end_idx": end_idx,
                    "end_t": end_t,
                }
            )
        if edge_df.empty:
            return edge_df

        # calculate features of possible events
        edge_df["sample_count"] = edge_df.end_idx - edge_df.start_idx
        edge_df["event_length[ms]"] = 1000 * (edge_df.end_t - edge_df.start_t)
        next_t = np.asarray(edge_df["start_t"].iloc[1:])
        next_t = np.append(next_t, self.total_time)
        edge_df["next_t"] = next_t
        edge_df["spacing[ms]"] = 1000 * (edge_df["next_t"] - edge_df["end_t"])

        # Combine close events
        # This can be necessary if event blockages are close to the threshold.
        if min_spacing > 0:
            if verbose:
                print(f"Combining events with spacing lower than {min_spacing:.1f} ms")
            ## determine spacing of two consecutive events:
            next_t = np.asarray(
                edge_df["start_t"].iloc[1:]
            )  # TODO: Recompute next_t/spacing after potential edge_df mutations above
            next_t = np.append(next_t, self.total_time)  #
            edge_df["next_t"] = next_t  #
            edge_df["spacing[ms]"] = 1000 * (edge_df["next_t"] - edge_df["end_t"])  #

            ## label real events as such events that have a proper spacing to the next event (or end of file)
            edge_df["real"] = edge_df["spacing[ms]"] > min_spacing

            ## find consecutive event borders that are below the limit of min_spacing
            keep = np.asarray(edge_df["real"].iloc[:-1])
            keep = np.insert(keep, 0, False)
            edge_df["keep"] = keep
            edge_df["keep"] = edge_df["real"] | edge_df["keep"]
            edge_df = edge_df[edge_df["keep"] == True]

            ## create a new list of events with the real borders of the events.
            last_edge = None
            filtered_edges = []
            for edge in edge_df.itertuples(index=False):
                start_idx = edge.start_idx
                start_t = edge.start_t
                if last_edge is not None:
                    start_idx = last_edge["start_idx"]
                    start_t = last_edge["start_t"]

                sample_count = edge.end_idx - start_idx
                event_length_ms = 1000 * (edge.end_t - start_t)

                if edge.real == False:
                    last_edge = {"start_idx": start_idx, "start_t": start_t}
                else:
                    filtered_edges.append(
                        {
                            "start_idx": start_idx,
                            "end_idx": edge.end_idx,
                            "start_t": start_t,
                            "end_t": edge.end_t,
                            "baseline_mean": adaptive_mean[start_idx : edge.end_idx].mean(),
                            "sample_count": sample_count,
                            "event_length[ms]": event_length_ms,
                        }
                    )
                    last_edge = None
            if filtered_edges:
                edge_df = pd.DataFrame(filtered_edges)[
                    [
                        "start_idx",
                        "end_idx",
                        "start_t",
                        "end_t",
                        "baseline_mean",
                        "sample_count",
                        "event_length[ms]",
                    ]
                ]
            else:
                edge_df = pd.DataFrame()

        # calculate preliminary mean blockage and event area of each possible event
        starts = edge_df.start_idx.to_numpy(dtype=int)
        ends = edge_df.end_idx.to_numpy(dtype=int)
        csum_mean = np.concatenate(([0.0], np.cumsum(adaptive_mean, dtype=float)))
        csum_resampled = np.concatenate(([0.0], np.cumsum(resampled, dtype=float)))
        lengths = ends - starts
        depth = (
            (csum_mean[ends] - csum_mean[starts]) / lengths
            - (csum_resampled[ends] - csum_resampled[starts]) / lengths
        )
        edge_df["depth"] = depth

        # determine preliminary event area for sorting
        edge_df["event_area"] = edge_df["depth"] * edge_df["event_length[ms]"]

        edge_df = edge_df[
            edge_df["event_length[ms]"] > min_duration / 2
        ]  # allow some wiggle room for refine edges
        edge_df = edge_df[edge_df["event_length[ms]"] < max_duration]
        # edge_df = edge_df.sort_values(by = ['event_area'], ascending = False)

        return edge_df

    def refine_event_edges(
        self,
        edge_df,
        min_blockage_ratio=0.1,
        min_duration=0.01,
        baseline_min=0,
        envelope=0.5,
        f_pass_kHz=False,
        show_plots=False,
        verbose=False,
        progress_callback=None,
        progress_range=(45, 80),
        adaptive_threshold=None,
        refine_edges_above_threshold=False,
    ):
        """Refine candidate borders on raw data and build validated Event objects.

        For each candidate from ``edge_df``:
        1) Extract an envelope window in raw samples.
        2) Re-estimate start/end with derivative extrema on a low-passed trace.
        3) Reject by duration, baseline quality, and blockage ratio.
        4) Store accepted events in normalized local time coordinates.

        This stage trades compute for precision and is usually the largest source
        of true/false-positive quality differences.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        edge_df: pandas.DataFrame
            list of all identified events matching the criteria from the function.
            Events are returned on normalized time scale

        min_blockage_ratio: float, default = 0.33
            Minimum ratio of blockage_depth to average noise (before and after event)

        min_duration: float, default = 0.01
            minimum duration of an event in milliseconds. Default is at 10 µs,
            which would correspond to ~ 10 datapoints

        baseline_min: float, default = 0
            minimum average noise of the baseline. In case the baseline is shifted
            due to a blockage, the analysis will skip the file.

        envelope: float, default = 0.5
            length of noise before and after the event to be stored along with the
            event x/y data. Given in normalized time

        f_pass_kHz: float or False
            Low-pass corner used only for derivative-based border refinement.
            If False, a fallback derived from ``min_duration`` is used.

        show_plots: boolean, default = false
            show plots of event start, end and shape.

        verbose: boolean, default = False
            print information to console during runtime

        Returns
        -------
        events: EventContainer
            Refined events (pre-SSA) with x/y snippets and baseline-aware metadata.

        """
        events = []
        increment = 0

        identified_count = 0
        too_short_count = 0
        low_blockage_count = 0
        pre_baseline_count = 0
        post_baseline_count = 0

        if verbose:
            print(f"number of possible events: {edge_df.shape[0]}")

        ############################
        ## Iterate over all edges ##
        ############################

        samples_per_second = self.data.size / self.total_time
        event_bandwidth_khz = f_pass_kHz if f_pass_kHz else 1 / min_duration

        # Optional constraint: the refined start/end may not sit below the
        # threshold. The derivative maximum of a two-step event is often the
        # step from level 2 to level 1 (still below threshold) rather than the
        # final return to baseline. Walking outward to the threshold crossing
        # forces the border onto the baseline side.
        enforce_threshold = (
            bool(refine_edges_above_threshold) and adaptive_threshold is not None
        )
        if enforce_threshold:
            adaptive_threshold = np.asarray(adaptive_threshold, dtype=float)
            threshold_time_axis = np.linspace(
                0, self.total_time, len(adaptive_threshold)
            )

        total_edges = max(1, edge_df.shape[0])
        progress_step = max(1, total_edges // 100)
        for loop_i, edge in enumerate(edge_df.itertuples(
            index=True
        )):  # TODO: shouldn't this part be in edge_detection and instead of edge_df return evt (event container)
            if verbose:
                print(
                    f"Testing event {increment}: identified events: {identified_count}, too short: {too_short_count}, blockage too low: {low_blockage_count}, baseline not returned: {pre_baseline_count + post_baseline_count}",
                    end="\r",
                )
            increment += 1
            evt = Event(
                edge.start_t, edge.end_t, edge.baseline_mean, 0
            )  # Build Event container
            half_duration = (
                evt.duration * envelope
            )  # evt.duration is defined as 'self.end_time - self.start_time'

            start_idx = int(samples_per_second * (evt.start_time - half_duration))
            end_idx = int(samples_per_second * (evt.end_time + half_duration)) + 1

            y = self.data[
                start_idx:end_idx
            ]  # np.asarray((input_df[(input_df.time>=evt.start_time - duration)&(input_df.time<=evt.end_time + duration)])['current'])
            x = np.linspace(
                evt.start_time - half_duration, evt.end_time + half_duration, len(y)
            )

            evt.set_XY(x, y)

            # refine event borders using first derivative
            # determine the window around the initially determined event start
            # take the original event start and look left and right (10% but maximum 200 datapoints) if there is a higher slope somewhere.  #TODO: isn't it always 256 Datapoints?

            # recalculate start and end of event:
            der_window = 256 / self.sampleRate
            left_idx = int(samples_per_second * (evt.start_time - der_window))
            right_idx = int(samples_per_second * (evt.end_time + der_window)) + 1

            y = self.data[
                left_idx:right_idx
            ]  # np.asarray((input_df[(input_df.time >= left) & (input_df.time <= right)])['current'])

            # lowpass filter the data without resampling
            lp = lowpass(y, self.sampleRate, f_pass_kHz=event_bandwidth_khz)

            x = np.linspace(
                (evt.start_time - der_window), (evt.end_time + der_window), len(y)
            )

            window = 4
            der_x, der_y = quick_derivative_1d(
                x, lp, window=window
            )  # calculate first derivative to find the event transitions

            # remove the ends of the first derivative to avoid edge effects (TODO: 8 windows might be too much though)
            der_x = der_x[8 * window : -8 * window]
            der_y = der_y[8 * window : -8 * window]
            if len(der_y) == 0:
                too_short_count += 1
                if show_plots:
                    plt.close()
                continue

            # the new event start will be at the minimum of the derivative
            der_y_arr = np.asarray(der_y)
            new_start_idx = int(
                np.argmin(der_y_arr)
            )  # TODO: maybe different var. name to make sure its not an date_idx
            new_start = der_x[new_start_idx]

            # the new event end will be at the maximum of the derivative
            new_end_idx = int(
                np.argmax(der_y_arr)
            )  # TODO: maybe different var. name to make sure its not an date_idx
            new_end = der_x[new_end_idx]

            # Keep both borders on the baseline side of the threshold. For the
            # end this skips intermediate steps of multi-level events and lands
            # on the actual return to baseline; for the start it moves onto the
            # baseline before the drop.
            if enforce_threshold:
                lp_at_der = np.interp(der_x, x, lp)
                thr_at_der = np.interp(der_x, threshold_time_axis, adaptive_threshold)
                last_idx = len(der_x) - 1
                while (
                    new_end_idx < last_idx
                    and lp_at_der[new_end_idx] < thr_at_der[new_end_idx]
                ):
                    new_end_idx += 1
                new_end = der_x[new_end_idx]
                while (
                    new_start_idx > 0
                    and lp_at_der[new_start_idx] < thr_at_der[new_start_idx]
                ):
                    new_start_idx -= 1
                new_start = der_x[new_start_idx]

            # calculate new event duration
            duration = new_end - new_start

            if show_plots:
                fig, axs = plt.subplots(nrows=3, ncols=2)

                axs[0, 0].vlines(
                    x=[new_start], ymin=min(y), ymax=max(y), alpha=0.5, colors="r"
                )
                axs[0, 0].plot(x, y)

                axs[1, 0].plot(der_x, der_y)
                axs[1, 0].vlines(
                    x=[new_start],
                    ymin=min(der_y),
                    ymax=max(der_y),
                    alpha=0.5,
                    colors="r",
                )

                axs[0, 1].plot(x, y)
                axs[0, 1].vlines(
                    x=[new_end], ymin=min(y), ymax=max(y), alpha=0.5, colors="r"
                )

                axs[1, 1].plot(der_x, der_y)
                axs[1, 1].vlines(
                    x=[new_end], ymin=min(der_y), ymax=max(der_y), alpha=0.5, colors="r"
                )

            # Filter events by defined thresholds
            if duration < min_duration / 1000:
                too_short_count += 1

                if show_plots:
                    plt.close()
                continue

            start_idx = int(samples_per_second * (new_start - envelope * duration))
            end_idx = int(samples_per_second * (new_end + envelope * duration)) + 1
            y = self.data[start_idx:end_idx]

            event_time = np.linspace(
                new_start - envelope * duration,
                new_end + envelope * duration,
                len(y),
            )
            pre_event_noise = y[event_time < new_start]
            if pre_event_noise.size == 0:
                pre_baseline_count += 1
                if show_plots:
                    plt.close()
                continue
            if pre_event_noise.mean() < baseline_min:
                pre_baseline_count += 1
                if show_plots:
                    plt.close()
                continue

            post_event_noise = y[event_time > new_end]
            if post_event_noise.size == 0:
                post_baseline_count += 1
                if show_plots:
                    plt.close()
                continue
            if post_event_noise.mean() < baseline_min:
                post_baseline_count += 1
                if show_plots:
                    plt.close()
                continue

            chunk_baseline = edge.baseline_mean

            blockage = y[(event_time >= new_start) & (event_time <= new_end)].mean()
            blockage_ratio = (chunk_baseline - blockage) / chunk_baseline

            if blockage_ratio > min_blockage_ratio:
                event = Event(new_start, new_end, chunk_baseline, blockage)
                normalized_time = np.linspace(
                    -envelope, 1 + envelope, y.shape[0]
                )

                event.set_XY(normalized_time, y)
                events.append(event)

                if verbose:
                    identified_count += 1

                if show_plots:
                    ev_copy = event.interpolate(256, inplace=False)
                    ev_copy.get_SSA()

                    axs[2, 0].plot(ev_copy.x, ev_copy.y, c="b")
                    axs[2, 0].plot(ev_copy.x, ev_copy.get_cusum(window=20), c="g")
                    axs[2, 0].vlines(x=[0, 1], ymin=-5, ymax=12, alpha=0.5, colors="r")
                    axs[2, 0].set_ylim([min(ev_copy.y) - 1, max(ev_copy.y) + 1])

                    axs[2, 1].plot(ev_copy.x, ev_copy.ssa_trend, c="r")
                    axs[2, 1].vlines(x=[0, 1], ymin=-5, ymax=12, alpha=0.5, colors="r")
                    axs[2, 1].set_ylim([min(ev_copy.y) - 1, max(ev_copy.y) + 1])

                    fig.tight_layout()
                    plt.savefig(f"event_{edge.Index}.svg")
                    plt.show()
            else:
                low_blockage_count += 1
                if show_plots:
                    plt.close()

            if (
                progress_callback
                and (loop_i == 0 or loop_i == total_edges - 1 or (loop_i + 1) % progress_step == 0)
            ):
                start_p, end_p = progress_range
                progress_callback(
                    start_p + int(((loop_i + 1) / total_edges) * max(0, end_p - start_p))
                )

        if verbose:
            print(
                f"Testing event {increment}: identified events: {identified_count}, too short: {too_short_count}, blockage too low: {low_blockage_count}, baseline not returned: {pre_baseline_count + post_baseline_count}"
            )
            print(f"{len(events)} events identified")

        return EventContainer(
            events=events, file_list=self.files, total_time=self.total_time
        )

    def SSA_event_edges(
        self,
        events,
        SSA_limit=0.05,
        envelope=0.5,
        show_plots=False,
        progress_callback=None,
        progress_range=(80, 95),
        ssa_edge_method="ssa",
        ssa_edge_strength=2.0,
    ):
        """Apply SSA-based border snapping to already refined events.

        Each event is interpolated to a fixed grid (256 points), decomposed with
        SSA, and then searched from center outward for threshold re-crossings on
        the SSA trend component. New borders are mapped back to global time and
        used to rebuild event snippets on raw data.
        ---------------------------------------------------------------------------

        Parameters
        ----------
        events: EventContainer
            Output from ``refine_event_edges``.

        SSA_limit: float, default = 0.05
            Relative baseline depth used as crossing level for start/end snapping.
            Lower values keep borders wider; higher values move borders inward.

        envelope: float, default = 0.5
            Context window retained around refined borders (normalized event scale).

        show_plots: boolean, default = false
            Show diagnostic figures for each event.

        Returns
        -------
        SSA_Events: EventContainer
            Final event set with SSA-refined borders plus ``ssa_event_*`` traces.

        """

        blockage_depth = []
        SSA_Events = []

        total_events = max(1, len(events))
        progress_step = max(1, total_events // 100)
        for i, event in enumerate(events):
            ev_copy = event.interpolate(256, inplace=False)

            # Determine the trend used for border snapping. ``ssa`` keeps the
            # original SSA trend; ``tvd``/``cusum`` are edge-preserving
            # alternatives that keep hard flanks (less length overestimation).
            method = (ssa_edge_method or "ssa").lower()
            if method in ("tvd", "cusum"):
                yv = np.asarray(ev_copy.y, dtype=float)
                xv = np.asarray(ev_copy.x, dtype=float)
                base_mask = (xv < 0) | (xv > 1)
                if int(base_mask.sum()) >= 4:
                    sigma = float(np.std(yv[base_mask]))
                else:
                    sigma = float(np.std(yv))
                if sigma <= 0:
                    sigma = 1e-9
                if method == "cusum":
                    penalty = (ssa_edge_strength * sigma) ** 2 * np.log(max(len(yv), 2))
                    ev_copy.ssa_trend = step_fit_trend(yv, penalty=penalty)
                else:  # tvd
                    ev_copy.ssa_trend = tv1d_denoise(yv, lam=ssa_edge_strength * sigma)
            else:
                ev_copy.get_SSA()

            chunk_baseline = event.avg_noise
            limit = chunk_baseline - (
                chunk_baseline * SSA_limit
            )  # threshold current has to pass to be considered as start/end

            ssa_start_trend = 0
            ssa_end_trend = 0
            left_max = 0
            right_max = 0

            for j in range(
                117, 5, -1
            ):  # itterates through datepoints starting from 10 datapoints left of the center to the start
                if ev_copy.ssa_trend[j] < limit:  # as long as current below limit
                    if j == 5:
                        break
                    else:
                        if (
                            ev_copy.ssa_trend[j] > left_max
                        ):  # if limit is not reached, event start is set to highest current value (local maxima)
                            ssa_start_idx = j
                            left_max = ev_copy.ssa_trend[j]
                else:
                    ssa_start_idx = (
                        j + 1
                    )  # if current higher then limit datapoint is set as new event start
                    break

            ssa_start_time = (
                (ssa_start_idx - 64) / 128
            ) * event.duration + event.start_time

            for l in range(
                137, 245, 1
            ):  # itterates through datepoints starting from 10 datapoints right of the center to the end
                if ev_copy.ssa_trend[l] < limit:  # as long as current below limit
                    if l == 245:
                        break
                    else:
                        if (
                            ev_copy.ssa_trend[l] > right_max
                        ):  # if limit is not reached, event start is set to highest current value (local maxima)
                            ssa_end_idx = l
                            right_max = ev_copy.ssa_trend[l]
                else:
                    ssa_end_idx = (
                        l - 1
                    )  # if current higher then limit datapoint is set as new event end
                    break

            ssa_end_time = (
                (ssa_end_idx - 64) / 128
            ) * event.duration + event.start_time

            y = ev_copy.ssa_trend[ssa_start_idx:ssa_end_idx]
            x = np.linspace(ssa_start_time, ssa_end_time, ssa_end_idx - ssa_start_idx)

            avg_blockage = np.mean(y)

            if avg_blockage > limit:
                continue

            if show_plots:
                plt.plot(ev_copy.x, ev_copy.ssa_trend)

                plt.vlines(0, 0, 10, colors="black")
                plt.vlines(1, 0, 10, colors="black")

                plt.vlines(ssa_start_idx / 256 * 2 - 0.5, 0, 10, colors="green")
                plt.vlines(ssa_end_idx / 256 * 2 - 0.5, 0, 10, colors="green")
                plt.ylim([min(ev_copy.y) - 1, max(ev_copy.y) + 1])

                plt.hlines(chunk_baseline, -0.5, 1.5, colors="red")
                plt.hlines(limit, -0.5, 1.5, colors="orange")

                plt.tight_layout()
                plt.savefig(f"event_{i}.svg")
                plt.show()

            ssa_duration = ssa_end_time - ssa_start_time

            start_idx = int(
                self.data.size
                * (ssa_start_time - envelope * ssa_duration)
                / self.total_time
            )
            end_idx = (
                int(
                    self.data.size
                    * (ssa_end_time + envelope * ssa_duration)
                    / self.total_time
                )
                + 1
            )

            current = self.data[start_idx:end_idx]
            normalized_time = np.linspace(-envelope, 1 + envelope, len(current))

            SSA_evt = Event(ssa_start_time, ssa_end_time, chunk_baseline, avg_blockage)
            SSA_evt.set_XY(normalized_time, current)

            SSA_evt.ssa_event_x = x
            SSA_evt.ssa_event_x_norm = (x - ssa_start_time) / ssa_duration
            SSA_evt.ssa_event_y = y

            # Diagnostics for per-event step plots: full SSA trend on real-time axis
            # plus the SSA threshold level so the border shift becomes visible.
            SSA_evt.ssa_threshold = float(limit)
            SSA_evt.ssa_full_time = (
                event.start_time + np.asarray(ev_copy.x, dtype=float) * event.duration
            )
            SSA_evt.ssa_full_trend = np.asarray(ev_copy.ssa_trend, dtype=float)
            SSA_evt.edge_method = method

            SSA_Events.append(SSA_evt)

            if (
                progress_callback
                and (i == 0 or i == total_events - 1 or (i + 1) % progress_step == 0)
            ):
                start_p, end_p = progress_range
                progress_callback(
                    start_p + int(((i + 1) / total_events) * max(0, end_p - start_p))
                )

        return EventContainer(
            events=SSA_Events, file_list=self.files, total_time=self.total_time
        )

    @staticmethod
    def _build_step_plots_stats(step_plots_dir, step_plots_written):
        out_dir = Path(step_plots_dir).resolve()
        sample_png = None
        for step_name in ("step1_find_edges", "step2_refine_edges", "step3_ssa_edges"):
            step_dir = out_dir / step_name
            if not step_dir.is_dir():
                continue
            matches = sorted(step_dir.glob("*.png"))
            if matches:
                sample_png = str(matches[0].resolve())
                break
        png_count = int(sum(step_plots_written.values()))
        return {
            "dir": str(out_dir),
            "png_count": png_count,
            "step1": int(step_plots_written.get("step1", 0)),
            "step2": int(step_plots_written.get("step2", 0)),
            "step3": int(step_plots_written.get("step3", 0)),
            "sample_png": sample_png,
        }

    @staticmethod
    def _emit_step_plots_status(step_callback, stats):
        if step_callback:
            step_callback("Step plots saved")

    def findEvents(
        self,
        deviation_sigma=2.576 * 2,
        min_blockage_ratio=0.1,
        chunk_length_sec=1,
        chunk_overlap_percent=5,
        min_spacing=0.1,
        min_duration=0.02,
        max_duration=1000,
        baseline_min=0,
        envelope=0.5,
        SSA_Method=True,
        SSA_limit=0.05,
        f_pass_kHz=False,
        show_plots=False,
        verbose=False,
        progress_callback=None,
        step_callback=None,
        step_plots_dir=None,
        step_plots_prefix="",
        step_plots_max_events=DEFAULT_MAX_EVENTS,
        event_end_first_above=False,
        refine_edges_above_threshold=False,
        ssa_edge_method="ssa",
        ssa_edge_strength=2.0,
        scatter_threshold_percent=0.05,
        scatter_max_points_per_event=10,
        scatter_ignore_edge_points=32,
        scatter_ddy_thresh=0.0,
    ):
        """
        End-to-end event detection: adaptive thresholds, edge finding, refinement,
        and optional SSA-based border polish.

        Parameters
        ----------
        deviation_sigma : float
            Passed to ``determine_thresholds``: how many sigmas below the fitted
            mean (and blockage ratio) set the per-chunk threshold.

        min_blockage_ratio : float
            Minimum fractional blockage relative to open-pore mean used when
            computing adaptive thresholds and validating refined events.

        chunk_length_sec : float
            Chunk length in seconds for threshold estimation on the resampled grid.
        
        chunk_overlap_percent : float
            Overlap between consecutive threshold chunks (percent of chunk length).
        
        min_spacing : float
            Minimum gap between events in milliseconds (``find_edges``).
        
        min_duration, max_duration : float
            Allowed event width in milliseconds for ``find_edges``.
        
        baseline_min : float
            Minimum acceptable baseline level during ``refine_event_edges``.
        
        envelope : float
            Fraction of event duration used to pad raw snippets around each edge.
        
        SSA_Method : bool
            If True, run ``SSA_event_edges`` on the refined ``EventContainer``;
            otherwise return the refined container directly.
        
        SSA_limit : float
            Relative depth on the SSA trend used when snapping start/end indices.
        
        f_pass_kHz : float or False
            Low-pass corner (kHz) for derivative-based border refinement; if
            False, a default tied to ``min_duration`` is used.
        
        show_plots : bool
            Enable matplotlib diagnostics inside refinement / SSA stages.
        
        verbose : bool
            Print per-chunk / per-event progress to stdout where implemented.
        
        progress_callback : callable, optional
            Receives integer percent updates mapped to coarse pipeline stages.
        
        step_callback : callable, optional
            Receives short human-readable stage labels for UI binding.

        step_plots_dir : str or Path, optional
            Base directory for per-event PNG/SVG diagnostic plots. For each of the
            three detection stages a separate zoomed figure is written per event
            (current, baseline, threshold, event start/end) into the subfolders
            ``step1_find_edges``, ``step2_refine_edges`` and ``step3_ssa_edges``.
            When ``None``, no step plots are written.

        step_plots_prefix : str, optional
            Optional filename prefix (for example a sample name in batch runs).

        step_plots_max_events : int or None, optional
            Maximum number of events for which per-event figures are written per
            stage. ``None`` or ``<= 0`` writes a figure for every event.

        Returns
        -------
        EventContainer
            Detected events (SSA-polished when ``SSA_Method`` is True).

        Notes
        -----
        Requires ``self.resampled`` to exist before calling (same assumption as
        ``determine_thresholds`` when ``base=\"resampled\"``).
        """
        # print('Function arguments:')
        # print(locals())
        if step_callback:
            step_callback("Estimating adaptive thresholds")
        adaptive_mean, adaptive_threshold = self.determine_thresholds(
            deviation_sigma=deviation_sigma,
            min_blockage_ratio=min_blockage_ratio,
            chunk_length_sec=chunk_length_sec,
            chunk_overlap_percent=chunk_overlap_percent,
            verbose=verbose,
            progress_callback=progress_callback,
            progress_range=(5, 30),
        )
        if progress_callback:
            progress_callback(35)

        if step_callback:
            step_callback("Finding candidate event edges")
        edge_df = self.find_edges(
            adaptive_mean,
            adaptive_threshold,
            min_spacing=min_spacing,
            min_duration=min_duration,
            max_duration=max_duration,
            verbose=verbose,
            event_end_first_above=event_end_first_above,
        )
        step_plots_view = None
        step_plots_written = {"step1": 0, "step2": 0, "step3": 0}
        self._last_step_plots_stats = None
        if step_plots_dir is not None:
            step_plots_dir = prepare_step_plots_output_dir(step_plots_dir)
            step_plots_view = compute_shared_view(
                self, adaptive_mean, adaptive_threshold, edge_df
            )
            step_plots_written["step1"] = save_step1_find_edges_event_plots(
                self,
                adaptive_mean,
                adaptive_threshold,
                edge_df,
                step_plots_dir,
                view=step_plots_view,
                prefix=step_plots_prefix,
                max_events=step_plots_max_events,
            )
        if progress_callback:
            progress_callback(45)

        if step_callback:
            step_callback("Refining event edges")
        events = self.refine_event_edges(
            edge_df,
            min_blockage_ratio=min_blockage_ratio,
            min_duration=min_duration,
            baseline_min=baseline_min,
            envelope=envelope,
            f_pass_kHz=f_pass_kHz,
            show_plots=show_plots,
            verbose=verbose,
            progress_callback=progress_callback,
            progress_range=(45, 80),
            adaptive_threshold=adaptive_threshold,
            refine_edges_above_threshold=refine_edges_above_threshold,
        )
        if step_plots_dir is not None:
            step_plots_written["step2"] = save_step2_refine_edges_event_plots(
                self,
                adaptive_mean,
                adaptive_threshold,
                events,
                step_plots_dir,
                view=step_plots_view,
                prefix=step_plots_prefix,
                max_events=step_plots_max_events,
            )

        if SSA_Method:
            if step_callback:
                step_callback("Running SSA event refinement")
            SSA_Events = self.SSA_event_edges(
                events,
                envelope=envelope,
                SSA_limit=SSA_limit,
                show_plots=show_plots,
                progress_callback=progress_callback,
                progress_range=(80, 95),
                ssa_edge_method=ssa_edge_method,
                ssa_edge_strength=ssa_edge_strength,
            )
            if step_plots_dir is not None:
                step_plots_written["step3"] = save_step3_ssa_edges_event_plots(
                    self,
                    adaptive_mean,
                    adaptive_threshold,
                    SSA_Events,
                    step_plots_dir,
                    view=step_plots_view,
                    prefix=step_plots_prefix,
                    max_events=step_plots_max_events,
                    scatter_threshold_percent=scatter_threshold_percent,
                    scatter_max_points_per_event=scatter_max_points_per_event,
                    scatter_ignore_edge_points=scatter_ignore_edge_points,
                    scatter_ddy_thresh=scatter_ddy_thresh,
                    ssa_edge_method=ssa_edge_method,
                )
            if progress_callback:
                progress_callback(95)
            if step_callback:
                step_callback("Finalizing detected events")
            if step_plots_dir is not None:
                self._last_step_plots_stats = self._build_step_plots_stats(
                    step_plots_dir, step_plots_written
                )
                if step_callback:
                    self._emit_step_plots_status(step_callback, self._last_step_plots_stats)
            return SSA_Events
        else:
            if step_plots_dir is not None:
                self._last_step_plots_stats = self._build_step_plots_stats(
                    step_plots_dir, step_plots_written
                )
                if step_callback:
                    self._emit_step_plots_status(step_callback, self._last_step_plots_stats)
            if progress_callback:
                progress_callback(95)
            if step_callback:
                step_callback("Finalizing detected events")
            return events
