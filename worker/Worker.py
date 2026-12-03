__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import numpy as np
import threading
import os
from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal, QRunnable, pyqtSlot

from fileimport.LoadFiles import loadFilesParallel
from gui.FileHandler import (
    extract_short_name,
    extract_active_pyporedata,
    extract_active_pyporedata_by_indices,
    extract_preview_pyporedata,
    safe_path_list,
    resolve_event_step_plots_dir,
)
from plotting.data_structures import PlottingData
from plotting.plot import downsample_minmax_time
from data_processing.baseline_qc import run_baseline_qc
from gui.scatter_kde import kde_center_in_rect, prepare_scatter_display
from data_processing.batch_workflow import (
    discover_sample_dirs,
    process_sample,
    write_batch_summary_csv,
)


class WorkerSignalProxy(QObject):
    """Thread-safe Qt signals emitted from ``QRunnable`` workers back to the GUI."""
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    error = pyqtSignal(str)
    finished = pyqtSignal(object)
    step = pyqtSignal(str)
    preview_ready = pyqtSignal(object)

    # Bridge ``pyqtSignal`` definitions to an optional QObject parent.
    def __init__(self, parent=None):
        super().__init__(parent)


class BaseWorker(QRunnable):
    """Shared cancel flag + ``WorkerSignalProxy`` for all background jobs."""

    # Allocate the cross-thread signal holder and reset cancellation state.
    def __init__(self):
        super().__init__()
        self.signals = WorkerSignalProxy()
        self._cancel_requested = False

    # Flip the cooperative cancel bit checked at safe points inside ``run``.
    def request_cancel(self):
        self._cancel_requested = True

    @property
    def cancel_requested(self):
        return self._cancel_requested


class LoaderWorker(BaseWorker):
    """Parallel file ingest with optional early preview hand-off to the UI."""

    # Track file list, CPU budget, and a threading event that gates preview continuation.
    def __init__(self, fileList, cores=0):
        super().__init__()
        self.fileList = fileList
        self.cores = cores
        self._preview_resume_event = threading.Event()
        self._preview_resume_event.set()

    # Block the loader thread until the UI finishes plotting the preview snapshot.
    def wait_for_preview_processing(self):
        self._preview_resume_event.clear()
        self._preview_resume_event.wait()

    # Allow ``loadFilesParallel`` to continue after preview callbacks complete.
    def notify_preview_processed(self):
        self._preview_resume_event.set()

    @pyqtSlot()
    def run(self):
        """
        Load files and emit one concatenated dataset for the controller.

        Signal contract:
        - ``step``: coarse UI stage labels ("Loading data").
        - ``progress``: loader-driven percentage from ``loadFilesParallel``.
        - ``preview_ready``: early partial ``Pyporedata`` (first N files).
        - ``finished``: full ``Pyporedata`` on success, ``None`` on cancel/error.

        Cancellation is checked before and after the load call so the controller
        can abort without consuming stale payloads.
        """
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return
            self.signals.log.emit("LOADING_START")
            self.signals.step.emit("Loading data")
            data = loadFilesParallel(
                self.fileList,
                cores=self.cores,
                verbose=False,
                progress_callback=self.signals.progress.emit,
                log_callback=self.signals.log.emit,
                preview_callback=self.signals.preview_ready.emit,
                preview_file_count=10,
                preview_wait_callback=self.wait_for_preview_processing,
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return
            self.signals.log.emit("LOADING_DONE")
            self.signals.finished.emit(data)
        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class ResampleWorker(BaseWorker):
    """Run ``Pyporedata.resampleDecimate`` off the GUI thread."""

    # Capture dataset reference and decimation parameters for ``run``.
    def __init__(self, pyporedata, params, cores=0):
        super().__init__()
        self.pyporedata = pyporedata
        self.params = params
        self.cores = cores

    @pyqtSlot()
    def run(self):
        """
        Resample ``self.pyporedata`` in-place and return it through ``finished``.

        Preconditions:
        - ``pyporedata`` exists and contains raw ``data``.
        - ``params`` contains at least ``decimationFactor`` and ``f_pass_kHz``.

        Emitted payload:
        - ``finished(self.pyporedata)`` on success.
        - ``finished(None)`` on cancel/failure.
        """
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return
            if self.pyporedata is None or self.pyporedata.data is None:
                raise ValueError("No data available for resampling.")

            self.signals.log.emit("RESAMPLING_START")
            self.signals.step.emit("Resampling data")
            self.signals.progress.emit(0)

            self.pyporedata.resampleDecimate(
                decimationFactor=self.params["decimationFactor"],
                f_pass_kHz=self.params["f_pass_kHz"],
                n_pad=int(self.params.get("n_pad", 2)),
                verbose=False,
                cores=self.cores,
                progress_callback=self.signals.progress.emit,
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            self.signals.log.emit("RESAMPLING_DONE")
            self.signals.finished.emit(self.pyporedata)

        except Exception as e:
            self.signals.error.emit(f"Resample error: {e}")
            self.signals.finished.emit(None)

class PlotWorker(BaseWorker):
    """A worker to handle all CPU-intensive plot data preparation."""

    def __init__(
        self,
        data,
        plot_raw,
        plot_resampled,
        plot_threshold,
        clear_axes=True,
        params: dict | None = None,
        pixel_width=1000,
    ):
        super().__init__()
        self.data = data
        self.plot_raw = plot_raw
        self.plot_resampled = plot_resampled
        self.params = params
        self.plot_threshold = plot_threshold
        self.clear_axes = clear_axes
        self.pixel_width = pixel_width

    @pyqtSlot()
    def run(self):
        """
        Prepare plot data in a background thread.

        Fills a ``PlottingData`` bundle with optional raw, resampled, and
        threshold series derived from ``self.data``.

        ``finished`` payload is always either a populated ``PlottingData`` object
        or ``None``. The worker never updates matplotlib widgets directly; UI-side
        rendering stays in the main thread.
        """
        if self.cancel_requested:
            self.signals.finished.emit(None)
            return
        self.signals.log.emit("PLOTTING_START")
        self.signals.progress.emit(0)

        try:
            prepared_data = PlottingData()
            prepared_data.clear_axes = self.clear_axes

            # Determine a readable plot mode for progress messages
            if self.plot_raw and self.plot_resampled:
                plot_mode = "raw + resampled"
            elif self.plot_raw:
                plot_mode = "raw"
            elif self.plot_resampled:
                plot_mode = "resampled"
            elif self.plot_threshold:
                plot_mode = "threshold"
            else:
                plot_mode = "plot"

            # Prepare raw plot data
            if self.plot_raw:
                self.signals.step.emit(f"Preparing {plot_mode}")

                y = self.data.data
                total_time = sum(self.data.file_lengths)
                x_ds, y_ds = downsample_minmax_time(y, total_time)
                if self.cancel_requested:
                    self.signals.finished.emit(None)
                    return
                self.signals.progress.emit(33)

                prepared_data.raw_x = x_ds
                prepared_data.raw_y = y_ds
                prepared_data.vlines_positions = np.cumsum(self.data.file_lengths)[:-1]
                prepared_data.vlines_labels = [
                    extract_short_name(f) for f in self.data.files
                ]
                prepared_data.y_label = f"Current [{self.data.unit}]"

                self.signals.step.emit(f"Preparing {plot_mode}")

                y_min = float(np.min(y))
                y_max = float(np.max(y))
                y_range = y_max - y_min
                prepared_data.y_lim = (
                    y_min - 0.1 * y_range,
                    y_max + 0.1 * y_range,
                )
                self.signals.progress.emit(66)

            # Prepare resampled plot data
            if self.plot_resampled and hasattr(self.data, "resampled") and self.data.resampled is not None:
                self.signals.step.emit(f"Preparing {plot_mode}")
                if self.cancel_requested:
                    self.signals.finished.emit(None)
                    return

                total_time = sum(self.data.file_lengths)
                y = self.data.resampled
                prepared_data.resampled_x = np.linspace(0, total_time, len(y))
                prepared_data.resampled_y = y
                self.signals.progress.emit(90)

            # Prepare threshold plot data
            if self.plot_threshold and self.params:
                self.signals.step.emit(f"Preparing {plot_mode}")
                if self.cancel_requested:
                    self.signals.finished.emit(None)
                    return

                _, threshold_values = self.data.determine_thresholds(
                    min_blockage_ratio=self.params.get("min_blockage_ratio"),
                    deviation_sigma=self.params.get("deviation_sigma"),
                    base="resampled",
                )

                prepared_data.threshold_x = np.linspace(
                    0, sum(self.data.file_lengths), len(threshold_values)
                )
                prepared_data.threshold_y = threshold_values
                self.signals.progress.emit(95)

            self.signals.step.emit(f"Preparing {plot_mode}")
            self.signals.progress.emit(100)
            self.signals.log.emit("PLOTTING_DONE")
            self.signals.finished.emit(prepared_data)

        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class ActiveDataWorker(BaseWorker):
    """Subset ``full_data`` to active files and rebuild a short preview window."""

    def __init__(
        self,
        full_data,
        active_files=None,
        active_indices=None,
        max_preview_files=15,
    ):
        super().__init__()
        self.full_data = full_data
        self.active_files = active_files
        self.active_indices = active_indices
        self.max_preview_files = max_preview_files

    @pyqtSlot()
    def run(self):
        """
        Build the active subset and a short preview snapshot.

        ``finished`` emits ``(active_data, preview_data)`` where:
        - ``active_data`` reflects current active selection (by names or indices),
        - ``preview_data`` is the first ``max_preview_files`` from ``active_data``.
        """
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return
            self.signals.log.emit("ACTIVE_DATA_START")
            self.signals.step.emit("Building active dataset")
            self.signals.progress.emit(10)

            if self.active_indices is not None:
                active_data = extract_active_pyporedata_by_indices(
                    self.full_data,
                    list(self.active_indices),
                )
            else:
                active_data = extract_active_pyporedata(
                    self.full_data,
                    self.active_files,
                )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            if active_data is None:
                raise ValueError("No active data could be extracted.")

            self.signals.step.emit("Building preview dataset")
            self.signals.progress.emit(60)

            preview_data = extract_preview_pyporedata(
                active_data,
                max_files=self.max_preview_files,
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            if preview_data is None:
                raise ValueError("No preview data could be extracted.")

            self.signals.progress.emit(100)
            self.signals.log.emit("ACTIVE_DATA_DONE")
            self.signals.finished.emit((active_data, preview_data))

        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class BaselineQCWorker(BaseWorker):
    """Execute ``run_baseline_qc`` with UI-bound progress callbacks."""

    def __init__(self, pyporedata, qc_params):
        super().__init__()
        self.pyporedata = pyporedata
        self.qc_params = qc_params

    @pyqtSlot()
    def run(self):
        """
        Run baseline QC over active data and emit a per-file result dictionary.

        ``finished`` payload matches ``run_baseline_qc`` output and includes
        flagged files, global stats, and UI-ready per-file intervals.
        """
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return
            self.signals.log.emit("BASELINE_QC_START")
            self.signals.step.emit("Running baseline QC")
            self.signals.progress.emit(5)

            qc_result = run_baseline_qc(
                pyporedata=self.pyporedata,
                negative_threshold=self.qc_params["negative_threshold"],
                mean_threshold=self.qc_params["mean_threshold"],
                std_threshold=self.qc_params["std_threshold"],
                progress_callback=self.signals.progress.emit,
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            self.signals.progress.emit(100)
            self.signals.log.emit("BASELINE_QC_DONE")
            self.signals.finished.emit(qc_result)

        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class EventDetectionWorker(BaseWorker):
    """Call ``Pyporedata.findEvents`` with kwargs derived from UI parameters."""

    def __init__(self, pyporedata, detection_params):
        super().__init__()
        self.pyporedata = pyporedata
        self.detection_params = detection_params

    @pyqtSlot()
    def run(self):
        """
        Run full event detection and precompute scatter data for UI plotting.

        ``finished`` emits:
        ``{\"events\": EventContainer, \"scatter_data\": dict}``
        where ``scatter_data`` is already reduced for responsive rendering.
        """
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return
            self.signals.log.emit("EVENT_DETECTION_START")
            self.signals.step.emit("Running event detection")
            self.signals.progress.emit(5)

            step_plots_dir = None
            step_plots_info = None
            if self.detection_params.get("save_event_steps"):
                preset_dir = self.detection_params.get("step_plots_dir")
                if preset_dir:
                    step_plots_dir = Path(str(preset_dir))
                else:
                    files = safe_path_list(getattr(self.pyporedata, "files", None))
                    step_plots_dir = resolve_event_step_plots_dir(files)
                self.signals.log.emit(
                    f"EVENT_STEP_PLOTS_DIR {Path(step_plots_dir).resolve()}"
                )

            events = self.pyporedata.findEvents(
                deviation_sigma=self.detection_params["deviation_sigma"],
                min_blockage_ratio=self.detection_params["min_blockage_ratio"],
                min_spacing=self.detection_params["min_spacing"],
                min_duration=self.detection_params["min_duration"],
                max_duration=self.detection_params["max_duration"],
                baseline_min=self.detection_params["baseline_min"],
                f_pass_kHz=self.detection_params["f_pass_kHz"],
                SSA_Method=self.detection_params["SSA_Method"],
                SSA_limit=self.detection_params["SSA_limit"],
                show_plots=False,
                verbose=False,
                progress_callback=self.signals.progress.emit,
                step_callback=self.signals.step.emit,
                step_plots_dir=step_plots_dir,
                event_end_first_above=self.detection_params.get(
                    "event_end_first_above", False
                ),
                refine_edges_above_threshold=self.detection_params.get(
                    "refine_edges_above_threshold", False
                ),
                ssa_edge_method=self.detection_params.get("ssa_edge_method", "ssa"),
                ssa_edge_strength=self.detection_params.get("ssa_edge_strength", 2.0),
                scatter_threshold_percent=float(
                    self.detection_params.get("scatter_threshold_percent", 0.05)
                ),
                scatter_max_points_per_event=int(
                    self.detection_params.get("scatter_max_points_per_event", 10)
                ),
                scatter_ignore_edge_points=int(
                    self.detection_params.get("scatter_ignore_edge_points", 32)
                ),
                scatter_ddy_thresh=float(
                    self.detection_params.get("scatter_ddy_thresh", 0.0)
                ),
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            self.signals.step.emit("Preparing scatter points")

            def _scatter_progress(done, total):
                if total <= 0:
                    return
                self.signals.progress.emit(96 + int(2 * done / total))

            scatter_data = events.get_scatter_data(
                threshold_percent=float(
                    self.detection_params.get("scatter_threshold_percent", 0.05)
                ),
                max_points_per_event=int(
                    self.detection_params.get("scatter_max_points_per_event", 10)
                ),
                ignore_edge_points=int(
                    self.detection_params.get("scatter_ignore_edge_points", 32)
                ),
                ddy_thresh=float(self.detection_params.get("scatter_ddy_thresh", 0.0)),
                progress_callback=_scatter_progress,
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            self.signals.step.emit("Preparing KDE contours")
            self.signals.progress.emit(99)
            scatter_display = _prepare_scatter_display(scatter_data, self.detection_params)
            if scatter_display.get("error"):
                self.signals.error.emit(
                    "KDE preparation failed: " + scatter_display["error"]
                )

            if step_plots_dir is not None:
                step_plots_info = getattr(
                    self.pyporedata, "_last_step_plots_stats", None
                ) or {
                    "dir": str(Path(step_plots_dir).resolve()),
                    "png_count": 0,
                    "step1": 0,
                    "step2": 0,
                    "step3": 0,
                    "sample_png": None,
                }
                self.signals.log.emit(
                    "EVENT_STEP_PLOTS_DONE "
                    f"{step_plots_info.get('png_count', 0)} "
                    f"{step_plots_info.get('dir', '')} "
                    f"step1={step_plots_info.get('step1', 0)} "
                    f"step2={step_plots_info.get('step2', 0)} "
                    f"step3={step_plots_info.get('step3', 0)} "
                    f"sample={step_plots_info.get('sample_png') or '-'}"
                )

            self.signals.step.emit("Finalizing event detection results")
            self.signals.progress.emit(100)
            self.signals.log.emit("EVENT_DETECTION_DONE")
            self.signals.finished.emit(
                {
                    "events": events,
                    "scatter_data": scatter_data,
                    "scatter_display": scatter_display,
                    "step_plots": step_plots_info,
                }
            )

        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


def _prepare_scatter_display(scatter_data, params):
    """Build histogram bins and the KDE grid from already reduced scatter points."""
    try:
        display = prepare_scatter_display(
            scatter_data.get("x", []),
            scatter_data.get("y", []),
            binwidth_x=float(params.get("scatter_binwidth_x", 0.2)),
            binwidth_y=float(params.get("scatter_binwidth_y", 0.2)),
            kde_secondary_class_enabled=bool(
                params.get("kde_secondary_class_enabled", True)
            ),
            kde_secondary_blockage_min=float(
                params.get("kde_secondary_blockage_min", 1.5)
            ),
            kde_secondary_blockage_max=float(
                params.get("kde_secondary_blockage_max", 4.0)
            ),
            kde_secondary_duration_us_min=float(
                params.get("kde_secondary_duration_us_min", 20.0)
            ),
            kde_secondary_duration_us_max=float(
                params.get("kde_secondary_duration_us_max", 40.0)
            ),
            kde_secondary_min_points=int(params.get("kde_secondary_min_points", 100)),
        )
        display["error"] = None
        return display
    except Exception as exc:
        return {"hist_x": None, "hist_y": None, "kde": None, "error": str(exc)}


class EventPlotPrepWorker(BaseWorker):
    """Reduce events to scatter points and precompute KDE/histogram inputs."""

    def __init__(self, events, params):
        super().__init__()
        self.events = events
        self.params = params or {}

    @pyqtSlot()
    def run(self):
        """
        ``finished`` emits ``events``, ``scatter_data`` and ``scatter_display``.

        The display payload is arrays only. Matplotlib drawing stays on the GUI thread.
        """
        if self.cancel_requested:
            self.signals.finished.emit(None)
            return
        self.signals.log.emit("EVENT_PLOT_PREP_START")
        self.signals.step.emit("Preparing scatter points")
        self.signals.progress.emit(5)

        try:
            if self.events is None or len(self.events) == 0:
                empty = {
                    "x": np.asarray([]),
                    "y": np.asarray([]),
                    "event_indices": np.asarray([], dtype=int),
                }
                self.signals.finished.emit({
                    "events": self.events,
                    "scatter_data": empty,
                    "scatter_display": {"hist_x": None, "hist_y": None, "kde": None},
                })
                return

            def _scatter_progress(done, total):
                if total <= 0:
                    return
                self.signals.progress.emit(5 + int(70 * done / total))

            scatter_data = self.events.get_scatter_data(
                threshold_percent=float(
                    self.params.get("scatter_threshold_percent", 0.05)
                ),
                max_points_per_event=int(
                    self.params.get("scatter_max_points_per_event", 10)
                ),
                ignore_edge_points=int(
                    self.params.get("scatter_ignore_edge_points", 32)
                ),
                ddy_thresh=float(self.params.get("scatter_ddy_thresh", 0.0)),
                progress_callback=_scatter_progress,
            )
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            self.signals.step.emit("Preparing KDE contours")
            self.signals.progress.emit(85)
            scatter_display = _prepare_scatter_display(scatter_data, self.params)
            if scatter_display.get("error"):
                self.signals.error.emit(
                    "KDE preparation failed: " + scatter_display["error"]
                )

            self.signals.step.emit("Finalizing event plots")
            self.signals.progress.emit(100)
            self.signals.log.emit("EVENT_PLOT_PREP_DONE")
            self.signals.finished.emit({
                "events": self.events,
                "scatter_data": scatter_data,
                "scatter_display": scatter_display,
            })

        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class KdeRoiWorker(BaseWorker):
    """Locate one manual KDE center inside a user-drawn rectangle."""

    def __init__(self, request_id, slot_idx, x, y, bounds, min_points):
        super().__init__()
        self.request_id = int(request_id)
        self.slot_idx = int(slot_idx)
        self.x = x
        self.y = y
        self.bounds = bounds
        self.min_points = int(min_points)

    @pyqtSlot()
    def run(self):
        if self.cancel_requested:
            self.signals.finished.emit(None)
            return
        try:
            x_min, x_max, y_min, y_max = self.bounds
            center = kde_center_in_rect(
                self.x,
                self.y,
                x_min,
                x_max,
                y_min,
                y_max,
                min_points=self.min_points,
            )
            self.signals.finished.emit({
                "request_id": self.request_id,
                "slot_idx": self.slot_idx,
                "center": center,
                "bounds": (float(x_min), float(x_max), float(y_min), float(y_max)),
            })
        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class NoiseAnalysisWorker(BaseWorker):
    """Compute PSD plus coarse time-domain noise metrics for the Noise tab."""

    def __init__(self, pyporedata, bessel=True):
        super().__init__()
        self.pyporedata = pyporedata
        self.bessel = bessel

    @staticmethod
    # Average peak-to-peak and RMS over fixed-duration chunks of a 1D trace.
    def _chunk_mean_ptp_and_rms(arr, sample_rate_hz, chunk_duration_s=0.1):
        if arr is None:
            return 0.0, 0.0
        arr = np.asarray(arr)
        if arr.size == 0 or sample_rate_hz is None or sample_rate_hz <= 0:
            return 0.0, 0.0
        chunk_size = max(1, int(round(float(sample_rate_hz) * float(chunk_duration_s))))
        n_chunks = arr.size // chunk_size
        if n_chunks == 0:
            # Fallback for very short traces: use the full signal once.
            ptp = float(np.ptp(arr))
            rms = float(np.sqrt(np.mean((arr - np.mean(arr)) ** 2)))
            return ptp, rms

        trimmed = arr[: n_chunks * chunk_size]
        chunks = trimmed.reshape(n_chunks, chunk_size)

        ptp_values = np.ptp(chunks, axis=1)
        rms_values = np.sqrt(np.mean((chunks - np.mean(chunks, axis=1, keepdims=True)) ** 2, axis=1))

        return float(np.mean(ptp_values)), float(np.mean(rms_values))

    @staticmethod
    # Extract trailing timestamp token from Chimera-style log filenames.
    def _short_name(path):
        filename = os.path.basename(path)
        parts = filename.split("_")
        if parts and parts[-1].endswith(".log"):
            return parts[-1].replace(".log", "")
        return filename

    # Build a compact label describing which files contributed to the analysis.
    def _files_used_text(self):
        files = list(getattr(self.pyporedata, "files", []) or [])
        if not files:
            return "-"
        shorts = [self._short_name(path) for path in files]
        if len(shorts) == 1:
            return shorts[0]
        return f"{shorts[0]} - {shorts[-1]}"

    @pyqtSlot()
    def run(self):
        """
        Compute noise-frequency curves plus time-domain summary metrics.

        Preconditions:
        - raw and resampled data must both be present on ``pyporedata``.

        ``finished`` payload contains frequency-domain arrays (``freq``, ``psd``,
        ``rms``) and chunk-averaged current stats (raw/resampled PTP+RMS).
        """
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            if self.pyporedata is None or self.pyporedata.data is None:
                raise ValueError("No data available for noise analysis.")

            if (
                not hasattr(self.pyporedata, "resampled")
                or self.pyporedata.resampled is None
            ):
                raise ValueError("Resampled data is required for noise analysis.")

            self.signals.log.emit("NOISE_ANALYSIS_START")
            self.signals.step.emit("Computing power spectral density")
            self.signals.progress.emit(10)

            freq, psd, rms = self.pyporedata.noiseAnalysis(bessel=self.bessel)
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            self.signals.step.emit("Computing current statistics")
            self.signals.progress.emit(75)

            raw_sample_rate = float(self.pyporedata.sampleRate)
            resample_settings = getattr(self.pyporedata, "resample_settings", {}) or {}
            decimation_factor = float(resample_settings.get("decimationFactor", 1.0))
            resampled_sample_rate = raw_sample_rate / decimation_factor if decimation_factor > 0 else raw_sample_rate

            raw_ptp, raw_rms = self._chunk_mean_ptp_and_rms(
                self.pyporedata.data,
                sample_rate_hz=raw_sample_rate,
                chunk_duration_s=0.1,
            )
            resampled_ptp, resampled_rms = self._chunk_mean_ptp_and_rms(
                self.pyporedata.resampled,
                sample_rate_hz=resampled_sample_rate,
                chunk_duration_s=0.1,
            )

            self.signals.progress.emit(100)
            self.signals.log.emit("NOISE_ANALYSIS_DONE")
            self.signals.finished.emit(
                {
                    "freq": freq,
                    "psd": psd,
                    "rms": rms,
                    "raw_ptp": raw_ptp,
                    "raw_rms": raw_rms,
                    "resampled_ptp": resampled_ptp,
                    "resampled_rms": resampled_rms,
                    "files_used": len(getattr(self.pyporedata, "files", []) or []),
                    "files_used_text": self._files_used_text(),
                }
            )
        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)


class BatchWorkflowWorker(BaseWorker):
    """Run QC, event detection, and scatter export for each Date/Sample folder."""

    def __init__(self, root_path, batch_params):
        super().__init__()
        self.root_path = root_path
        self.batch_params = batch_params

    @pyqtSlot()
    def run(self):
        try:
            if self.cancel_requested:
                self.signals.finished.emit(None)
                return

            root = Path(self.root_path)
            samples = discover_sample_dirs(root)
            if not samples:
                raise ValueError(
                    "No Date/Sample folders with .log files found under the selected root."
                )

            results_dir = root / "Results"
            results_dir.mkdir(parents=True, exist_ok=True)
            summary_path = results_dir / "batch_summary.csv"

            total = len(samples)
            rows = []
            save_pkl = bool(self.batch_params.get("save_events_pkl", False))
            self.signals.log.emit(
                f"BATCH_START {total} sample(s) save_events_pkl={save_pkl}"
            )
            self.signals.step.emit("Starting batch processing")
            self.signals.progress.emit(0)

            for index, (date_name, sample_name, sample_path) in enumerate(samples, start=1):
                if self.cancel_requested:
                    write_batch_summary_csv(rows, summary_path)
                    self.signals.finished.emit(
                        {
                            "summary_path": str(summary_path),
                            "rows": rows,
                            "cancelled": True,
                        }
                    )
                    return

                prefix = f"[{index}/{total}] {date_name}/{sample_name}"
                self.signals.step.emit(f"Batch {index}/{total}: {date_name}/{sample_name}")
                print(prefix, flush=True)

                def log_fn(message, sample_prefix=prefix):
                    line = f"{sample_prefix} — {message}"
                    print(line, flush=True)
                    self.signals.log.emit(line)

                row = process_sample(
                    sample_path,
                    date_name,
                    sample_name,
                    self.batch_params,
                    results_dir,
                    log_fn=log_fn,
                    cancel_check=lambda: self.cancel_requested,
                )
                rows.append(row)
                print(
                    f"{prefix} — status={row.get('status')} events={row.get('n_events', 0)}",
                    flush=True,
                )
                self.signals.log.emit(
                    f"{prefix} — status={row.get('status')} events={row.get('n_events', 0)}"
                )
                self.signals.progress.emit(int((index / total) * 100))

            write_batch_summary_csv(rows, summary_path)
            self.signals.progress.emit(100)
            self.signals.log.emit(f"BATCH_DONE summary={summary_path}")
            self.signals.finished.emit(
                {
                    "summary_path": str(summary_path),
                    "rows": rows,
                    "cancelled": False,
                }
            )
        except Exception as e:
            self.signals.error.emit(str(e))
            self.signals.finished.emit(None)

