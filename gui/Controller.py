__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import os
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QThreadPool, QTimer, Qt
from PyQt5.QtWidgets import QFileDialog

from gui.PoreSizeCalc import PoreSizeDialog
from gui.HelpDialog import HelpDialog
from gui.AdvancedSettingsDialog import AdvancedSettingsDialog

from utils.Utils import format_sample_rate
from data_processing.event_persistence import (
    _agent_log,
    load_events_pkl,
    save_events_for_source_files,
)
from gui.FileHandler import (
    extract_short_name,
    extract_active_pyporedata_by_indices,
    extract_preview_pyporedata,
    safe_path_list,
    resolve_event_step_plots_dir,
)
from worker.Worker import (
    LoaderWorker,
    ResampleWorker,
    PlotWorker,
    ActiveDataWorker,
    BaselineQCWorker,
    EventDetectionWorker,
    EventPlotPrepWorker,
    KdeRoiWorker,
    NoiseAnalysisWorker,
    BatchWorkflowWorker,
)
from gui.scatter_kde import KDE_MANUAL_MIN_POINTS



class LogicHandler:
    """
    Central UI orchestration for the nanopore desktop app.

    Owns ``full_data`` / ``active_data`` / ``preview_data``, wires Qt signals to
    background workers (``QThreadPool``), and maps worker progress into the main
    window progress bar. All heavy numerical work runs in ``worker`` modules;
    slots here stay on the GUI thread unless explicitly passed callbacks.
    """

    # Bind widgets, start the thread pool, and initialize empty dataset slots.
    def __init__(self, main_window, ui):
        self.main_window = main_window
        self.ui =ui

        self.threadpool = QThreadPool()
        self._connect_signals()
        self.current_step_message = None

        # Progress smoothing (UI-side interpolation)
        self._progress_target = 0
        self._progress_displayed = 0
        self._progress_last_reported = 0
        self._progress_timer = QTimer()
        self._progress_timer.setInterval(33)  # ~30 fps
        self._progress_timer.timeout.connect(self._tick_progress_animation)
        self._progress_animating = False
        self._progress_allow_100 = False
        self._progress_segment_start = 0
        self._progress_segment_end = 100
        self._raw_plot_segment = (35, 55)
        self._resampling_segment = (55, 85)
        self._cancel_requested = False
        self._running_workers = []

        # Full dataset exactly as loaded from disk
        # Usually contains all files and the original raw signal
        self.full_data = None

        # Active dataset used for processing steps
        # This is a filtered subset of full_data based on the active file list
        # Event detection, baseline QC, and full analysis should work on this object
        self.active_data = None

        # Preview dataset used only for fast plotting in the Data Viewer
        # This usually contains only the first few active files
        self.preview_data = None

        # EventContainer returned by pyporedata.findEvents(...)
        # Stores the detected events and metadata such as file list and total time
        self.events = None

        self.active_files = set()
        self.inactive_files = set()
        self.full_file_paths = []
        self._last_loaded_data_dir = None
        self._all_short_names_in_order = []
        self._short_name_to_index = {}
        self._active_indices = []
        self._inactive_indices = []
        self._full_resample_ready = False

        self.pending_baseline_action = None
        self.pending_event_action = None
        self.pending_noise_action = None
        self.pending_data_viewer_action = None
        self._loading_preview_plotted = False
        self._loading_preview_resampled = False
        self._waiting_preview_plot_before_load_resume = False
        self.loader_worker = None
        self.batch_worker = None
        self._baseline_flagged_regions = None
        self._baseline_flagged_files_signature = None
        self.advanced_settings = {
            "n_pad": 2,
            "min_spacing": 0.1,
            "min_duration": 0.004,
            "max_duration": 100.0,
            "baseline_min": 2.0,
            "SSA_Method": True,
            "SSA_limit": 0.02,
            "save_event_steps": False,
            "event_end_first_above": False,
            "refine_edges_above_threshold": False,
            "ssa_edge_method": "ssa",
            "ssa_edge_strength": 2.0,
            "scatter_threshold_percent": 0.05,
            "scatter_max_points_per_event": 10,
            "scatter_ignore_edge_points": 32,
            "scatter_ddy_thresh": 0.0,
            "scatter_alpha": 0.05,
            "scatter_binwidth_x": 0.2,
            "scatter_binwidth_y": 0.2,
            "kde_max_centers": 3,
            "kde_secondary_class_enabled": True,
            "kde_secondary_blockage_min": 1.5,
            "kde_secondary_blockage_max": 4.0,
            "kde_secondary_duration_us_min": 20.0,
            "kde_secondary_duration_us_max": 40.0,
            "kde_secondary_min_points": 100,
        }

    # Call ``cleanup_temp_files`` on memmap-backed datasets when dropping references.
    def _cleanup_dataset(self, dataset):
        if dataset is None:
            return
        if hasattr(dataset, "cleanup_temp_files"):
            dataset.cleanup_temp_files()

    # Build a short comma-separated label from log filename stems for the metadata panel.
    def _format_loaded_file_prefixes(self, files, max_items=3):
        if not files:
            return "-"

        prefixes = []
        for path in files:
            filename = os.path.basename(path)
            stem = filename[:-4] if filename.lower().endswith(".log") else filename
            parts = stem.split("_")
            if len(parts) >= 3 and parts[-2].isdigit() and parts[-1].isdigit():
                prefix = "_".join(parts[:-2])
            else:
                prefix = stem
            if prefix and prefix not in prefixes:
                prefixes.append(prefix)

        if not prefixes:
            return "-"

        shown = prefixes[:max_items]
        text = ", ".join(shown)
        if len(prefixes) > max_items:
            text += ", ..."
        return text


    # --- Console logging ---
    # Append a plain-text line to the UI console.
    def log_message(self, text):
        self.ui.console.append(text)

    def _compact_step_message(self, message: str) -> str:
        """Return a short, single-line label for the progress bar."""
        if not message:
            return ""
        text = " ".join(str(message).strip().split())
        replacements = {
            "Estimating adaptive thresholds": "Thresholds",
            "Finding candidate event edges": "Find edges",
            "Refining event edges": "Refine edges",
            "Running SSA event refinement": "SSA edges",
            "Finalizing detected events": "Finalize",
            "Finalizing event detection results": "Finalize",
            "Preparing scatter points": "Scatter",
            "Preparing KDE contours": "KDE",
            "Finalizing event plots": "Event plots",
            "Running event detection": "Find events",
            "Resampling data": "Resample",
            "Resampling preview data": "Resample preview",
            "Resampling full dataset (default parameters)": "Resample all",
            "Resampling active data for event detection": "Resample active",
            "Preparing resampled preview plot": "Plot preview",
            "Preparing raw plot": "Plot raw",
            "Preparing event analysis": "Event analysis",
            "Preparing event plots": "Event plots",
            "Loading remaining files": "Load files",
            "Loading data": "Load data",
        }
        for long_text, short_text in replacements.items():
            if text == long_text or text.startswith(long_text):
                return short_text
        if "event step plots" in text.lower() or text.startswith("Saved "):
            return "Step plots"
        if len(text) > 42:
            return text[:39] + "..."
        return text

    def _format_progress_label(self, message: str, percent: int) -> str:
        compact = self._compact_step_message(message)
        if compact:
            base = f"{compact} ({percent} %)"
        else:
            base = f"{percent} %"
        label = self.ui.progress_label
        available = max(80, label.width() - 6)
        return label.fontMetrics().elidedText(base, Qt.ElideRight, available)

    def _set_progress_label(self, message: str, percent: int) -> None:
        self.ui.progress_label.setText(self._format_progress_label(message, percent))

    def log_worker_message(self, text):
        """Filter worker/internal logs to keep console output concise for users."""
        if self._cancel_requested:
            return
        token_map = {
            "LOADING_START": "Loading started",
        }

        mapped = token_map.get(text)
        if mapped:
            self.ui.console.append(mapped)
            return
        if text.startswith("EVENT_STEP_PLOTS_DIR "):
            self.log_message(
                "Event step plots will be saved to: "
                + text.removeprefix("EVENT_STEP_PLOTS_DIR ").strip()
            )
            return
        if text.startswith("EVENT_STEP_PLOTS_DONE "):
            return

    # Show a highlighted error line in the console (ignored during cancel).
    def log_error(self, text):
        if self._cancel_requested:
            return
        self.ui.console.append(f"❌ {text}")

    def update_progress(self, percent, message=None):
        """
        Map worker percent (0..100) into the active UI segment and drive smooth bar motion.

        Parameters
        ----------
        percent : int or float
            Raw completion ratio emitted by a worker (clamped to 0..100).
        message : str, optional
            When provided, replaces ``current_step_message`` shown next to the bar.
        """
        if self._cancel_requested:
            return
        if message is not None:
            self.current_step_message = message

        # Clamp + smooth: animate the UI from current displayed value toward target.
        try:
            percent_int = int(percent)
        except (TypeError, ValueError):
            percent_int = 0

        percent_int = max(0, min(100, percent_int))

        # Ignore repeated percents. A long trace can emit the same integer
        # thousands of times and would otherwise stall the window.
        if (
            message is None
            and percent_int == getattr(self, "_last_worker_percent", None)
            and self._progress_timer.isActive()
        ):
            return
        self._last_worker_percent = percent_int

        # Map worker-local 0..100 progress into the currently active UI segment.
        segment_start = int(self._progress_segment_start)
        segment_end = int(self._progress_segment_end)
        mapped_percent = segment_start + int(
            ((segment_end - segment_start) * percent_int) / 100
        )
        mapped_percent = max(0, min(100, mapped_percent))
        self._progress_last_reported = mapped_percent

        target = mapped_percent
        if not self._progress_allow_100 and target > 95:
            target = 95

        # Never move backwards unless a new step starts (handled by start_step()).
        self._progress_target = max(self._progress_target, target)

        if not self._progress_timer.isActive():
            self._progress_timer.start()

        # Update label immediately using currently displayed % (not target),
        # so the label matches what the user sees.
        displayed = int(self._progress_displayed)
        self._set_progress_label(self.current_step_message, displayed)

    # Advance the smoothed progress bar in small steps toward ``_progress_target``.
    def _tick_progress_animation(self):
        if self._progress_displayed >= self._progress_target:
            # If we just reached 100, stop the timer until next task.
            if self._progress_target >= 100:
                self._progress_timer.stop()
            return

        # Animate speed depends on jump size: big jumps take longer but still feel responsive.
        remaining = self._progress_target - self._progress_displayed
        if remaining >= 50:
            step = 4
        elif remaining >= 20:
            step = 3
        elif remaining >= 10:
            step = 2
        else:
            step = 1

        self._progress_displayed = min(self._progress_displayed + step, self._progress_target)
        displayed = int(self._progress_displayed)

        self.ui.progressBar.setValue(displayed)
        self._set_progress_label(self.current_step_message, displayed)

    # Update the textual step description while keeping the current percent visible.
    def update_step_label(self, step_message):
        if self._cancel_requested:
            return
        self.current_step_message = step_message

        # Optionally show the step text immediately without bumping the percent value
        current_percent = max(0, int(self.ui.progressBar.value()))

        self._set_progress_label(step_message, current_percent)

    # --- Qt signal wiring ---
    # Bind toolbar and tab controls to controller slots.
    def _connect_signals(self):
        self.ui.load_files_button.clicked.connect(self.load_data)
        self.ui.move_inactive_button.clicked.connect(self.move_to_inactive)
        self.ui.move_active_button.clicked.connect(self.move_to_active)
        self.ui.threshold_button.clicked.connect(self.show_threshold)
        self.ui.size_calc.clicked.connect(self.open_pore_size_dialog)
        self.ui.help_button.clicked.connect(self.open_help_dialog)
        self.ui.plot_all_button.clicked.connect(self.open_advanced_settings)

        self.ui.baseline_check_tab.run_qc_button.clicked.connect(self.run_baseline_qc_from_tab)
        self.ui.baseline_check_tab.show_raw_checkbox.stateChanged.connect(
            self.on_baseline_show_raw_changed
        )

        self.ui.event_detection_tab.event_selected.connect(self.on_event_selected)
        self.ui.event_analysis_tab.kde_roi_requested.connect(self.on_kde_roi_requested)
        self.ui.find_events.clicked.connect(self.run_event_detection)
        self.ui.batch_process_button.clicked.connect(self.run_batch_process)
        self.ui.noise_analysis_tab.run_button.clicked.connect(self.run_noise_analysis)
        self.ui.cancel_button.clicked.connect(self.cancel_running_processes)

        self.ui.resample_button.clicked.connect(self.manual_preview_resample)
        for _w in (
            self.ui.plot_shared_y_min_input,
            self.ui.plot_shared_y_max_input,
            self.ui.plot_scatter_x_min_input,
            self.ui.plot_scatter_x_max_input,
            self.ui.plot_scatter_y_min_input,
            self.ui.plot_scatter_y_max_input,
        ):
            _w.editingFinished.connect(self.apply_plot_axis_limits_from_ui)

    # Track a worker until completion and run it on the shared thread pool.
    def _start_worker(self, worker):
        self._running_workers.append(worker)
        worker.signals.finished.connect(lambda _result, w=worker: self._on_worker_finished(w))
        self.threadpool.start(worker)

    # Drop finished workers and finalize cancel once the pool is idle.
    def _on_worker_finished(self, worker):
        if worker in self._running_workers:
            self._running_workers.remove(worker)
        if self._cancel_requested and self.threadpool.activeThreadCount() == 0:
            self._finalize_cancel_state()

    # Reset progress widgets and logs after cooperative cancellation completes.
    def _finalize_cancel_state(self):
        self.current_step_message = "Aborted"
        self._progress_timer.stop()
        shown_percent = max(0, int(self.ui.progressBar.value()))
        self._set_progress_label("Aborted", shown_percent)
        self.log_message("Processing aborted.")
        self._cancel_requested = False

    # Request cooperative stop of queued/running workers and pending workflows.
    def cancel_running_processes(self):
        has_active = self.threadpool.activeThreadCount() > 0 or len(self._running_workers) > 0
        if not has_active:
            self.log_message("No active process to cancel.")
            return

        self._cancel_requested = True
        self.threadpool.clear()

        for worker in list(self._running_workers):
            if hasattr(worker, "request_cancel"):
                worker.request_cancel()

        # Prevent auto-chained workflows from continuing.
        self.pending_baseline_action = None
        self.pending_event_action = None

        if self.threadpool.activeThreadCount() == 0:
            self._finalize_cancel_state()



    # Restrict subsequent ``update_progress`` mapping to a sub-range of 0..100.
    def _set_progress_segment(self, start_percent: int, end_percent: int):
        start = max(0, min(100, int(start_percent)))
        end = max(start, min(100, int(end_percent)))
        self._progress_segment_start = start
        self._progress_segment_end = end

    def start_step(self, message, reset_progress=True, segment=None):
        """
        Begin a named processing step: reset progress state, optional segment, log.

        Parameters
        ----------
        message : str
            Shown in the console and progress label.
        reset_progress : bool
            When True, clears smoothed progress and sets the bar back to 0 %.
        segment : tuple of int, optional
            ``(start_percent, end_percent)`` window for mapping worker 0..100.
        """
        self.current_step_message = message

        if reset_progress:
            # Reset progress smoothing state for a new top-level function.
            self._progress_allow_100 = False
            self._progress_target = 0
            self._progress_displayed = 0
            self._progress_last_reported = 0
            self._last_worker_percent = None
            self._set_progress_segment(0, 100)
            self.ui.progressBar.setValue(0)

        if segment is not None:
            self._set_progress_segment(segment[0], segment[1])

        self.update_progress(0, message)
        self.log_message(message)

    def finish_step(self, message: str):
        """
        Mark the current step finished: snap progress to 100 % and log completion.

        Parameters
        ----------
        message : str
            Final line appended to the console after the bar reaches 100 %.

        Notes
        -----
        No-op while ``_cancel_requested`` is True so abort paths do not flash success.
        """
        if self._cancel_requested:
            return

        self.current_step_message = ""
        self._progress_allow_100 = True

        # Completion is real: jump directly to 100% (no smoothing lag).
        self._progress_target = 100
        self._progress_displayed = 100
        self._progress_last_reported = 100
        self._progress_timer.stop()
        self.ui.progressBar.setValue(100)
        self._set_progress_label("", 100)
        self.log_message(message)

    # --- User actions (file / plots) ---
    # Open the pore-size calculator with optional guesses from ``active_data``.
    def open_pore_size_dialog(self):
        suggested_voltage_mv = None
        suggested_open_current_na = None
        suggested_open_conductance_ns = None

        if self.active_data is not None:
            voltage_mv = abs(float(self.active_data.biasVoltage))
            mean_current_na = abs(float(np.mean(self.active_data.data)))

            if voltage_mv > 0:
                suggested_voltage_mv = voltage_mv
                suggested_open_current_na = mean_current_na
                suggested_open_conductance_ns = 1000.0 * mean_current_na / voltage_mv

        dialog = PoreSizeDialog(
            self.main_window,
            suggested_voltage_mv=suggested_voltage_mv,
            suggested_open_current_na=suggested_open_current_na,
            suggested_open_conductance_ns=suggested_open_conductance_ns,
        )
        dialog.exec_()

    # Open the in-app usage guide and troubleshooting help.
    def open_help_dialog(self):
        dialog = HelpDialog(self.main_window)
        dialog.exec_()

    # Open advanced settings dialog and apply edited values.
    def open_advanced_settings(self):
        current_values = {
            "decimationFactor": int(self.ui.decimationFactor_input.text() or 50),
            "f_pass_kHz": float(self.ui.f_pass_kHz_input.text() or 100.0),
            "n_pad": int(self.advanced_settings.get("n_pad", 2)),
            "min_blockage_percent": float(self.ui.min_blockage_input.text() or 10.0),
            "deviation_sigma": float(self.ui.deviation_sigma_input.text() or 2.0),
            "negative_threshold": float(self.ui.baseline_check_tab.negative_threshold_input.text() or -5.0),
            "mean_threshold": float(self.ui.baseline_check_tab.mean_threshold_input.text() or 0.10),
            "std_threshold": float(self.ui.baseline_check_tab.std_threshold_input.text() or 1.25),
            "min_spacing": float(self.advanced_settings.get("min_spacing", 0.1)),
            "min_duration": float(self.advanced_settings.get("min_duration", 0.004)),
            "max_duration": float(self.advanced_settings.get("max_duration", 100.0)),
            "baseline_min": float(self.advanced_settings.get("baseline_min", 2.0)),
            "SSA_Method": bool(self.advanced_settings.get("SSA_Method", True)),
            "SSA_limit": float(self.advanced_settings.get("SSA_limit", 0.02)),
            "save_event_steps": bool(self.advanced_settings.get("save_event_steps", False)),
            "event_end_first_above": bool(self.advanced_settings.get("event_end_first_above", False)),
            "refine_edges_above_threshold": bool(self.advanced_settings.get("refine_edges_above_threshold", False)),
            "ssa_edge_method": str(self.advanced_settings.get("ssa_edge_method", "ssa")),
            "ssa_edge_strength": float(self.advanced_settings.get("ssa_edge_strength", 2.0)),
            "scatter_threshold_percent": float(self.advanced_settings.get("scatter_threshold_percent", 0.05)),
            "scatter_max_points_per_event": int(self.advanced_settings.get("scatter_max_points_per_event", 10)),
            "scatter_ignore_edge_points": int(self.advanced_settings.get("scatter_ignore_edge_points", 32)),
            "scatter_ddy_thresh": float(self.advanced_settings.get("scatter_ddy_thresh", 0.0)),
            "scatter_alpha": float(self.advanced_settings.get("scatter_alpha", 0.05)),
            "scatter_binwidth_x": float(self.advanced_settings.get("scatter_binwidth_x", 0.2)),
            "scatter_binwidth_y": float(self.advanced_settings.get("scatter_binwidth_y", 0.2)),
            "kde_max_centers": int(self.advanced_settings.get("kde_max_centers", 3)),
            "kde_secondary_class_enabled": bool(
                self.advanced_settings.get("kde_secondary_class_enabled", True)
            ),
            "kde_secondary_blockage_min": float(
                self.advanced_settings.get("kde_secondary_blockage_min", 1.5)
            ),
            "kde_secondary_blockage_max": float(
                self.advanced_settings.get("kde_secondary_blockage_max", 4.0)
            ),
            "kde_secondary_duration_us_min": float(
                self.advanced_settings.get("kde_secondary_duration_us_min", 20.0)
            ),
            "kde_secondary_duration_us_max": float(
                self.advanced_settings.get("kde_secondary_duration_us_max", 40.0)
            ),
            "kde_secondary_min_points": int(
                self.advanced_settings.get("kde_secondary_min_points", 100)
            ),
            "plot_shared_y_min": float(self.ui.plot_shared_y_min_input.text() or -0.5),
            "plot_shared_y_max": float(self.ui.plot_shared_y_max_input.text() or 20.0),
            "plot_scatter_x_min": float(self.ui.plot_scatter_x_min_input.text() or -6.0),
            "plot_scatter_x_max": float(self.ui.plot_scatter_x_max_input.text() or -2.0),
            "plot_scatter_y_min": float(self.ui.plot_scatter_y_min_input.text() or 0.0),
            "plot_scatter_y_max": float(self.ui.plot_scatter_y_max_input.text() or 6.5),
        }
        dialog = AdvancedSettingsDialog(
            self.main_window,
            initial_values=current_values,
            defaults=current_values,
        )
        result = dialog.exec_()
        if result != dialog.Accepted:
            return

        values = dialog.get_values()
        if values is None:
            return
        # Dialog may not expose all keys; preserve current values for missing fields.
        values = {**current_values, **values}

        self.ui.decimationFactor_input.setText(str(values["decimationFactor"]))
        self.ui.f_pass_kHz_input.setText(str(values["f_pass_kHz"]))
        self.ui.min_blockage_input.setText(str(values["min_blockage_percent"]))
        self.ui.deviation_sigma_input.setText(str(values["deviation_sigma"]))
        self.ui.baseline_check_tab.negative_threshold_input.setText(str(values["negative_threshold"]))
        self.ui.baseline_check_tab.mean_threshold_input.setText(str(values["mean_threshold"]))
        self.ui.baseline_check_tab.std_threshold_input.setText(str(values["std_threshold"]))
        self.ui.plot_shared_y_min_input.setText(str(values["plot_shared_y_min"]))
        self.ui.plot_shared_y_max_input.setText(str(values["plot_shared_y_max"]))
        self.ui.plot_scatter_x_min_input.setText(str(values["plot_scatter_x_min"]))
        self.ui.plot_scatter_x_max_input.setText(str(values["plot_scatter_x_max"]))
        self.ui.plot_scatter_y_min_input.setText(str(values["plot_scatter_y_min"]))
        self.ui.plot_scatter_y_max_input.setText(str(values["plot_scatter_y_max"]))

        for key in self.advanced_settings:
            if key in values:
                self.advanced_settings[key] = values[key]

        self.apply_plot_axis_limits_from_ui()

    def clear_all_plots_for_new_dataset(self):
        """Clear all plot widgets before loading a new dataset."""
        self._cleanup_dataset(self.preview_data)
        self._cleanup_dataset(self.active_data)
        if self.full_data is not self.active_data:
            self._cleanup_dataset(self.full_data)
        self.full_data = None
        self.active_data = None
        self.preview_data = None
        self._full_resample_ready = False
        self._all_short_names_in_order = []
        self._short_name_to_index = {}
        self._active_indices = []
        self._inactive_indices = []
        # Data viewer
        self.ui.data_viewer_tab.ax.clear()
        self.ui.data_viewer_tab.ax.set_xlabel("Time [s]")
        self.ui.data_viewer_tab.ax.set_ylabel("Current [nA]")
        self.ui.data_viewer_tab.canvas.draw_idle()

        # Baseline check
        self.ui.baseline_check_tab.ax.clear()
        self.ui.baseline_check_tab.ax.set_xlabel("Time [s]")
        self.ui.baseline_check_tab.ax.set_ylabel("Current [nA]")
        self.ui.baseline_check_tab.canvas.draw_idle()

        # Event detection
        self.ui.event_detection_tab.set_events(None)
        self.ui.event_detection_tab.clear_scatter_plot()
        self.ui.event_detection_tab.clear_event_plot()
        self.ui.event_detection_tab.reset_general_info()
        self.ui.event_detection_tab.reset_event_info()

        # Event analysis
        self.ui.event_analysis_tab.clear_plots()

        # Noise analysis
        self.ui.noise_analysis_tab.clear_plots()
        self.ui.noise_analysis_tab.reset_metrics()

        # Also clear cached event container
        self.events = None
        self._baseline_flagged_regions = None
        self._baseline_flagged_files_signature = None
        self.ui.loaded_files_label.setText("Loaded files: -")


    def load_data(self):
        """
        Prompt for log files, reset UI state, and start ``LoaderWorker`` on the pool.

        Flow:
        1) Ask user for file paths.
        2) Clear previous plots/datasets and reset preview flags.
        3) Start ``LoaderWorker`` with preview callback wiring.

        Progress segment ``(0, 35)`` covers counting/reading until ``load_finished``.
        """
        filetype = self.ui.filetype_combo.currentText().strip().lower()
        if filetype.startswith(".pkl"):
            self._load_events_pkl()
            return

        files, _ = QFileDialog.getOpenFileNames(
            self.main_window,
            "Select file",
            "",
            "Log Files (*.log);;All Files (*)"
        )

        if not files:
            return

        self._last_loaded_data_dir = str(Path(files[0]).resolve().parent)
        self.clear_all_plots_for_new_dataset()
        self._loading_preview_plotted = False
        self._loading_preview_resampled = False
        self._waiting_preview_plot_before_load_resume = False
        self._full_resample_ready = False
        self.start_step("Loading data", reset_progress=True, segment=(0, 35))

        loader_worker: LoaderWorker = LoaderWorker(
            fileList = files,
            cores = 0,
        )
        self.loader_worker = loader_worker

        # Connect worker signals
        loader_worker.signals.log.connect(self.log_worker_message)
        loader_worker.signals.progress.connect(self.update_progress)
        loader_worker.signals.step.connect(self.update_step_label)
        loader_worker.signals.error.connect(self.log_error)
        loader_worker.signals.preview_ready.connect(self.on_loading_preview_ready)
        loader_worker.signals.finished.connect(self.load_finished)


        # Run loader on the shared QThreadPool
        self._start_worker(loader_worker)

    def _reset_metadata_labels(self):
        for key in self.ui.meta_labels:
            self.ui.meta_labels[key].setText("-")
        for key in self.ui.meta_units:
            self.ui.meta_units[key].setText("")

    def _load_events_pkl(self):
        """Load a saved ``EventContainer`` and rebuild event plots."""
        pkl_path, _ = QFileDialog.getOpenFileName(
            self.main_window,
            "Select events file",
            "",
            "Pickle Files (*.pkl);;All Files (*)",
        )
        if not pkl_path:
            return

        self.clear_all_plots_for_new_dataset()

        try:
            events = load_events_pkl(pkl_path)
        except Exception as exc:
            self.log_error(f"Failed to load events pickle: {exc}")
            return

        file_list = list(getattr(events, "file_list", None) or [])
        if file_list:
            self.initialize_file_lists(file_list)
            loaded_label = self._format_loaded_file_prefixes(file_list)
        else:
            self.full_file_paths = []
            self._all_short_names_in_order = []
            self._short_name_to_index = {}
            self._active_indices = []
            self._inactive_indices = []
            self.active_files = set()
            self.inactive_files = set()
            self.update_file_lists_ui()
            loaded_label = Path(pkl_path).name

        self._reset_metadata_labels()
        self.ui.loaded_files_label.setText(
            f"Loaded events ({len(events)}): {loaded_label}"
        )
        self.log_message(f"Loaded {len(events)} events from {pkl_path}")
        self.ui.panel_widget.setCurrentWidget(self.ui.event_detection_tab)
        self.start_step(
            "Preparing event plots",
            reset_progress=True,
            segment=(0, 100),
        )
        self._start_event_plot_prep(
            events,
            save_after=False,
            done_message="Event plots ready",
        )

    def _source_paths_for_events_save(self):
        if self.active_data is not None:
            paths = safe_path_list(getattr(self.active_data, "files", None))
            if paths:
                return paths
        if self.full_data is not None:
            paths = safe_path_list(getattr(self.full_data, "files", None))
            if paths:
                return paths
        if self.events is not None:
            paths = safe_path_list(getattr(self.events, "file_list", None))
            if paths:
                return paths
        if self._last_loaded_data_dir:
            return [str(self._last_loaded_data_dir)]
        return []

    def _resolve_step_plots_dir(self):
        if not bool(self.advanced_settings.get("save_event_steps", False)):
            return None
        return resolve_event_step_plots_dir(self._source_paths_for_events_save())

    def _save_events_if_enabled(self, events):
        if not self.ui.save_events_pkl_checkbox.isChecked():
            return

        source_paths = self._source_paths_for_events_save()
        _agent_log(
            "A",
            "Controller._save_events_if_enabled",
            "save requested",
            {"n_source_paths": len(source_paths), "n_events": len(events)},
        )
        if not source_paths:
            self.log_error("Could not determine source folder for saving events.")
            return

        try:
            events.kde_analysis = self.ui.event_analysis_tab.get_kde_analysis_state()
            pkl_path = save_events_for_source_files(events, source_paths)
        except Exception as exc:
            _agent_log(
                "D",
                "Controller._save_events_if_enabled",
                "save failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            self.log_error(f"Failed to save events pickle: {exc}")
            return

        if pkl_path is None:
            self.log_error("Could not determine source folder for saving events.")
            return

        _agent_log(
            "A",
            "Controller._save_events_if_enabled",
            "save succeeded",
            {"pkl_path": str(pkl_path)},
        )
        self.log_message(f"Events saved to {pkl_path}")

    def _event_plot_prep_params(self):
        """Scatter-reduction and KDE settings for background plot preparation."""
        settings = self.advanced_settings
        return {
            "scatter_threshold_percent": float(settings.get("scatter_threshold_percent", 0.05)),
            "scatter_max_points_per_event": int(settings.get("scatter_max_points_per_event", 10)),
            "scatter_ignore_edge_points": int(settings.get("scatter_ignore_edge_points", 32)),
            "scatter_ddy_thresh": float(settings.get("scatter_ddy_thresh", 0.0)),
            "scatter_binwidth_x": float(settings.get("scatter_binwidth_x", 0.2)),
            "scatter_binwidth_y": float(settings.get("scatter_binwidth_y", 0.2)),
            "kde_secondary_class_enabled": bool(
                settings.get("kde_secondary_class_enabled", True)
            ),
            "kde_secondary_blockage_min": float(settings.get("kde_secondary_blockage_min", 1.5)),
            "kde_secondary_blockage_max": float(settings.get("kde_secondary_blockage_max", 4.0)),
            "kde_secondary_duration_us_min": float(
                settings.get("kde_secondary_duration_us_min", 20.0)
            ),
            "kde_secondary_duration_us_max": float(
                settings.get("kde_secondary_duration_us_max", 40.0)
            ),
            "kde_secondary_min_points": int(settings.get("kde_secondary_min_points", 100)),
        }

    def _start_event_plot_prep(self, events, *, save_after, done_message):
        """Build scatter points and KDE grids off the GUI thread."""
        worker = EventPlotPrepWorker(events, self._event_plot_prep_params())
        worker.save_after = save_after
        worker.done_message = done_message
        worker.signals.log.connect(self.log_worker_message)
        worker.signals.progress.connect(self.update_progress)
        worker.signals.step.connect(self.update_step_label)
        worker.signals.error.connect(self.log_error)
        worker.signals.finished.connect(
            lambda result, prep=worker: self.on_event_plot_prep_finished(result, prep)
        )
        self.event_plot_worker = worker
        self._start_worker(worker)

    def on_event_plot_prep_finished(self, result, worker):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Preparing event plots failed.")
            return
        self._show_prepared_events(
            result.get("events"),
            result.get("scatter_data"),
            result.get("scatter_display"),
            save_after=bool(getattr(worker, "save_after", False)),
            done_message=str(getattr(worker, "done_message", "Event plots ready")),
        )

    def on_kde_roi_requested(self, request_id, slot_idx, x_values, y_values, x_min, x_max, y_min, y_max):
        """Run a manual KDE-center search without blocking the window."""
        worker = KdeRoiWorker(
            request_id,
            slot_idx,
            x_values,
            y_values,
            (x_min, x_max, y_min, y_max),
            KDE_MANUAL_MIN_POINTS,
        )
        worker.signals.error.connect(self.log_error)
        worker.signals.finished.connect(self.on_kde_roi_finished)
        self._start_worker(worker)

    def on_kde_roi_finished(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.ui.event_analysis_tab.kde_status_label.setText("KDE center failed")
            return
        self.ui.event_analysis_tab.apply_kde_roi_result(
            result.get("request_id"),
            result.get("slot_idx"),
            result.get("center"),
            result.get("bounds"),
        )

    def _show_prepared_events(
        self,
        events,
        scatter_data,
        scatter_display,
        *,
        save_after,
        done_message,
    ):
        try:
            self._present_events_in_ui(events, scatter_data, scatter_display)
        except Exception as exc:
            _agent_log(
                "E",
                "Controller._show_prepared_events",
                "present events failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            self.log_error(f"Failed to display events: {exc}")
            return
        if save_after and events is not None:
            self._save_events_if_enabled(events)
        self.finish_step(done_message)

    def _present_events_in_ui(self, events, scatter_data=None, scatter_display=None):
        """Draw event tabs from arrays a worker already prepared."""
        if scatter_data is None:
            scatter_data = {"x": [], "y": [], "event_indices": np.asarray([], dtype=int)}

        self.events = events
        self.ui.event_detection_tab.set_events(events)
        x_lim, y_lim = self._scatter_limits_or_default()
        scatter_plot_kwargs = dict(
            alpha=float(self.advanced_settings.get("scatter_alpha", 0.05)),
            binwidth_x=float(self.advanced_settings.get("scatter_binwidth_x", 0.2)),
            binwidth_y=float(self.advanced_settings.get("scatter_binwidth_y", 0.2)),
            x_lim=x_lim,
            y_lim=y_lim,
            scatter_display=scatter_display,
        )
        try:
            self.ui.event_detection_tab.plot_scatter_data(
                scatter_data,
                **scatter_plot_kwargs,
            )
        except Exception as exc:
            _agent_log(
                "E",
                "Controller._present_events_in_ui",
                "event detection scatter plot failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            self.log_error(f"Failed to plot event scatter: {exc}")

        try:
            self.ui.event_analysis_tab.plot_scatter_data(
                scatter_data,
                **scatter_plot_kwargs,
            )
        except Exception as exc:
            _agent_log(
                "E",
                "Controller._present_events_in_ui",
                "event analysis scatter plot failed",
                {"error_type": type(exc).__name__, "error": str(exc)},
            )
            self.log_error(f"Failed to plot event analysis scatter: {exc}")
        else:
            saved_kde = getattr(events, "kde_analysis", None)
            if saved_kde:
                try:
                    self.ui.event_analysis_tab.apply_kde_analysis_state(saved_kde)
                except Exception as exc:
                    _agent_log(
                        "E",
                        "Controller._present_events_in_ui",
                        "restore kde analysis failed",
                        {"error_type": type(exc).__name__, "error": str(exc)},
                    )
                    self.log_error(f"Failed to restore saved KDE analysis: {exc}")

        self.ui.event_detection_tab.update_general_info(len(events))
        self.ui.event_detection_tab.reset_event_info()
        self.ui.event_detection_tab.clear_event_plot()

    # Merge ``LoaderWorker`` output into ``full_data``/``active_data`` and resume plotting.
    def load_finished(self,full_data):
        """
        Finalize initial load and kick off post-load visualization/resampling chain.

        Side effects:
        - replaces ``full_data`` and ``active_data``,
        - refreshes file lists and metadata widgets,
        - starts raw/resampled preview plotting depending on preview readiness,
        - starts one background full-dataset resample cache build.
        """
        if self._cancel_requested:
            return
        if full_data is None:
            return

        self.loader_worker = None
        self.log_message("Data loaded")

        self._cleanup_dataset(self.preview_data)
        self._cleanup_dataset(self.active_data)
        if self.full_data is not self.active_data:
            self._cleanup_dataset(self.full_data)
        self.full_data = full_data
        self.active_data = full_data #initially all data are active
        loaded_paths = safe_path_list(getattr(full_data, "files", None))
        if loaded_paths:
            self._last_loaded_data_dir = str(Path(loaded_paths[0]).resolve().parent)

        # Keep an already prepared preview (including resampled preview) that was
        # generated while loading. Only rebuild if no preview exists yet.
        if self.preview_data is None:
            self.preview_data = extract_preview_pyporedata(self.active_data, max_files=10)

        # UI updates
        self.initialize_file_lists(full_data.files)
        loaded_prefixes = self._format_loaded_file_prefixes(full_data.files)
        self.ui.loaded_files_label.setText(f"Loaded files: {loaded_prefixes}")
        self.update_metadata()

        # Step 1: Raw Plot
        if self._loading_preview_plotted:
            # Preview has already been plotted (and usually resampled) while loading.
            if self._loading_preview_resampled:
                self.start_resampled_plot(reset_progress=False, segment=(85, 100))
            else:
                self.start_resampling(reset_progress=False, segment=(55, 85))
        else:
            self.start_raw_plot()

        # Cache full-dataset resampling once after load with standard parameters.
        self.start_full_data_resampling_with_defaults()

    # On loading preview ready.
    def on_loading_preview_ready(self, preview_data):
        """
        Receive early preview payload from loader and draw first-look raw plot.

        This callback intentionally runs before full loading completes so the UI
        shows useful data quickly while the loader continues in background.
        """
        if self._cancel_requested or self._loading_preview_plotted:
            return
        if preview_data is None:
            return

        self.preview_data = preview_data
        self._loading_preview_plotted = True
        self._loading_preview_resampled = False
        preview_files = list(getattr(self.preview_data, "files", []) or [])
        if preview_files:
            preview_dirs = sorted(
                {
                    os.path.basename(os.path.dirname(path)) or os.path.dirname(path)
                    for path in preview_files
                }
            )
            if len(preview_dirs) == 1:
                self.log_message(f"Preview ready. Loaded folder: {preview_dirs[0]}")
            else:
                loaded_info = ", ".join(preview_dirs)
                self.log_message(f"Preview ready. Loaded folders: {loaded_info}")
        else:
            self.log_message("Preview ready (first 10 files).")

        plot_worker = PlotWorker(
            data=self.preview_data,
            plot_raw=True,
            plot_resampled=False,
            plot_threshold=False,
            clear_axes=True,
        )
        plot_worker.signals.error.connect(self.log_error)
        plot_worker.signals.finished.connect(self.on_loading_preview_plot_finished)
        self._start_worker(plot_worker)

    # On loading preview plot finished.
    def on_loading_preview_plot_finished(self, prepared_data):
        if self._cancel_requested:
            self._notify_loader_preview_processed()
            return
        if prepared_data is None:
            self._notify_loader_preview_processed()
            return
        self.ui.data_viewer_tab.apply_plot_data(
            prepared_data,
            y_lim=self._shared_y_limits_or_default(),
        )
        self.log_message("Preview plotted. Resampling preview before loading continues.")

        # During loading we always use standard parameters for preview resampling.
        params = self.get_default_processing_parameters()

        resample_worker = ResampleWorker(
            pyporedata=self.preview_data,
            params=params,
            cores=0,
        )
        resample_worker.signals.log.connect(self.log_worker_message)
        resample_worker.signals.progress.connect(self.update_progress)
        resample_worker.signals.step.connect(self.update_step_label)
        resample_worker.signals.error.connect(self.log_error)
        resample_worker.signals.finished.connect(self.on_loading_preview_resample_finished)
        self._start_worker(resample_worker)

    # On loading preview resample finished.
    def on_loading_preview_resample_finished(self, preview_data):
        if self._cancel_requested:
            self._notify_loader_preview_processed()
            return
        if preview_data is None:
            self._notify_loader_preview_processed()
            return

        self.preview_data = preview_data
        self._loading_preview_resampled = True
        self.log_message("Preview resampling finished. Plotting resampled preview before continuing load.")
        self._waiting_preview_plot_before_load_resume = True
        self.start_resampled_plot(reset_progress=False, segment=(35, 55))

    # Notify loader preview processed.
    def _notify_loader_preview_processed(self):
        if self.loader_worker is not None:
            self.loader_worker.notify_preview_processed()

    # Start raw plot.
    def start_raw_plot(self, reset_progress=False, segment=(35, 55)):
        if self.preview_data is None:
            self.log_error("No preview data available for raw plot.")
            return

        self.start_step("Preparing raw plot", reset_progress=reset_progress, segment=segment)
        self._raw_plot_segment = segment

        plot_worker = PlotWorker(
            data=self.preview_data,
            plot_raw=True,
            plot_resampled=False,
            plot_threshold=False,
            clear_axes=True,
        )

        plot_worker.signals.log.connect(self.log_worker_message)
        plot_worker.signals.progress.connect(self.update_progress)
        plot_worker.signals.step.connect(self.update_step_label)
        plot_worker.signals.error.connect(self.log_error)
        plot_worker.signals.finished.connect(self.on_raw_plot_finished)

        self._start_worker(plot_worker)

    # On raw plot finished.
    def on_raw_plot_finished(self, prepared_data):
        if self._cancel_requested:
            return
        if prepared_data is None:
            self.log_error("Raw plot failed.")
            return

        self.ui.data_viewer_tab.apply_plot_data(
            prepared_data,
            y_lim=self._shared_y_limits_or_default(),
        )
        self.log_message("Raw plot finished")

        if (
            hasattr(self.preview_data, "resampled")
            and self.preview_data.resampled is not None
            and isinstance(getattr(self.preview_data, "resample_settings", None), dict)
        ):
            if self._raw_plot_segment == (20, 45):
                self.start_resampled_plot(reset_progress=False, segment=(80, 100))
            else:
                self.start_resampled_plot(reset_progress=False, segment=(85, 100))
            return

        if self._raw_plot_segment == (20, 45):
            self.start_resampling(reset_progress=False, segment=(45, 80))
        else:
            self.start_resampling(reset_progress=False, segment=(55, 85))

    # Get processing parameters.
    def get_processing_parameters(self) -> dict | None:
        try:
            return {
                "decimationFactor": int(self.ui.decimationFactor_input.text() or 50),
                "f_pass_kHz": float(self.ui.f_pass_kHz_input.text() or 100),
                "n_pad": int(self.advanced_settings.get("n_pad", 2)),
                "min_blockage_ratio": float(self.ui.min_blockage_input.text() or 5) / 100,
                "deviation_sigma": float(self.ui.deviation_sigma_input.text() or 2),
            }
        except ValueError:
            self.log_error("Invalid processing parameters.")
            return None

    # Get default processing parameters.
    def get_default_processing_parameters(self) -> dict:
        return {
            "decimationFactor": 50,
            "f_pass_kHz": 100.0,
            "n_pad": int(self.advanced_settings.get("n_pad", 2)),
            "min_blockage_ratio": 0.10,
            "deviation_sigma": 2.0,
        }

    # Dataset needs resampling.
    def _dataset_needs_resampling(self, dataset, params):
        if dataset is None:
            return True
        if not hasattr(dataset, "resampled") or dataset.resampled is None:
            return True
        settings = getattr(dataset, "resample_settings", None)
        if not isinstance(settings, dict):
            return True
        return (
            settings.get("decimationFactor") != params.get("decimationFactor")
            or settings.get("f_pass_kHz") != params.get("f_pass_kHz")
            or settings.get("n_pad", 2) != params.get("n_pad", 2)
        )

    # Shared y limits.
    def _shared_y_limits(self):
        try:
            ymin = float(self.ui.plot_shared_y_min_input.text().strip())
            ymax = float(self.ui.plot_shared_y_max_input.text().strip())
            if ymax <= ymin:
                return None
            return ymin, ymax
        except ValueError:
            return None

    # Shared y limits or default.
    def _shared_y_limits_or_default(self):
        y = self._shared_y_limits()
        return y if y is not None else (-0.5, 20.0)

    # Scatter limits.
    def _scatter_limits(self):
        try:
            xa = float(self.ui.plot_scatter_x_min_input.text().strip())
            xb = float(self.ui.plot_scatter_x_max_input.text().strip())
            ya = float(self.ui.plot_scatter_y_min_input.text().strip())
            yb = float(self.ui.plot_scatter_y_max_input.text().strip())
            if xb <= xa or yb <= ya:
                return None
            return (xa, xb), (ya, yb)
        except ValueError:
            return None

    # Scatter limits or default.
    def _scatter_limits_or_default(self):
        z = self._scatter_limits()
        if z is None:
            return (-6.0, -2.0), (0.0, 6.5)
        return z[0], z[1]

    # Apply plot axis limits from ui.
    def apply_plot_axis_limits_from_ui(self):
        yl = self._shared_y_limits()
        if yl is None:
            self.log_error("Invalid Y limits for Data Viewer / Baseline.")
        else:
            self.ui.data_viewer_tab.ax.set_ylim(yl[0], yl[1])
            self.ui.data_viewer_tab.canvas.draw_idle()
            self.ui.baseline_check_tab.ax.set_ylim(yl[0], yl[1])
            self.ui.baseline_check_tab.canvas.draw_idle()

        sl = self._scatter_limits()
        if sl is None:
            self.log_error("Invalid scatter axis limits.")
        elif self.ui.event_detection_tab.has_scatter_plot():
            self.ui.event_detection_tab.apply_scatter_axis_limits(sl[0], sl[1])
            if self.ui.event_analysis_tab.has_scatter_plot():
                self.ui.event_analysis_tab.apply_scatter_axis_limits(sl[0], sl[1])

    # Manual preview resample.
    def manual_preview_resample(self):
        if self.full_data is None:
            self.log_error("No data loaded.")
            return

        params = self.get_processing_parameters()
        if params is None:
            return

        if not self._dataset_needs_resampling(self.full_data, params):
            self.log_message("All data are already resampled with the current parameters.")
            return

        self.start_step(
            "Resampling full dataset (current parameters)",
            reset_progress=True,
            segment=(0, 100),
        )
        self._full_resample_ready = False
        worker = ResampleWorker(
            pyporedata=self.full_data,
            params=params,
            cores=0,
        )
        worker.signals.log.connect(self.log_worker_message)
        worker.signals.progress.connect(self.update_progress)
        worker.signals.step.connect(self.update_step_label)
        worker.signals.error.connect(self.log_error)
        worker.signals.finished.connect(self.on_full_data_resample_finished)
        self._start_worker(worker)

    # Start full data resampling with defaults.
    def start_full_data_resampling_with_defaults(self):
        """
        Precompute full-dataset resampling cache with fixed default parameters.

        This cache enables later operations (threshold/event/noise workflows) to
        avoid repeated expensive full resampling when parameters are unchanged.
        """
        if self.full_data is None:
            return
        default_params = self.get_default_processing_parameters()
        if not self._dataset_needs_resampling(self.full_data, default_params):
            return

        self.start_step(
            "Resampling full dataset (default parameters)",
            reset_progress=False,
            segment=(85, 100),
        )
        self._full_resample_ready = False
        worker = ResampleWorker(
            pyporedata=self.full_data,
            params=default_params,
            cores=0,
        )
        worker.signals.log.connect(self.log_worker_message)
        worker.signals.progress.connect(self.update_progress)
        worker.signals.step.connect(self.update_step_label)
        worker.signals.error.connect(self.log_error)
        worker.signals.finished.connect(self.on_full_data_resample_finished)
        self._start_worker(worker)

    # On full data resample finished.
    def on_full_data_resample_finished(self, full_data):
        if self._cancel_requested:
            return
        if full_data is None:
            self.log_error("Full-dataset resampling failed.")
            return

        self.full_data = full_data
        self._full_resample_ready = True

        rebuilt_active = extract_active_pyporedata_by_indices(
            self.full_data,
            self._active_indices,
        )
        if rebuilt_active is not None:
            if self.active_data is not self.full_data:
                self._cleanup_dataset(self.active_data)
            self.active_data = rebuilt_active
        else:
            self.active_data = self.full_data

        self._cleanup_dataset(self.preview_data)
        self.preview_data = extract_preview_pyporedata(self.active_data, max_files=10)
        self.update_metadata()
        self.finish_step("Full dataset resampled and cached for all files.")
        self._clear_non_data_viewer_plots_after_resample()
        self.start_resampled_plot(reset_progress=False, segment=(0, 100))

    # Clear non data viewer plots after resample.
    def _clear_non_data_viewer_plots_after_resample(self):
        self.ui.baseline_check_tab.ax.clear()
        self.ui.baseline_check_tab.ax.set_xlabel("Time [s]")
        self.ui.baseline_check_tab.ax.set_ylabel("Current [nA]")
        self.ui.baseline_check_tab.canvas.draw_idle()

        self.ui.event_detection_tab.set_events(None)
        self.ui.event_detection_tab.clear_scatter_plot()
        self.ui.event_detection_tab.clear_event_plot()
        self.ui.event_detection_tab.reset_general_info()
        self.ui.event_detection_tab.reset_event_info()
        self.events = None

        self.ui.event_analysis_tab.clear_plots()
        self.ui.noise_analysis_tab.clear_plots()
        self.ui.noise_analysis_tab.reset_metrics()

    # Start resampling.
    def start_resampling(self, reset_progress=False, segment=(55, 85)):
        if self.preview_data is None:
            self.log_error("No preview data available for resampling.")
            return

        params = self.get_processing_parameters()
        if params is None:
            return

        self.start_step("Resampling preview data", reset_progress=reset_progress, segment=segment)
        self._resampling_segment = segment

        resample_worker = ResampleWorker(
            pyporedata=self.preview_data,
            params=params,
            cores=0,
        )

        resample_worker.signals.log.connect(self.log_worker_message)
        resample_worker.signals.progress.connect(self.update_progress)
        resample_worker.signals.step.connect(self.update_step_label)
        resample_worker.signals.error.connect(self.log_error)
        resample_worker.signals.finished.connect(self.on_preview_resample_finished)

        self._start_worker(resample_worker)

    # On preview resample finished.
    def on_preview_resample_finished(self, preview_data):
        if self._cancel_requested:
            return
        if preview_data is None:
            self.log_error("Preview resampling failed.")
            return

        self.preview_data = preview_data
        self.log_message("Preview resampling finished")
        self.update_metadata()

        if self._resampling_segment == (45, 80):
            self.start_resampled_plot(reset_progress=False, segment=(80, 100))
        else:
            self.start_resampled_plot(reset_progress=False, segment=(85, 100))

    # Start resampled plot.
    def start_resampled_plot(self, reset_progress=False, segment=(85, 100)):
        if self.preview_data is None:
            self.log_error("No preview data available.")
            return

        if not hasattr(self.preview_data, "resampled") or self.preview_data.resampled is None:
            self.log_error("Preview data has not been resampled yet.")
            return

        self.start_step(
            "Preparing resampled preview plot",
            reset_progress=reset_progress,
            segment=segment,
        )

        plot_worker = PlotWorker(
            data=self.preview_data,
            plot_raw=False,
            plot_resampled=True,
            plot_threshold=False,
            clear_axes=False,
        )

        plot_worker.signals.log.connect(self.log_worker_message)
        plot_worker.signals.progress.connect(self.update_progress)
        plot_worker.signals.step.connect(self.update_step_label)
        plot_worker.signals.error.connect(self.log_error)
        plot_worker.signals.finished.connect(self.on_resampled_plot_finished)

        self._start_worker(plot_worker)

    # On resampled plot finished.
    def on_resampled_plot_finished(self, prepared_data):
        if self._cancel_requested:
            return
        if prepared_data is None:
            self.log_error("Resampled preview plot failed.")
            if self._waiting_preview_plot_before_load_resume:
                self._waiting_preview_plot_before_load_resume = False
                self._notify_loader_preview_processed()
            return

        self.ui.data_viewer_tab.apply_plot_data(
            prepared_data,
            y_lim=self._shared_y_limits_or_default(),
        )
        if self._waiting_preview_plot_before_load_resume:
            self._waiting_preview_plot_before_load_resume = False
            # Switch UI progress context back to background file loading.
            self._set_progress_segment(55, 85)
            self.update_step_label("Loading remaining files")
            self.log_message("Resampled preview plotted. Continuing remaining file loading.")
            self._notify_loader_preview_processed()
            return

        if not self._full_resample_ready and self.full_data is not None:
            self.log_message("Preview ready. Waiting for full dataset resampling...")
            return

        self.finish_step("Resampled preview plot finished")

        if self.pending_data_viewer_action == "show_threshold":
            self.pending_data_viewer_action = None
            self.show_threshold_in_data_viewer()

    # Refresh after active file change.
    def refresh_after_active_file_change(self):
        if self.full_data is None:
            self.log_error("No full dataset loaded.")
            return

        self.start_step("Applying active file selection", reset_progress=True, segment=(0, 20))

        self.active_worker = ActiveDataWorker(
            full_data=self.full_data,
            active_indices=self._active_indices,
            max_preview_files=10,
        )

        self.active_worker.signals.log.connect(self.log_worker_message)
        self.active_worker.signals.progress.connect(self.update_progress)
        self.active_worker.signals.step.connect(self.update_step_label)
        self.active_worker.signals.error.connect(self.log_error)
        self.active_worker.signals.finished.connect(self.on_active_data_refresh_finished)

        self._start_worker(self.active_worker)

    # On active data refresh finished.
    def on_active_data_refresh_finished(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Refreshing active data failed.")
            return

        active_data, preview_data = result

        self._cleanup_dataset(self.preview_data)
        if self.active_data is not self.full_data:
            self._cleanup_dataset(self.active_data)
        self.active_data = active_data
        self.preview_data = preview_data

        self.update_metadata()
        self.log_message("Active file selection applied")

        self.start_raw_plot(reset_progress=False, segment=(20, 45))


    # Initialize file lists.
    def initialize_file_lists(self, file_list):
        self.full_file_paths = file_list

        self._all_short_names_in_order = [extract_short_name(path) for path in file_list]
        self._short_name_to_index = {
            short_name: i for i, short_name in enumerate(self._all_short_names_in_order)
        }
        self._active_indices = list(range(len(self._all_short_names_in_order)))
        self._inactive_indices = []
        self._sync_selection_sets_from_indices()

        self.update_file_lists_ui()

    # Sync selection sets from indices.
    def _sync_selection_sets_from_indices(self):
        self.active_files = {
            self._all_short_names_in_order[i] for i in self._active_indices
        }
        self.inactive_files = {
            self._all_short_names_in_order[i] for i in self._inactive_indices
        }

    # Rebuild active preview from indices.
    def _rebuild_active_preview_from_indices(self):
        if self.full_data is None:
            return

        rebuilt_active = extract_active_pyporedata_by_indices(
            self.full_data,
            self._active_indices,
        )
        if rebuilt_active is None:
            return

        self._cleanup_dataset(self.preview_data)
        if self.active_data is not self.full_data:
            self._cleanup_dataset(self.active_data)

        self.active_data = rebuilt_active
        self.preview_data = extract_preview_pyporedata(self.active_data, max_files=10)
        self.update_metadata()

    # Deactivate short name.
    def _deactivate_short_name(self, short_name):
        idx = self._short_name_to_index.get(short_name)
        if idx is None:
            return False
        if idx not in self._active_indices:
            return False
        self._active_indices.remove(idx)
        if idx not in self._inactive_indices:
            self._inactive_indices.append(idx)
        self._inactive_indices.sort()
        self._sync_selection_sets_from_indices()
        return True

    # Activate short name.
    def _activate_short_name(self, short_name):
        idx = self._short_name_to_index.get(short_name)
        if idx is None:
            return False
        if idx not in self._inactive_indices:
            return False
        self._inactive_indices.remove(idx)
        if idx not in self._active_indices:
            self._active_indices.append(idx)
        self._active_indices.sort()
        self._sync_selection_sets_from_indices()
        return True

    # Update file lists ui.
    def update_file_lists_ui(self):
        self.ui.update_file_lists(
            self.active_files,
            self.inactive_files
        )

    # Move to inactive.
    def move_to_inactive(self):
        selected_items = self.ui.active_file_list.selectedItems()
        changed = False

        for item in selected_items:
            filename = item.text()
            changed = self._deactivate_short_name(filename) or changed

        self.update_file_lists_ui()
        if changed:
            # Selected file set changed -> old QC highlights no longer map
            # to the current active time axis.
            self._baseline_flagged_regions = None
            self._baseline_flagged_files_signature = None
            self.log_message("Active file selection updated.")

    # Move to active.
    def move_to_active(self):
        selected_items = self.ui.inactive_file_list.selectedItems()
        changed = False

        for item in selected_items:
            filename = item.text()
            changed = self._activate_short_name(filename) or changed

        self.update_file_lists_ui()
        if changed:
            # Selected file set changed -> old QC highlights no longer map
            # to the current active time axis.
            self._baseline_flagged_regions = None
            self._baseline_flagged_files_signature = None
            self.log_message("Active file selection updated.")

    def update_metadata(self):
        """Update metadata labels based on the currently active dataset."""

        if self.preview_data is None:
            return

        value, unit = format_sample_rate(self.preview_data.sampleRate)
        self.ui.meta_labels["sample_rate"].setText(value)
        self.ui.meta_units["sample_rate"].setText(unit)

        self.ui.meta_labels["voltage"].setText(f"{self.preview_data.biasVoltage:.0f}")
        self.ui.meta_units["voltage"].setText("mV")

        self.ui.meta_labels["mean"].setText(f"{np.mean(self.preview_data.data):.2f}")
        self.ui.meta_units["mean"].setText("nA")

        if hasattr(self.preview_data, "resampled") and self.preview_data.resampled is not None:
            self.ui.meta_labels["std"].setText(
                f"{np.std(self.preview_data.resampled) * 1000:.0f}"
            )
            self.ui.meta_units["std"].setText("pA")
        else:
            self.ui.meta_labels["std"].setText("-")
            self.ui.meta_units["std"].setText("")

    def _active_data_needs_resampling(self, params):
        """Return True if active data has no valid resampling for current parameters."""
        if self.active_data is None:
            return True
        if not hasattr(self.active_data, "resampled") or self.active_data.resampled is None:
            return True
        settings = getattr(self.active_data, "resample_settings", None)
        if not isinstance(settings, dict):
            return True
        return (
            settings.get("decimationFactor") != params.get("decimationFactor")
            or settings.get("f_pass_kHz") != params.get("f_pass_kHz")
            or settings.get("n_pad", 2) != params.get("n_pad", 2)
        )

    def _active_data_matches_selection(self):
        """Return True if current active_data already matches UI active file selection."""
        if self.active_data is None:
            return False
        active_data_files = getattr(self.active_data, "files", None)
        if active_data_files is None:
            return False
        active_indices = []
        for path in active_data_files:
            short = extract_short_name(path)
            idx = self._short_name_to_index.get(short)
            if idx is None:
                return False
            active_indices.append(idx)
        return active_indices == list(self._active_indices)

    # Require full resample ready.
    def _require_full_resample_ready(self):
        if self._full_resample_ready:
            return True
        self.log_message("Please wait: full dataset resampling is still running.")
        return False

    # Show threshold.
    def show_threshold(self):
        current_widget = self.ui.panel_widget.currentWidget()

        if current_widget is self.ui.data_viewer_tab:
            self.show_threshold_in_data_viewer()
        elif current_widget is self.ui.baseline_check_tab:
            self.show_threshold_in_baseline_check()
        else:
            self.log_error("Threshold display is not available in this tab.")

    # Show threshold in data viewer.
    def show_threshold_in_data_viewer(self):
        outdated = self.full_data is not None and self._data_viewer_preview_outdated()
        if outdated:
            self.pending_data_viewer_action = "show_threshold"
            self.log_message("Refreshing Data Viewer preview for current active files...")
            self.refresh_after_active_file_change()
            return

        if self.preview_data is None:
            self.log_error("No preview data available.")
            return

        if not hasattr(self.preview_data, "resampled") or self.preview_data.resampled is None:
            self.log_error("Please reload first so resampled preview data is available.")
            return

        params = self.get_processing_parameters()
        if params is None:
            return

        self.start_step("Preparing threshold plot")

        plot_worker = PlotWorker(
            data=self.preview_data,
            plot_raw=False,
            plot_resampled=False,
            plot_threshold=True,
            clear_axes=False,
            params=params,
        )

        plot_worker.signals.log.connect(self.log_worker_message)
        plot_worker.signals.progress.connect(self.update_progress)
        plot_worker.signals.step.connect(self.update_step_label)
        plot_worker.signals.error.connect(self.log_error)
        plot_worker.signals.finished.connect(self.on_threshold_plot_finished)

        self._start_worker(plot_worker)

    # Data viewer preview outdated.
    def _data_viewer_preview_outdated(self):
        if self.preview_data is None:
            return True

        expected_short_names = [
            extract_short_name(path)
            for path in self.full_file_paths
            if extract_short_name(path) in self.active_files
        ][:10]
        current_short_names = [
            extract_short_name(path)
            for path in getattr(self.preview_data, "files", [])
        ]
        return expected_short_names != current_short_names

    # On threshold plot finished.
    def on_threshold_plot_finished(self, prepared_data):
        if self._cancel_requested:
            return
        if prepared_data is None:
            self.log_error("Threshold plot failed.")
            return

        self.ui.data_viewer_tab.apply_plot_data(
            prepared_data,
            y_lim=self._shared_y_limits_or_default(),
        )
        self.finish_step("Threshold plot finished")

    # Show threshold in baseline check.
    def show_threshold_in_baseline_check(self):
        if not self._require_full_resample_ready():
            return
        if self.active_data is None:
            self.log_error("No active data available.")
            return

        if not hasattr(self.active_data, "resampled") or self.active_data.resampled is None:
            self.log_error("Please prepare the baseline plot first so active data is resampled.")
            return

        params = self.get_processing_parameters()
        if params is None:
            return

        self.start_step("Preparing threshold for baseline check")

        plot_worker = PlotWorker(
            data=self.active_data,
            plot_raw=False,
            plot_resampled=False,
            plot_threshold=True,
            clear_axes=False,
            params=params,
        )

        plot_worker.signals.log.connect(self.log_worker_message)
        plot_worker.signals.progress.connect(self.update_progress)
        plot_worker.signals.step.connect(self.update_step_label)
        plot_worker.signals.error.connect(self.log_error)
        plot_worker.signals.finished.connect(self.on_baseline_threshold_finished)

        self._start_worker(plot_worker)

    # On baseline threshold finished.
    def on_baseline_threshold_finished(self, prepared_data):
        if self._cancel_requested:
            return
        if prepared_data is None:
            self.log_error("Baseline threshold plot failed.")
            return

        self.ui.baseline_check_tab.apply_threshold_overlay(prepared_data)
        self.finish_step("Baseline threshold plot finished")

    def get_baseline_qc_parameters(self) -> dict | None:
        """Read baseline QC parameters from the Baseline Check tab."""

        try:
            return {
                "negative_threshold": float(
                    self.ui.baseline_check_tab.negative_threshold_input.text() or -5
                ),
                "mean_threshold": float(
                    self.ui.baseline_check_tab.mean_threshold_input.text() or 0.10
                ),
                "std_threshold": float(
                    self.ui.baseline_check_tab.std_threshold_input.text() or 1.25
                ),
            }
        except ValueError:
            self.log_error("Invalid baseline QC parameters.")
            return None

    # On baseline show raw changed.
    def on_baseline_show_raw_changed(self, _state):
        if self.active_data is None:
            return
        if not hasattr(self.active_data, "resampled") or self.active_data.resampled is None:
            return
        self.start_baseline_plot()

    # Run baseline qc from tab.
    def run_baseline_qc_from_tab(self):
        """
        Entry point for baseline QC workflow from UI controls.

        Orchestration:
        1) Validate readiness + QC parameters.
        2) Ensure ``active_data`` reflects current file selection.
        3) Resample active data if needed.
        4) Run ``BaselineQCWorker`` and apply file moves/highlights on completion.
        """
        if not self._require_full_resample_ready():
            return
        if self.full_data is None:
            self.log_error("No full dataset loaded.")
            return

        qc_params = self.get_baseline_qc_parameters()
        if qc_params is None:
            return

        self.pending_baseline_action = "run_qc"
        if self._active_data_matches_selection():
            self.start_step("Using current active data for baseline QC", reset_progress=True, segment=(0, 20))
            self._continue_run_baseline_qc()
        else:
            self.start_step("Preparing active data for baseline QC", reset_progress=True, segment=(0, 20))
            self._start_baseline_active_data_refresh()

    # Start baseline active data refresh.
    def _start_baseline_active_data_refresh(self):
        self.active_worker = ActiveDataWorker(
            full_data=self.full_data,
            active_indices=self._active_indices,
            max_preview_files=10,
        )

        self.active_worker.signals.log.connect(self.log_worker_message)
        self.active_worker.signals.progress.connect(self.update_progress)
        self.active_worker.signals.step.connect(self.update_step_label)
        self.active_worker.signals.error.connect(self.log_error)
        self.active_worker.signals.finished.connect(self.on_baseline_active_data_ready)

        self._start_worker(self.active_worker)

    # On baseline active data ready.
    def on_baseline_active_data_ready(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Refreshing active data failed.")
            return

        active_data, preview_data = result

        self._cleanup_dataset(self.preview_data)
        if self.active_data is not self.full_data:
            self._cleanup_dataset(self.active_data)
        self.active_data = active_data
        self.preview_data = preview_data
        self.update_metadata()

        if self.pending_baseline_action == "run_qc":
            self._continue_run_baseline_qc()

    # Start baseline plot.
    def start_baseline_plot(self):
        if self.active_data is None:
            self.log_error("No active data available.")
            return

        if not hasattr(self.active_data, "resampled") or self.active_data.resampled is None:
            self.log_error("Active data has not been resampled.")
            return

        active_signature = tuple(getattr(self.active_data, "files", []) or [])
        flagged_regions = self._baseline_flagged_regions
        if (
            self._baseline_flagged_files_signature is None
            or self._baseline_flagged_files_signature != active_signature
        ):
            flagged_regions = None

        self.ui.baseline_check_tab.plot_resampled_data(
            self.active_data,
            flagged_regions=flagged_regions,
            y_lim=self._shared_y_limits_or_default(),
            show_raw=self.ui.baseline_check_tab.show_raw_checkbox.isChecked(),
        )

    # Continue run baseline qc.
    def _continue_run_baseline_qc(self):
        params = self.get_processing_parameters()
        if params is None:
            return
        if self._active_data_needs_resampling(params):
            self.start_step("Resampling active data for baseline QC", reset_progress=False, segment=(20, 45))
            self.active_resample_worker = ResampleWorker(
                pyporedata=self.active_data,
                params=params,
                cores=0,
            )

            self.active_resample_worker.signals.log.connect(self.log_worker_message)
            self.active_resample_worker.signals.progress.connect(self.update_progress)
            self.active_resample_worker.signals.step.connect(self.update_step_label)
            self.active_resample_worker.signals.error.connect(self.log_error)
            self.active_resample_worker.signals.finished.connect(
                self.on_active_resample_finished_for_baseline_qc
            )

            self._start_worker(self.active_resample_worker)
        else:
            self.start_baseline_qc_worker()

    # On active resample finished for baseline qc.
    def on_active_resample_finished_for_baseline_qc(self, active_data):
        if self._cancel_requested:
            return
        if active_data is None:
            self.log_error("Active data resampling failed.")
            return

        self.active_data = active_data
        self.start_baseline_qc_worker()

    # Start baseline qc worker.
    def start_baseline_qc_worker(self):
        qc_params = self.get_baseline_qc_parameters()
        if qc_params is None:
            return

        self.start_step("Running baseline QC", reset_progress=False, segment=(45, 100))

        self.baseline_qc_worker = BaselineQCWorker(
            pyporedata=self.active_data,
            qc_params=qc_params,
        )

        self.baseline_qc_worker.signals.log.connect(self.log_worker_message)
        self.baseline_qc_worker.signals.progress.connect(self.update_progress)
        self.baseline_qc_worker.signals.step.connect(self.update_step_label)
        self.baseline_qc_worker.signals.error.connect(self.log_error)
        self.baseline_qc_worker.signals.finished.connect(self.on_baseline_qc_finished)

        self._start_worker(self.baseline_qc_worker)

    # On baseline qc finished.
    def on_baseline_qc_finished(self, qc_result):
        if self._cancel_requested:
            return
        if qc_result is None:
            self.log_error("Baseline QC failed.")
            return

        flagged_regions = []
        short_names_to_move = set()

        for item in qc_result["file_results"]:
            if not item["is_flagged"]:
                continue

            if item["severity"] == "red":
                color = "red"
                label = "Negative spike"
            else:
                color = "gold"
                label = "QC flag"

            flagged_regions.append(
                {
                    "start": item["start"],
                    "end": item["end"],
                    "color": color,
                    "label": label,
                }
            )

            short_names_to_move.add(extract_short_name(item["file_path"]))

        # Keep the current plot visible and highlight flagged files
        self._baseline_flagged_regions = flagged_regions
        self._baseline_flagged_files_signature = tuple(getattr(self.active_data, "files", []) or [])
        self.ui.baseline_check_tab.plot_resampled_data(
            self.active_data,
            flagged_regions=self._baseline_flagged_regions,
            y_lim=self._shared_y_limits_or_default(),
            show_raw=self.ui.baseline_check_tab.show_raw_checkbox.isChecked(),
        )

        # Move flagged files from active to inactive
        moved_count = 0
        for short_name in short_names_to_move:
            if self._deactivate_short_name(short_name):
                moved_count += 1

        if moved_count > 0:
            self._rebuild_active_preview_from_indices()

        self.update_file_lists_ui()

        self.log_message(f"Baseline QC finished. {moved_count} files moved to inactive.")
        self.finish_step("Baseline QC finished")

    def get_event_detection_parameters(self) -> dict | None:
        """Read event detection parameters from the main window and fixed advanced defaults."""

        try:
            params = {
                "deviation_sigma": float(self.ui.deviation_sigma_input.text() or 2),
                "min_blockage_ratio": float(self.ui.min_blockage_input.text() or 5) / 100,
                "f_pass_kHz": float(self.ui.f_pass_kHz_input.text() or 100),
                "min_spacing": float(self.advanced_settings.get("min_spacing", 0.1)),
                "min_duration": float(self.advanced_settings.get("min_duration", 0.004)),
                "max_duration": float(self.advanced_settings.get("max_duration", 100.0)),
                "baseline_min": float(self.advanced_settings.get("baseline_min", 2.0)),
                "SSA_Method": bool(self.advanced_settings.get("SSA_Method", True)),
                "SSA_limit": float(self.advanced_settings.get("SSA_limit", 0.02)),
                "save_event_steps": bool(self.advanced_settings.get("save_event_steps", False)),
                "step_plots_dir": self._resolve_step_plots_dir(),
                "event_end_first_above": bool(self.advanced_settings.get("event_end_first_above", False)),
                "refine_edges_above_threshold": bool(self.advanced_settings.get("refine_edges_above_threshold", False)),
                "ssa_edge_method": str(self.advanced_settings.get("ssa_edge_method", "ssa")),
                "ssa_edge_strength": float(self.advanced_settings.get("ssa_edge_strength", 2.0)),
                "scatter_threshold_percent": float(
                    self.advanced_settings.get("scatter_threshold_percent", 0.05)
                ),
                "scatter_max_points_per_event": int(
                    self.advanced_settings.get("scatter_max_points_per_event", 10)
                ),
                "scatter_ignore_edge_points": int(
                    self.advanced_settings.get("scatter_ignore_edge_points", 32)
                ),
                "scatter_ddy_thresh": float(
                    self.advanced_settings.get("scatter_ddy_thresh", 0.0)
                ),
            }
            params.update(self._event_plot_prep_params())
            return params
        except ValueError:
            self.log_error("Invalid event detection parameters.")
            return None

    def get_batch_workflow_parameters(self) -> dict | None:
        processing = self.get_processing_parameters()
        qc = self.get_baseline_qc_parameters()
        detection = self.get_event_detection_parameters()
        if processing is None or qc is None or detection is None:
            return None

        x_lim, y_lim = self._scatter_limits_or_default()
        settings = self.advanced_settings
        return {
            "processing": processing,
            "qc": qc,
            "detection": detection,
            "scatter_data": {
                "threshold_percent": float(settings.get("scatter_threshold_percent", 0.05)),
                "max_points_per_event": int(settings.get("scatter_max_points_per_event", 10)),
                "ignore_edge_points": int(settings.get("scatter_ignore_edge_points", 32)),
                "ddy_thresh": float(settings.get("scatter_ddy_thresh", 0.0)),
            },
            "scatter_plot": {
                "alpha": float(settings.get("scatter_alpha", 0.05)),
                "binwidth_x": float(settings.get("scatter_binwidth_x", 0.2)),
                "binwidth_y": float(settings.get("scatter_binwidth_y", 0.2)),
                "x_lim": x_lim,
                "y_lim": y_lim,
                "kde_max_centers": int(settings.get("kde_max_centers", 3)),
                "kde_secondary_class_enabled": bool(
                    settings.get("kde_secondary_class_enabled", True)
                ),
                "kde_secondary_blockage_min": float(
                    settings.get("kde_secondary_blockage_min", 1.5)
                ),
                "kde_secondary_blockage_max": float(
                    settings.get("kde_secondary_blockage_max", 4.0)
                ),
                "kde_secondary_duration_us_min": float(
                    settings.get("kde_secondary_duration_us_min", 20.0)
                ),
                "kde_secondary_duration_us_max": float(
                    settings.get("kde_secondary_duration_us_max", 40.0)
                ),
                "kde_secondary_min_points": int(
                    settings.get("kde_secondary_min_points", 100)
                ),
            },
            "save_events_pkl": bool(self.ui.save_events_pkl_checkbox.isChecked()),
        }

    def run_batch_process(self):
        if self.threadpool.activeThreadCount() > 0 or self._running_workers:
            self.log_error("Another background process is already running.")
            return

        batch_params = self.get_batch_workflow_parameters()
        if batch_params is None:
            return

        root_dir = QFileDialog.getExistingDirectory(
            self.main_window,
            "Select batch root folder",
            "",
        )
        if not root_dir:
            return

        if batch_params.get("save_events_pkl"):
            self.log_message(
                "Batch: events will be saved as {Sample}_Events.pkl in each sample folder."
            )
        else:
            self.log_message(
                "Batch: enable \"save events in .pkl\" to write event pickles per sample."
            )

        self.start_step("Starting batch processing", reset_progress=True, segment=(0, 100))
        self.batch_worker = BatchWorkflowWorker(root_dir, batch_params)
        self.batch_worker.signals.log.connect(self.log_worker_message)
        self.batch_worker.signals.progress.connect(self.update_progress)
        self.batch_worker.signals.step.connect(self.update_step_label)
        self.batch_worker.signals.error.connect(self.log_error)
        self.batch_worker.signals.finished.connect(self.on_batch_process_finished)
        self._start_worker(self.batch_worker)

    def on_batch_process_finished(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Batch processing failed.")
            self.finish_step("Batch processing failed")
            return

        summary_path = result.get("summary_path", "")
        rows = result.get("rows", []) or []
        cancelled = bool(result.get("cancelled"))
        ok_count = sum(1 for row in rows if row.get("status") == "ok")
        if cancelled:
            self.log_message(
                f"Batch processing cancelled after {len(rows)} sample(s). Summary: {summary_path}"
            )
            self.finish_step("Batch processing cancelled")
        else:
            self.log_message(
                f"Batch processing finished. {ok_count}/{len(rows)} sample(s) ok. Summary: {summary_path}"
            )
            self.finish_step("Batch processing finished")

    # Run event detection.
    def run_event_detection(self):
        """
        Entry point for event-detection workflow.

        Orchestration:
        1) validate UI parameters,
        2) refresh/rebuild active subset if selection changed,
        3) ensure active data is resampled for current settings,
        4) run worker detection + scatter extraction,
        5) trigger event-analysis plots from detection output.
        """
        if not self._require_full_resample_ready():
            return
        if self.full_data is None:
            self.log_error("No full dataset loaded.")
            return

        detection_params = self.get_event_detection_parameters()
        if detection_params is None:
            return

        self.pending_event_action = "run_detection"
        if self._active_data_matches_selection():
            self.start_step("Using current active data for event detection", reset_progress=True, segment=(0, 20))
            self._continue_run_event_detection()
        else:
            self.start_step("Preparing active data for event detection", reset_progress=True, segment=(0, 20))
            self._start_event_active_data_refresh()

    # Start event active data refresh.
    def _start_event_active_data_refresh(self):
        self.event_active_worker = ActiveDataWorker(
            full_data=self.full_data,
            active_indices=self._active_indices,
            max_preview_files=10,
        )

        self.event_active_worker.signals.log.connect(self.log_worker_message)
        self.event_active_worker.signals.progress.connect(self.update_progress)
        self.event_active_worker.signals.step.connect(self.update_step_label)
        self.event_active_worker.signals.error.connect(self.log_error)
        self.event_active_worker.signals.finished.connect(self.on_event_active_data_ready)

        self._start_worker(self.event_active_worker)

    # On event active data ready.
    def on_event_active_data_ready(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Refreshing active data for event detection failed.")
            return

        active_data, preview_data = result

        self._cleanup_dataset(self.preview_data)
        if self.active_data is not self.full_data:
            self._cleanup_dataset(self.active_data)
        self.active_data = active_data
        self.preview_data = preview_data
        self.update_metadata()

        if self.pending_event_action == "run_detection":
            self._continue_run_event_detection()

    # Continue run event detection.
    def _continue_run_event_detection(self):
        if self.active_data is None:
            self.log_error("No active data available.")
            return

        detection_params = self.get_event_detection_parameters()
        if detection_params is None:
            return

        processing_params = self.get_processing_parameters()
        if processing_params is None:
            return

        if self._active_data_needs_resampling(processing_params):
            self.start_step("Resampling active data for event detection", reset_progress=False, segment=(20, 50))

            self.active_resample_worker = ResampleWorker(
                pyporedata=self.active_data,
                params=processing_params,
                cores=0,
            )

            self.active_resample_worker.signals.log.connect(self.log_worker_message)
            self.active_resample_worker.signals.progress.connect(self.update_progress)
            self.active_resample_worker.signals.step.connect(self.update_step_label)
            self.active_resample_worker.signals.error.connect(self.log_error)
            self.active_resample_worker.signals.finished.connect(
                self.on_active_resample_finished_for_event_detection
            )

            self._start_worker(self.active_resample_worker)
            return

        self.start_event_detection_worker(detection_params)

    # On active resample finished for event detection.
    def on_active_resample_finished_for_event_detection(self, active_data):
        if self._cancel_requested:
            return
        if active_data is None:
            self.log_error("Active data resampling failed.")
            return

        self.active_data = active_data

        detection_params = self.get_event_detection_parameters()
        if detection_params is None:
            return

        self.start_event_detection_worker(detection_params)

    # Start event detection worker.
    def start_event_detection_worker(self, detection_params):
        self.start_step("Running event detection", reset_progress=False, segment=(50, 85))

        self.event_detection_worker = EventDetectionWorker(
            pyporedata=self.active_data,
            detection_params=detection_params,
        )

        self.event_detection_worker.signals.log.connect(self.log_worker_message)
        self.event_detection_worker.signals.progress.connect(self.update_progress)
        self.event_detection_worker.signals.step.connect(self.update_step_label)
        self.event_detection_worker.signals.error.connect(self.log_error)
        self.event_detection_worker.signals.finished.connect(self.on_event_detection_finished)

        self._start_worker(self.event_detection_worker)

    # On event detection finished.
    def on_event_detection_finished(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Event detection failed.")
            return

        if isinstance(result, dict):
            events = result.get("events")
            scatter_data = result.get("scatter_data")
            scatter_display = result.get("scatter_display")
            step_plots = result.get("step_plots")
        else:
            step_plots = None
            scatter_data = None
            scatter_display = None
            events = result

        if events is None:
            self.log_error("Event detection failed.")
            return

        self.log_message(f"Event detection finished. {len(events)} events found.")
        if step_plots:
            png_count = int(step_plots.get("png_count", 0))
            out_dir = step_plots.get("dir")
            sample_png = step_plots.get("sample_png")
            if png_count > 0 and out_dir:
                msg = (
                    f"Event step plots saved: {png_count} PNG files in {out_dir} "
                    f"(step1={step_plots.get('step1', 0)}, "
                    f"step2={step_plots.get('step2', 0)}, "
                    f"step3={step_plots.get('step3', 0)})"
                )
                if sample_png:
                    msg += f". Example: {sample_png}"
                self.log_message(msg)
            elif bool(self.advanced_settings.get("save_event_steps", False)) and out_dir:
                self.log_error(
                    "Event step plots were enabled but no PNG files were written. "
                    f"Output folder: {out_dir}"
                )
        if scatter_data is None or scatter_display is None:
            self.start_step(
                "Preparing event plots",
                reset_progress=False,
                segment=(85, 100),
            )
            self._start_event_plot_prep(
                events,
                save_after=True,
                done_message="Event detection finished",
            )
            return

        self._show_prepared_events(
            events,
            scatter_data,
            scatter_display,
            save_after=True,
            done_message="Event detection finished",
        )

    # On event selected.
    def on_event_selected(self, event_index):
        if self.events is None:
            return

        if event_index < 0 or event_index >= len(self.events):
            return

        event_obj = self.events[event_index]

        self.ui.event_detection_tab.update_event_info(
            event_index,
            event_obj,
            float(getattr(event_obj, "blockage_depth", 0.0)),
        )
        self.ui.event_detection_tab.plot_event_trace(event_obj)

    def start_event_analysis_results(self):
        """Legacy hook. Scatter points and KDE grids are prepared in a worker."""
        return

    # Run noise analysis.
    def run_noise_analysis(self):
        """
        Entry point for noise-analysis workflow on a small active preview subset.

        Uses at most the first few active files for responsive PSD/statistics
        feedback while still respecting current active selection state.
        """
        if not self._require_full_resample_ready():
            return
        if self.full_data is None:
            self.log_error("No full dataset loaded.")
            return

        self.pending_noise_action = "run_noise_analysis"
        if self._active_data_matches_selection():
            self.start_step("Using current active data for noise analysis", reset_progress=True, segment=(0, 20))
            self._continue_run_noise_analysis()
        else:
            self.start_step("Preparing active data for noise analysis", reset_progress=True, segment=(0, 20))
            self._start_noise_active_data_refresh()

    # Start noise active data refresh.
    def _start_noise_active_data_refresh(self):
        self.noise_active_worker = ActiveDataWorker(
            full_data=self.full_data,
            active_indices=self._active_indices,
            max_preview_files=10,
        )

        self.noise_active_worker.signals.log.connect(self.log_worker_message)
        self.noise_active_worker.signals.progress.connect(self.update_progress)
        self.noise_active_worker.signals.step.connect(self.update_step_label)
        self.noise_active_worker.signals.error.connect(self.log_error)
        self.noise_active_worker.signals.finished.connect(self.on_noise_active_data_ready)
        self._start_worker(self.noise_active_worker)

    # On noise active data ready.
    def on_noise_active_data_ready(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Refreshing active data for noise analysis failed.")
            return

        active_data, preview_data = result
        self._cleanup_dataset(self.preview_data)
        if self.active_data is not self.full_data:
            self._cleanup_dataset(self.active_data)
        self.active_data = active_data
        self.preview_data = preview_data
        self.update_metadata()

        if self.pending_noise_action == "run_noise_analysis":
            self._continue_run_noise_analysis()

    # Continue run noise analysis.
    def _continue_run_noise_analysis(self):
        if self.active_data is None:
            self.log_error("No active data available.")
            return

        noise_data = extract_preview_pyporedata(self.active_data, max_files=5)
        if noise_data is None:
            self.log_error("No active data available for noise analysis.")
            return

        self.noise_data = noise_data
        if (
            hasattr(self.noise_data, "resampled")
            and self.noise_data.resampled is not None
            and isinstance(getattr(self.noise_data, "resample_settings", None), dict)
        ):
            self.start_noise_analysis_worker()
            return

        params = self.get_processing_parameters()
        if params is None:
            return

        self.start_step("Resampling first 5 active files for noise analysis", reset_progress=False, segment=(20, 55))

        self.noise_resample_worker = ResampleWorker(
            pyporedata=self.noise_data,
            params=params,
            cores=0,
        )
        self.noise_resample_worker.signals.log.connect(self.log_worker_message)
        self.noise_resample_worker.signals.progress.connect(self.update_progress)
        self.noise_resample_worker.signals.step.connect(self.update_step_label)
        self.noise_resample_worker.signals.error.connect(self.log_error)
        self.noise_resample_worker.signals.finished.connect(self.on_noise_resample_finished)
        self._start_worker(self.noise_resample_worker)

    # On noise resample finished.
    def on_noise_resample_finished(self, noise_data):
        if self._cancel_requested:
            return
        if noise_data is None:
            self.log_error("Resampling failed for noise analysis.")
            return
        self.noise_data = noise_data
        self.start_noise_analysis_worker()

    # Start noise analysis worker.
    def start_noise_analysis_worker(self):
        self.start_step("Running noise analysis", reset_progress=False, segment=(55, 100))
        self.noise_worker = NoiseAnalysisWorker(self.noise_data, bessel=True)
        self.noise_worker.signals.log.connect(self.log_worker_message)
        self.noise_worker.signals.progress.connect(self.update_progress)
        self.noise_worker.signals.step.connect(self.update_step_label)
        self.noise_worker.signals.error.connect(self.log_error)
        self.noise_worker.signals.finished.connect(self.on_noise_analysis_finished)
        self._start_worker(self.noise_worker)

    # On noise analysis finished.
    def on_noise_analysis_finished(self, result):
        if self._cancel_requested:
            return
        if result is None:
            self.log_error("Noise analysis failed.")
            return

        self.ui.noise_analysis_tab.apply_noise_results(result)
        files_used = result.get("files_used", 0)
        self.finish_step(f"Noise analysis finished ({files_used} file(s) used)")