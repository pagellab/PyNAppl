__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


from PyQt5 import QtWidgets, QtCore
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
import numpy as np
import os


class BaselineCheckTab(QtWidgets.QWidget):
    """Resampled-trace view with QC controls and optional raw overlay."""

    def __init__(self, parent=None):
        """Lay out QC inputs, matplotlib canvas, and navigation toolbar."""
        super().__init__(parent)

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # Control group
        self.control_group = QtWidgets.QGroupBox("Baseline QC")
        control_layout = QtWidgets.QHBoxLayout(self.control_group)
        control_layout.setContentsMargins(6, 6, 6, 6)
        control_layout.setSpacing(8)

        self.negative_threshold_label = QtWidgets.QLabel("Negative threshold")
        self.negative_threshold_input = QtWidgets.QLineEdit("0")
        self.negative_threshold_input.setFixedWidth(70)

        self.mean_threshold_label = QtWidgets.QLabel("Mean threshold")
        self.mean_threshold_input = QtWidgets.QLineEdit("0.10")
        self.mean_threshold_input.setFixedWidth(70)

        self.std_threshold_label = QtWidgets.QLabel("Std threshold")
        self.std_threshold_input = QtWidgets.QLineEdit("1.25")
        self.std_threshold_input.setFixedWidth(70)

        self.show_raw_checkbox = QtWidgets.QCheckBox("show raw data (this might take a while)")
        self.show_raw_checkbox.setChecked(False)
        self.run_qc_button = QtWidgets.QPushButton("Run QC")

        control_layout.addWidget(self.negative_threshold_label)
        control_layout.addWidget(self.negative_threshold_input)
        control_layout.addWidget(self.mean_threshold_label)
        control_layout.addWidget(self.mean_threshold_input)
        control_layout.addWidget(self.std_threshold_label)
        control_layout.addWidget(self.std_threshold_input)
        control_layout.addStretch(1)
        control_layout.addWidget(self.show_raw_checkbox)
        control_layout.addWidget(self.run_qc_button)

        # Plot area
        self.figure = Figure(figsize=(9, 4.8))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("Time [s]")
        self.ax.set_ylabel("Current [nA]")

        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(QtCore.QSize(16, 16))
        self.toolbar.setFixedHeight(28)
        self.toolbar.setStyleSheet("""
            QToolBar {
                spacing: 2px;
                padding: 0px;
            }
            QToolButton {
                padding: 2px;
                margin: 0px;
            }
        """)

        self.canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )

        self.figure.subplots_adjust(
            left=0.08,
            right=0.97,
            top=0.95,
            bottom=0.12,
        )

        main_layout.addWidget(self.control_group)
        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.canvas, stretch=1)

    def plot_resampled_data(self, pyporedata, flagged_regions=None, y_lim=None, show_raw=False):
        """Plot resampled active data with file boundaries and optional highlighted regions."""

        if pyporedata is None:
            return

        if not hasattr(pyporedata, "resampled") or pyporedata.resampled is None:
            return

        self.ax.clear()

        total_time = float(sum(pyporedata.file_lengths))
        x, y = self._downsample_raw_for_overlay(
            pyporedata.resampled,
            total_time=total_time,
            target_columns=2500,
        )

        # Highlight flagged file regions first so the line stays visible on top
        used_labels = set()
        if flagged_regions:
            for region in flagged_regions:
                # Guard against stale regions from older active-file selections.
                start = float(region["start"])
                end = float(region["end"])
                if end <= 0.0 or start >= total_time:
                    continue
                start = max(0.0, start)
                end = min(float(total_time), end)
                if end <= start:
                    continue
                label = region.get("label", "")
                draw_label = label if label not in used_labels else None
                self.ax.axvspan(
                    start,
                    end,
                    color=region["color"],
                    alpha=0.25,
                    label=draw_label,
                )
                if draw_label:
                    used_labels.add(draw_label)

        raw_x = None
        raw_y = None
        if show_raw and hasattr(pyporedata, "data") and pyporedata.data is not None:
            try:
                raw_x, raw_y = self._downsample_raw_for_overlay(
                    pyporedata.data,
                    total_time=total_time,
                    target_columns=2500,
                )
                self.ax.plot(
                    raw_x,
                    raw_y,
                    label="Raw",
                    color="lightsteelblue",
                    linewidth=0.5,
                    alpha=0.7,
                    zorder=1,
                )
            except Exception as exc:
                raise

        self.ax.plot(
            x,
            y,
            label="Resampled",
            color="royalblue",
            linewidth=0.8,
            zorder=3,
        )

        file_edges = self._get_file_boundaries_in_seconds(pyporedata.file_lengths)
        for xpos in file_edges:
            self.ax.axvline(x=xpos, color="lightcoral", linewidth=0.5)

        self._set_file_name_ticks(pyporedata)

        self.ax.set_xlabel("Time [s]")
        self.ax.set_ylabel(f"Current [{pyporedata.unit}]")

        if y_lim is not None:
            self.ax.set_ylim(y_lim[0], y_lim[1])

        handles, labels = self.ax.get_legend_handles_labels()
        if labels:
            self.ax.legend(loc="upper right")
        self.canvas.draw()

    def _downsample_raw_for_overlay(self, raw_data, total_time, target_columns=2500):
        """Downsample huge raw arrays to a safe min/max envelope for plotting."""
        y = np.asarray(raw_data)
        n = int(y.size)
        if n == 0:
            return np.asarray([]), np.asarray([])

        # If already small enough, avoid any reshape logic.
        if n <= target_columns * 2:
            x = np.linspace(0.0, float(total_time), n, dtype=np.float64)
            return x, y

        step = max(1, n // target_columns)
        trimmed = (n // step) * step
        y_trim = y[:trimmed]

        y_blocks = y_trim.reshape(-1, step)
        y_min = y_blocks.min(axis=1)
        y_max = y_blocks.max(axis=1)

        block_count = y_min.size
        # Use block start/end times to create a proper envelope along x.
        dt = float(total_time) / max(n - 1, 1)
        idx_start = np.arange(block_count, dtype=np.float64) * float(step)
        idx_end = np.minimum(idx_start + float(step - 1), float(n - 1))
        x_start = idx_start * dt
        x_end = idx_end * dt
        x_plot = np.column_stack((x_start, x_end)).ravel()
        y_plot = np.column_stack((y_min, y_max)).ravel()
        return x_plot, y_plot

    # Build a linear time axis from 0..total_time with ``n_points`` samples.
    def _make_time_axis(self, total_time, n_points):
        if n_points <= 0:
            return np.asarray([])
        return np.linspace(0, total_time, n_points)

    # Cumulative segment boundaries (excluding final edge) for vertical separators.
    def _get_file_boundaries_in_seconds(self, file_lengths):
        boundaries = []
        cumulative = 0.0
        for length in file_lengths[:-1]:
            cumulative += float(length)
            boundaries.append(cumulative)
        return boundaries

    # Annotate each file segment with a short in-plot label instead of x tick text.
    def _set_file_name_ticks(self, pyporedata):
        files_attr = getattr(pyporedata, "files", None)
        lengths_attr = getattr(pyporedata, "file_lengths", None)

        files = list(files_attr) if files_attr is not None else []
        file_lengths = list(lengths_attr) if lengths_attr is not None else []
        if not files or len(files) != len(file_lengths):
            self.ax.set_xticks([])
            return

        tick_positions = []
        tick_labels = []
        current_start = 0.0

        for file_path, length in zip(files, file_lengths):
            length_s = float(length)
            tick_positions.append(current_start + (length_s / 2.0))
            tick_labels.append(self._extract_short_name(file_path))
            current_start += length_s

        # Keep x ticks hidden and render file labels inside the plot area,
        # slightly above the x-axis for better readability.
        self.ax.set_xticks([])
        text_transform = self.ax.get_xaxis_transform()
        for xpos, label in zip(tick_positions, tick_labels):
            self.ax.text(
                xpos,
                0.01,
                label,
                transform=text_transform,
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=8,
                color="dimgray",
                clip_on=True,
            )

    # Mirror ``gui.FileHandler.extract_short_name`` for local tick labels.
    def _extract_short_name(self, path):
        filename = os.path.basename(path)
        parts = filename.split("_")
        if parts and parts[-1].endswith(".log"):
            return parts[-1].replace(".log", "")
        return filename

    def apply_threshold_overlay(self, prepared_data):
        """Overlay threshold data on the existing baseline check plot."""

        if prepared_data is None:
            return

        if prepared_data.threshold_x is None or prepared_data.threshold_y is None:
            return

        # Remove old threshold line before drawing the new one
        for line in list(self.ax.get_lines()):
            if line.get_label() == "Threshold":
                line.remove()

        self.ax.plot(
            prepared_data.threshold_x,
            prepared_data.threshold_y,
            label="Threshold",
            color="red",
            linestyle="--",
            linewidth=0.8,
        )

        handles, labels = self.ax.get_legend_handles_labels()
        if labels:
            self.ax.legend(loc="upper right")

        self.canvas.draw()