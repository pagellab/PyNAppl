__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


from PyQt5 import QtWidgets, QtCore
from PyQt5.QtCore import pyqtSignal
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
import numpy as np

from gui.scatter_kde import draw_histogram_bars, draw_kde_contours


class EventDetectionTab(QtWidgets.QWidget):
    event_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)

        main_layout = QtWidgets.QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(6)

        left_widget = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(2)

        self.scatter_figure = Figure(figsize=(8, 6))
        self.scatter_canvas = FigureCanvas(self.scatter_figure)
        self.scatter_toolbar = NavigationToolbar(self.scatter_canvas, self)
        self.scatter_toolbar.setIconSize(QtCore.QSize(16, 16))
        self.scatter_toolbar.setFixedHeight(28)
        self.scatter_toolbar.setStyleSheet("""
            QToolBar {
                spacing: 2px;
                padding: 0px;
            }
            QToolButton {
                padding: 2px;
                margin: 0px;
            }
        """)

        gs = self.scatter_figure.add_gridspec(
            2, 2,
            width_ratios=(11, 2),
            height_ratios=(2, 11),
            wspace=0.05,
            hspace=0.05,
        )

        self.ax_histx = self.scatter_figure.add_subplot(gs[0, 0])
        self.ax_scatter = self.scatter_figure.add_subplot(gs[1, 0], sharex=self.ax_histx)
        self.ax_histy = self.scatter_figure.add_subplot(gs[1, 1], sharey=self.ax_scatter)

        self.ax_scatter.set_xlabel("log10(duration [s])")
        self.ax_scatter.set_ylabel("Current [nA]")
        self.ax_histx.set_xticks([])
        self.ax_histx.set_yticks([])
        self.ax_histy.set_xticks([])
        self.ax_histy.set_yticks([])

        self.scatter_figure.subplots_adjust(
            left=0.08,
            right=0.97,
            top=0.97,
            bottom=0.12,
        )

        left_layout.addWidget(self.scatter_toolbar)
        left_layout.addWidget(self.scatter_canvas, stretch=1)

        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        self.general_info_group = QtWidgets.QGroupBox("General Info")
        general_layout = QtWidgets.QGridLayout(self.general_info_group)
        general_layout.setContentsMargins(6, 6, 6, 6)
        general_layout.setVerticalSpacing(4)

        self.general_info_labels = {}
        self.general_info_units = {}

        label = QtWidgets.QLabel("Detected Events:")
        value = QtWidgets.QLabel("-")
        unit = QtWidgets.QLabel("")
        value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.general_info_labels["event_count"] = value
        self.general_info_units["event_count"] = unit
        general_layout.addWidget(label, 0, 0)
        general_layout.addWidget(value, 0, 1)
        general_layout.addWidget(unit, 0, 2)

        self.event_info_group = QtWidgets.QGroupBox("Selected Event")
        event_info_layout = QtWidgets.QGridLayout(self.event_info_group)
        event_info_layout.setContentsMargins(6, 6, 6, 6)
        event_info_layout.setVerticalSpacing(4)

        event_items = [
            ("Index", "index"),
            ("Duration", "duration"),
            ("Blockage Depth", "blockage"),
            ("Blockage Ratio", "blockage_ratio"),
        ]

        self.event_info_labels = {}
        self.event_info_units = {}

        for row, (label_text, key) in enumerate(event_items):
            label = QtWidgets.QLabel(label_text + ":")
            value = QtWidgets.QLabel("-")
            unit = QtWidgets.QLabel("")
            value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.event_info_labels[key] = value
            self.event_info_units[key] = unit
            event_info_layout.addWidget(label, row, 0)
            event_info_layout.addWidget(value, row, 1)
            event_info_layout.addWidget(unit, row, 2)

        self.event_figure = Figure(figsize=(4.5, 4.5))
        self.event_canvas = FigureCanvas(self.event_figure)
        self.event_toolbar = NavigationToolbar(self.event_canvas, self)
        self.event_toolbar.setIconSize(QtCore.QSize(16, 16))
        self.event_toolbar.setFixedHeight(28)
        self.event_toolbar.setStyleSheet("""
            QToolBar {spacing: 2px;padding: 0px;}
            QToolButton {padding: 2px; margin: 0px;}
            """)

        self.ax_event = self.event_figure.add_subplot(111)
        self.ax_event.set_xlabel("Normalized event time")
        self.ax_event.set_ylabel("Current [nA]")
        self.ax_event.set_xticks([])
        self.ax_event.set_yticks([])

        self.event_figure.subplots_adjust(
            left=0.2,
            right=0.95,
            top=0.95,
            bottom=0.2,
        )

        right_layout.addWidget(self.general_info_group, stretch=0)
        right_layout.addWidget(self.event_info_group, stretch=0)
        right_layout.addWidget(self.event_toolbar, stretch=0)
        right_layout.addWidget(self.event_canvas, stretch=1)
        right_layout.addStretch(0)

        main_layout.addWidget(left_widget, stretch=2)
        main_layout.addWidget(right_widget, stretch=1)

        self.scatter_artist = None
        self.scatter_event_indices = []
        self.scatter_x_values = []
        self.scatter_y_values = []

        self.scatter_pick_connection_id = self.scatter_canvas.mpl_connect(
            "pick_event",
            self._on_scatter_pick,
        )
        self.events = None

    def clear_scatter_plot(self):
        """Clear the scatter plot and both histogram axes."""
        self.ax_scatter.clear()
        self.ax_histx.clear()
        self.ax_histy.clear()

        self.ax_histx.tick_params(axis="x", labelbottom=False)
        self.ax_histy.tick_params(axis="y", labelleft=False)

        self.ax_scatter.set_xlabel("log10(duration [s])")
        self.ax_scatter.set_ylabel("Blockage [nA]")

        self.scatter_artist = None
        self.scatter_event_indices = []
        self.scatter_x_values = []
        self.scatter_y_values = []

        self.scatter_canvas.draw_idle()

    def clear_event_plot(self):
        """Clear the event detail plot."""
        self.ax_event.clear()
        self.ax_event.set_xlabel("Normalized event time")
        self.ax_event.set_ylabel("Current [nA]")
        self.event_canvas.draw_idle()

    def update_general_info(self, event_count):
        self.general_info_labels["event_count"].setText(str(event_count))
        self.general_info_units["event_count"].setText("")

    def reset_general_info(self):
        for key in self.general_info_labels:
            self.general_info_labels[key].setText("-")
        for key in self.general_info_units:
            self.general_info_units[key].setText("")

    def update_event_info(self, event_index, event_obj, selected_blockage):
        self.event_info_labels["index"].setText(str(event_index))
        self.event_info_units["index"].setText("")

        self.event_info_labels["duration"].setText(f"{event_obj.duration * 1000:.3f}")
        self.event_info_units["duration"].setText("ms")

        self.event_info_labels["blockage"].setText(f"{selected_blockage:.3f}")
        self.event_info_units["blockage"].setText("nA")

        if event_obj.avg_noise != 0:
            blockage_ratio = selected_blockage / event_obj.avg_noise
        else:
            blockage_ratio = 0.0

        self.event_info_labels["blockage_ratio"].setText(f"{blockage_ratio * 100:.2f}")
        self.event_info_units["blockage_ratio"].setText("%")

    def reset_event_info(self):
        for key in self.event_info_labels:
            self.event_info_labels[key].setText("-")
        for key in self.event_info_units:
            self.event_info_units[key].setText("")

    def plot_event_trace(self, event_obj):
        """Plot the selected raw event together with the SSA event on a shared normalized x-axis."""
        self.ax_event.clear()

        if hasattr(event_obj, "x") and hasattr(event_obj, "y"):
            self.ax_event.plot(
                event_obj.x,
                event_obj.y,
                linewidth=1.0,
                label="Event",
            )

        if hasattr(event_obj, "ssa_event_x_norm") and hasattr(event_obj, "ssa_event_y"):
            baseline = event_obj.avg_noise

            x_left = np.linspace(-0.5, 0.0, 32, endpoint=False)
            y_left = np.full_like(x_left, baseline)

            x_core = event_obj.ssa_event_x_norm
            y_core = event_obj.ssa_event_y

            x_right = np.linspace(1.0, 1.5, 32)
            y_right = np.full_like(x_right, baseline)

            x_ssa = np.concatenate([x_left, x_core, x_right])
            y_ssa = np.concatenate([y_left, y_core, y_right])

            self.ax_event.plot(
                x_ssa,
                y_ssa,
                linewidth=1.0,
                linestyle="--",
                label="SSA",
            )

        elif hasattr(event_obj, "ssa_event_x") and hasattr(event_obj, "ssa_event_y"):
            self.ax_event.plot(
                event_obj.ssa_event_x,
                event_obj.ssa_event_y,
                linewidth=1.0,
                linestyle="--",
                label="SSA",
            )

        self.ax_event.axvline(0, color="gray", linestyle=":", linewidth=0.8)
        self.ax_event.axvline(1, color="gray", linestyle=":", linewidth=0.8)

        self.ax_event.set_xlabel("Normalized event time")
        self.ax_event.set_ylabel("Current [nA]")

        handles, labels = self.ax_event.get_legend_handles_labels()
        if labels:
            self.ax_event.legend(
                loc="upper right",
                bbox_to_anchor=(1, 0.2),
                fontsize=8,
                handlelength=1.5,
                borderpad=0.3,
                labelspacing=0.2,
            )

        self.event_canvas.draw_idle()

    def has_scatter_plot(self):
        return self.scatter_artist is not None

    def apply_scatter_axis_limits(self, x_lim, y_lim):
        if not self.has_scatter_plot():
            return
        self.ax_scatter.set_xlim(x_lim[0], x_lim[1])
        self.ax_scatter.set_ylim(y_lim[0], y_lim[1])
        self.scatter_canvas.draw_idle()

    def plot_scatter_data(
        self,
        scatter_data,
        alpha=0.1,
        binwidth_x=0.2,
        binwidth_y=0.2,
        x_lim=(-6.0, -2.0),
        y_lim=(0.0, 6.5),
        scatter_display=None,
    ):
        """Draw scatter, precomputed histograms, and precomputed KDE contours."""
        self.clear_scatter_plot()

        x = scatter_data["x"]
        y = scatter_data["y"]
        event_indices = scatter_data["event_indices"]

        if len(x) == 0:
            self.scatter_canvas.draw_idle()
            return

        self.scatter_event_indices = event_indices
        self.scatter_x_values = x
        self.scatter_y_values = y

        self.scatter_artist = self.ax_scatter.scatter(
            x,
            y,
            alpha=alpha,
            picker=True,
            rasterized=True,
        )

        display = scatter_display or {}
        draw_histogram_bars(self.ax_histx, display.get("hist_x"))
        draw_histogram_bars(self.ax_histy, display.get("hist_y"), orientation="horizontal")

        self.ax_scatter.set_xlabel("log10(Duration [s])")
        self.ax_scatter.set_ylabel("Blockage Depth [nA]")

        self.ax_histx.tick_params(axis="x", labelbottom=False)
        self.ax_histy.tick_params(axis="y", labelleft=False)

        self.ax_scatter.set_xlim(x_lim[0], x_lim[1])
        self.ax_scatter.set_ylim(y_lim[0], y_lim[1])

        kde = display.get("kde")
        if kde is not None:
            draw_kde_contours(
                self.ax_scatter,
                kde["xx"],
                kde["yy"],
                kde["zz"],
                levels=kde.get("levels"),
            )

        self.ax_scatter.set_xlim(x_lim[0], x_lim[1])
        self.ax_scatter.set_ylim(y_lim[0], y_lim[1])
        self.scatter_canvas.draw_idle()

    def set_events(self, events):
        self.events = events

    def _on_scatter_pick(self, event):
        """Handle clicks on scatter points and update the selected event view."""
        if self.scatter_artist is None or event.artist != self.scatter_artist:
            return

        if not hasattr(event, "ind") or len(event.ind) == 0:
            return

        point_index = int(event.ind[0])
        if point_index < 0 or point_index >= len(self.scatter_event_indices):
            return

        event_index = int(self.scatter_event_indices[point_index])
        if self.events is None:
            return
        if event_index < 0 or event_index >= len(self.events):
            return

        event_obj = self.events[event_index]
        selected_blockage = float(self.scatter_y_values[point_index])

        self.update_event_info(event_index, event_obj, selected_blockage)
        self.plot_event_trace(event_obj)
