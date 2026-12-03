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
from matplotlib.widgets import RectangleSelector
import numpy as np
import copy

from gui.scatter_kde import (
    KDE_SLOT_COUNT,
    KDE_SLOT_COLORS,
    KDE_SLOT_TITLES,
    KDE_SLOT_TEXT_Y,
    KdeSlotBox,
    compute_calibration_ratios,
    draw_histogram_bars,
    draw_kde_contours,
)


class EventAnalysisTab(QtWidgets.QWidget):
    kde_roi_requested = QtCore.pyqtSignal(int, int, object, object, float, float, float, float)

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
            QToolBar { spacing: 2px; padding: 0px; }
            QToolButton { padding: 2px; margin: 0px; }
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

        self.ax_scatter.set_xlabel("log10(Duration [s])")
        self.ax_scatter.set_ylabel("Blockage Depth [nA]")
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

        self.kde_status_label = QtWidgets.QLabel("")
        self.kde_status_label.setStyleSheet("color: #555555; font-style: italic;")

        left_layout.addWidget(self.scatter_toolbar)
        left_layout.addWidget(self.kde_status_label)
        left_layout.addWidget(self.scatter_canvas, stretch=1)

        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        self.kde_centers_group = QtWidgets.QGroupBox("KDE Centers")
        kde_centers_layout = QtWidgets.QVBoxLayout(self.kde_centers_group)
        kde_centers_layout.setContentsMargins(6, 6, 6, 6)
        kde_centers_layout.setSpacing(6)

        self.kde_slot_boxes = []
        for slot_idx in range(KDE_SLOT_COUNT):
            box = KdeSlotBox(KDE_SLOT_TITLES[slot_idx], KDE_SLOT_COLORS[slot_idx])
            box.clicked.connect(lambda _checked=False, idx=slot_idx: self._on_kde_box_clicked(idx))
            box.clear_requested.connect(lambda idx=slot_idx: self._on_kde_box_clear(idx))
            kde_centers_layout.addWidget(box)
            self.kde_slot_boxes.append(box)

        self.calibration_group = QtWidgets.QGroupBox("Automatic Calibration")
        calibration_layout = QtWidgets.QGridLayout(self.calibration_group)
        calibration_layout.setContentsMargins(6, 6, 6, 6)
        calibration_layout.setHorizontalSpacing(10)
        calibration_layout.setVerticalSpacing(4)

        calibration_layout.addWidget(QtWidgets.QLabel(""), 0, 0)
        calibration_layout.addWidget(QtWidgets.QLabel("KDE 1"), 0, 1, alignment=QtCore.Qt.AlignRight)
        calibration_layout.addWidget(QtWidgets.QLabel("KDE 2"), 0, 2, alignment=QtCore.Qt.AlignRight)

        calibration_layout.addWidget(QtWidgets.QLabel("Blockage ratio:"), 1, 0)
        calibration_layout.addWidget(QtWidgets.QLabel("Duration ratio:"), 2, 0)

        self.calibration_labels = {
            "blockage": {
                0: QtWidgets.QLabel("-"),
                1: QtWidgets.QLabel("-"),
            },
            "duration": {
                0: QtWidgets.QLabel("-"),
                1: QtWidgets.QLabel("-"),
            },
        }
        for row_key, row_idx in (("blockage", 1), ("duration", 2)):
            for slot_idx in (0, 1):
                label = self.calibration_labels[row_key][slot_idx]
                label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                calibration_layout.addWidget(label, row_idx, slot_idx + 1)

        right_layout.addWidget(self.kde_centers_group, stretch=0)
        right_layout.addWidget(self.calibration_group, stretch=0)
        right_layout.addStretch(1)

        main_layout.addWidget(left_widget, stretch=2)
        main_layout.addWidget(right_widget, stretch=1)

        self.scatter_artist = None
        self.scatter_x_values = np.asarray([])
        self.scatter_y_values = np.asarray([])
        self.kde_slots = [None] * KDE_SLOT_COUNT
        self.kde_slot_artists = [{"marker": None, "text": None} for _ in range(KDE_SLOT_COUNT)]
        self.kde_pending_slot = None
        self._kde_roi_request_id = 0
        self.kde_roi_selector = None
        self._setup_kde_roi_selector()

        self.scatter_pick_connection_id = self.scatter_canvas.mpl_connect(
            "pick_event",
            self._on_scatter_pick,
        )
        self.scatter_key_connection_id = self.scatter_canvas.mpl_connect(
            "key_press_event",
            self._on_scatter_key_press,
        )

    def has_scatter_plot(self):
        return self.scatter_artist is not None

    def apply_scatter_axis_limits(self, x_lim, y_lim):
        if not self.has_scatter_plot():
            return
        self.ax_scatter.set_xlim(x_lim[0], x_lim[1])
        self.ax_scatter.set_ylim(y_lim[0], y_lim[1])
        self.scatter_canvas.draw_idle()

    def clear_plots(self):
        self._cancel_roi_select(silent=True)
        self.kde_slots = [None] * KDE_SLOT_COUNT
        self.kde_slot_artists = [{"marker": None, "text": None} for _ in range(KDE_SLOT_COUNT)]

        self.ax_scatter.clear()
        self.ax_histx.clear()
        self.ax_histy.clear()
        self.ax_histx.tick_params(axis="x", labelbottom=False)
        self.ax_histy.tick_params(axis="y", labelleft=False)
        self.ax_scatter.set_xlabel("log10(Duration [s])")
        self.ax_scatter.set_ylabel("Blockage Depth [nA]")

        self.scatter_artist = None
        self.scatter_x_values = np.asarray([])
        self.scatter_y_values = np.asarray([])
        self.kde_status_label.setText("")
        self._update_kde_slot_boxes()
        self._update_calibration_display()
        self.scatter_canvas.draw_idle()
        self._setup_kde_roi_selector()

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
        """Draw scatter from arrays prepared by a background worker."""
        self.clear_plots()

        x = scatter_data["x"]
        y = scatter_data["y"]
        if len(x) == 0:
            self.scatter_canvas.draw_idle()
            return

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
            self._apply_auto_kde_slots(kde.get("auto_slots"))

        self.ax_scatter.set_xlim(x_lim[0], x_lim[1])
        self.ax_scatter.set_ylim(y_lim[0], y_lim[1])
        self._setup_kde_roi_selector()
        self.scatter_canvas.draw_idle()

    def _setup_kde_roi_selector(self):
        if self.kde_roi_selector is not None:
            try:
                self.kde_roi_selector.set_active(False)
            except Exception:
                pass

        self.kde_roi_selector = RectangleSelector(
            self.ax_scatter,
            self._on_kde_roi_selected,
            useblit=False,
            button=[1],
            minspanx=5,
            minspany=5,
            spancoords="pixels",
            props={
                "facecolor": "cyan",
                "edgecolor": "#1f77b4",
                "alpha": 0.25,
                "linewidth": 1.2,
            },
            interactive=False,
        )
        self.kde_roi_selector.set_active(self.kde_pending_slot is not None)

    def _apply_auto_kde_slots(self, slots):
        """Place centers that a worker already computed."""
        self.kde_slots = [None] * KDE_SLOT_COUNT
        if not slots:
            self._redraw_all_kde_slots()
            return
        for slot_idx, slot in enumerate(slots[:KDE_SLOT_COUNT]):
            if slot is None:
                continue
            self.kde_slots[slot_idx] = copy.deepcopy(slot)
        self._redraw_all_kde_slots()

    def _clear_kde_slot_artists(self, slot_idx):
        artists = self.kde_slot_artists[slot_idx]
        for key in ("marker", "text"):
            artist = artists.get(key)
            if artist is not None:
                try:
                    artist.remove()
                except ValueError:
                    pass
                artists[key] = None

    def _update_kde_slot_boxes(self):
        for slot_idx, box in enumerate(self.kde_slot_boxes):
            box.set_slot_data(self.kde_slots[slot_idx])
            box.set_pending(self.kde_pending_slot == slot_idx)

    def _update_calibration_display(self):
        ratios = compute_calibration_ratios(self.kde_slots)
        for slot_idx in (0, 1):
            blockage = ratios["blockage"][slot_idx]
            duration = ratios["duration"][slot_idx]
            self.calibration_labels["blockage"][slot_idx].setText(
                f"{blockage:.3f}" if blockage is not None else "-"
            )
            self.calibration_labels["duration"][slot_idx].setText(
                f"{duration:.3f}" if duration is not None else "-"
            )

    def _redraw_all_kde_slots(self):
        for slot_idx in range(KDE_SLOT_COUNT):
            self._clear_kde_slot_artists(slot_idx)
            slot = self.kde_slots[slot_idx]
            if slot is None:
                continue

            kde_x = float(slot["x"])
            kde_y = float(slot["y"])
            color = KDE_SLOT_COLORS[slot_idx]
            title = KDE_SLOT_TITLES[slot_idx]

            marker = self.ax_scatter.scatter(
                kde_x,
                kde_y,
                c=color,
                s=64,
                marker="x",
                linewidths=1.8,
                picker=True,
                pickradius=12,
                zorder=6,
            )
            text = self.ax_scatter.text(
                0.98,
                KDE_SLOT_TEXT_Y[slot_idx],
                (
                    f"{title}:\n"
                    f"duration = {10**kde_x * 1000:.3f} ms\n"
                    f"blockage = {kde_y:.2f} nA"
                ),
                transform=self.ax_scatter.transAxes,
                ha="right",
                va="top",
                multialignment="center",
                bbox={
                    "facecolor": color,
                    "edgecolor": color,
                    "alpha": 0.18,
                    "pad": 5,
                },
                fontsize=9,
                zorder=6,
            )
            self.kde_slot_artists[slot_idx] = {"marker": marker, "text": text}

        self._update_kde_slot_boxes()
        self._update_calibration_display()
        self.scatter_canvas.draw_idle()

    def _remove_kde_slot(self, slot_idx):
        self._clear_kde_slot_artists(slot_idx)
        self.kde_slots[slot_idx] = None
        self._update_kde_slot_boxes()
        self._update_calibration_display()
        self.scatter_canvas.draw_idle()

    def _on_kde_box_clicked(self, slot_idx):
        if not self.has_scatter_plot():
            return
        self._start_roi_select(slot_idx)

    def _on_kde_box_clear(self, slot_idx):
        self._remove_kde_slot(slot_idx)

    def _start_roi_select(self, slot_idx):
        self._cancel_roi_select(silent=True)
        self.kde_pending_slot = int(slot_idx)
        title = KDE_SLOT_TITLES[slot_idx]
        self.kde_status_label.setText(
            f"Draw a rectangle for {title} (Esc to cancel)"
        )
        self._update_kde_slot_boxes()
        self.kde_roi_selector.set_active(True)
        self.scatter_canvas.setFocus()

    def _cancel_roi_select(self, silent=False):
        if self.kde_roi_selector is not None:
            self.kde_roi_selector.set_active(False)
        self.kde_pending_slot = None
        self._update_kde_slot_boxes()
        if not silent:
            self.kde_status_label.setText("")

    def _parse_roi_bounds(self, *args):
        if len(args) == 2:
            eclick, erelease = args
            if eclick.xdata is None or erelease.xdata is None:
                return None
            if eclick.ydata is None or erelease.ydata is None:
                return None
            x_min, x_max = sorted([float(eclick.xdata), float(erelease.xdata)])
            y_min, y_max = sorted([float(eclick.ydata), float(erelease.ydata)])
            return x_min, x_max, y_min, y_max

        if len(args) == 4:
            x_min, x_max, y_min, y_max = args
            return float(x_min), float(x_max), float(y_min), float(y_max)

        return None

    def _on_kde_roi_selected(self, *args):
        if self.kde_pending_slot is None:
            return

        bounds = self._parse_roi_bounds(*args)
        if bounds is None:
            return

        x_min, x_max, y_min, y_max = bounds
        if len(self.scatter_x_values) == 0:
            self._cancel_roi_select()
            return

        self._kde_roi_request_id += 1
        request_id = self._kde_roi_request_id
        slot_idx = int(self.kde_pending_slot)
        self.kde_status_label.setText("Computing KDE center…")
        self.kde_roi_requested.emit(
            request_id,
            slot_idx,
            self.scatter_x_values,
            self.scatter_y_values,
            x_min,
            x_max,
            y_min,
            y_max,
        )

    def apply_kde_roi_result(self, request_id, slot_idx, center, bounds):
        """Apply a KDE center computed off the GUI thread."""
        if int(request_id) != self._kde_roi_request_id:
            return
        if self.kde_pending_slot is None or int(self.kde_pending_slot) != int(slot_idx):
            return
        if center is None:
            title = KDE_SLOT_TITLES[int(slot_idx)]
            self.kde_status_label.setText(
                f"Not enough points for {title} — draw a larger rectangle (Esc to cancel)"
            )
            return

        x_min, x_max, y_min, y_max = bounds
        self.kde_slots[int(slot_idx)] = {
            "x": float(center[0]),
            "y": float(center[1]),
            "source": "manual",
            "roi": {
                "x_min": float(x_min),
                "x_max": float(x_max),
                "y_min": float(y_min),
                "y_max": float(y_max),
            },
        }
        self._cancel_roi_select(silent=True)
        self.kde_status_label.setText("")
        self._redraw_all_kde_slots()

    def get_kde_analysis_state(self):
        """Return serializable KDE slot and calibration state for persistence."""
        slots = []
        for slot in self.kde_slots:
            slots.append(copy.deepcopy(slot) if slot is not None else None)
        return {
            "slots": slots,
            "calibration": compute_calibration_ratios(self.kde_slots),
        }

    def apply_kde_analysis_state(self, state):
        """Restore KDE slots and redraw after a scatter plot is already shown."""
        if not state:
            return

        slots = state.get("slots")
        if not isinstance(slots, list):
            return

        self.kde_slots = [None] * KDE_SLOT_COUNT
        for slot_idx, slot in enumerate(slots[:KDE_SLOT_COUNT]):
            if slot is None:
                continue
            self.kde_slots[slot_idx] = copy.deepcopy(slot)

        self._redraw_all_kde_slots()

    def _on_scatter_key_press(self, event):
        if event.key != "escape":
            return
        if self.kde_pending_slot is None:
            return
        self._cancel_roi_select()

    def _on_scatter_pick(self, event):
        if self.kde_pending_slot is not None:
            return

        artist = event.artist
        for slot_idx, artists in enumerate(self.kde_slot_artists):
            if artists.get("marker") is artist:
                self._start_roi_select(slot_idx)
                return
