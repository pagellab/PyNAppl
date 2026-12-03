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


class DataViewerTab(QtWidgets.QWidget):
    """Matplotlib-backed tab for the concatenated raw/resampled time trace."""

    def __init__(self, parent=None):
        """
        Build figure, canvas, navigation toolbar, and default axis labels.

        Parameters
        ----------
        parent : QWidget, optional
            Qt parent for memory management.
        """
        super().__init__(parent)

        # Main layout for toolbar and plot canvas
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        # Create figure and canvas
        self.figure = Figure(figsize=(10, 5.5))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)

        # Add the standard matplotlib navigation toolbar
        self.toolbar = NavigationToolbar(self.canvas, self)

        # Make toolbar more compact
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

        # Let the canvas use most of the available space
        self.canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Expanding,
        )

        # Default axis labels
        self.ax.set_xlabel("Time [s]")
        self.ax.set_ylabel("Current [nA]")
        self.ax.set_xlim(0, 10)

        # Optional plot handles
        self.threshold_line_plot = None
        self.mean_line_plot = None

        # Add toolbar and canvas to the layout
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

        self.figure.subplots_adjust(
            left=0.08,
            right=0.97,
            top=0.97,
            bottom=0.12,
        )

    def plot_data(self, data):
        """
        Quick debug plot: replace axes contents with ``data`` (1D sequence).

        Parameters
        ----------
        data : array-like
            Values plotted against implicit index.
        """
        self.ax.clear()
        self.ax.plot(data)
        self.canvas.draw()

    def apply_plot_data(self, prepared_data, y_lim=None):
        """
        Render ``PlottingData`` produced by ``PlotWorker`` (raw/resampled/threshold).

        Parameters
        ----------
        prepared_data : PlottingData
            Bundle describing which series to draw and whether to clear axes.
        y_lim : tuple of float, optional
            Fixed ``(ymin, ymax)`` window for the current trace.
        """
        if prepared_data is None:
            return

        ax = self.ax
        canvas = self.canvas

        # Clear the axes if a full redraw is requested
        if prepared_data.clear_axes:
            ax.clear()

        # Remove old resampled line before drawing a new one
        if prepared_data.resampled_x is not None:
            for line in list(ax.get_lines()):
                if line.get_label() == "Resampled":
                    line.remove()

        # Remove old threshold line before drawing a new one
        if prepared_data.threshold_x is not None:
            for line in list(ax.get_lines()):
                if line.get_label() == "Threshold":
                    line.remove()

        existing_labels = [line.get_label() for line in ax.get_lines()]

        # Draw raw data only once unless the axes were cleared
        if prepared_data.raw_x is not None and "Raw (Min/Max)" not in existing_labels:
            ax.plot(
                prepared_data.raw_x,
                prepared_data.raw_y,
                label="Raw (Min/Max)",
                color="lightsteelblue",
                linewidth=0.5,
            )

            ax.set_ylabel(prepared_data.y_label)
            ax.set_xlabel("Time [s]")

            for xpos in prepared_data.vlines_positions:
                ax.axvline(x=xpos, color="lightcoral", linewidth=0.5)

        # Draw resampled data
        if prepared_data.resampled_x is not None:
            ax.plot(
                prepared_data.resampled_x,
                prepared_data.resampled_y,
                label="Resampled",
                color="royalblue",
                linewidth=0.8,
            )

        # Draw threshold data
        if prepared_data.threshold_x is not None:
            ax.plot(
                prepared_data.threshold_x,
                prepared_data.threshold_y,
                label="Threshold",
                color="red",
                linestyle="--",
                linewidth=0.8,
            )

        if y_lim is not None:
            ax.set_ylim(y_lim[0], y_lim[1])
        elif prepared_data.raw_x is not None and getattr(prepared_data, "y_lim", None) is not None:
            _, y_max = prepared_data.y_lim
            ax.set_ylim(-0.5, y_max)

        ax.legend(loc="upper right")
        canvas.draw()