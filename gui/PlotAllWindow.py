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


class PlotAllWindow(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("All Active Data")
        self.resize(1200, 700)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        self.figure = Figure(figsize=(12, 6))
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)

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

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

    def apply_plot_data(self, prepared_data):
        if prepared_data is None:
            return

        ax = self.ax
        ax.clear()

        if prepared_data.raw_x is not None:
            ax.plot(
                prepared_data.raw_x,
                prepared_data.raw_y,
                label="Raw (Min/Max)",
                color="lightsteelblue",
                linewidth=0.5,
            )
            ax.set_ylim(prepared_data.y_lim)
            ax.set_ylabel(prepared_data.y_label)
            ax.set_xlabel("Time [s]")

            for xpos in prepared_data.vlines_positions:
                ax.axvline(x=xpos, color="lightcoral", linewidth=0.5)

        if prepared_data.resampled_x is not None:
            ax.plot(
                prepared_data.resampled_x,
                prepared_data.resampled_y,
                label="Resampled",
                color="royalblue",
                linewidth=0.8,
            )

        if prepared_data.threshold_x is not None:
            ax.plot(
                prepared_data.threshold_x,
                prepared_data.threshold_y,
                label="Threshold",
                color="red",
                linestyle="--",
                linewidth=0.8,
            )

        ax.legend(loc="upper right")
        self.canvas.draw()