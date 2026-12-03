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


class NoiseAnalysisTab(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(6)

        self.control_group = QtWidgets.QGroupBox("Noise Analysis")
        control_layout = QtWidgets.QGridLayout(self.control_group)
        control_layout.setContentsMargins(6, 6, 6, 6)
        control_layout.setHorizontalSpacing(8)
        control_layout.setVerticalSpacing(4)

        self.run_button = QtWidgets.QPushButton("Run Noise Analysis")
        self.run_button.setMinimumHeight(30)
        self.run_button.setMinimumWidth(170)
        self.run_button.setMaximumWidth(170)

        self.info_label = QtWidgets.QLabel("Noise analysis uses only the first 5 active files.")
        self.info_label.setWordWrap(False)
        self.info_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)

        self.raw_ptp_title = QtWidgets.QLabel("Raw I<sub>PtP</sub>:")
        self.raw_rms_title = QtWidgets.QLabel("Raw I<sub>RMS</sub>:")

        self.res_ptp_title = QtWidgets.QLabel("Resampled I<sub>PtP</sub>:")
        self.res_rms_title = QtWidgets.QLabel("Resampled I<sub>RMS</sub>:")
        self.info_label.setFont(self.raw_ptp_title.font())

        left_col = QtWidgets.QVBoxLayout()
        left_col.setSpacing(6)
        left_col.addWidget(self.run_button, 0, QtCore.Qt.AlignLeft)
        left_col.addWidget(self.info_label, 0, QtCore.Qt.AlignLeft)

        raw_col = QtWidgets.QVBoxLayout()
        raw_col.setSpacing(4)
        raw_col.addWidget(self.raw_ptp_title)
        raw_col.addWidget(self.raw_rms_title)

        res_col = QtWidgets.QVBoxLayout()
        res_col.setSpacing(4)
        res_col.addWidget(self.res_ptp_title)
        res_col.addWidget(self.res_rms_title)

        control_layout.addLayout(left_col, 0, 0)
        control_layout.addLayout(raw_col, 0, 1)
        control_layout.addLayout(res_col, 0, 2)
        control_layout.setColumnStretch(0, 1)
        control_layout.setColumnStretch(1, 1)
        control_layout.setColumnStretch(2, 1)

        self.figure = Figure(figsize=(10, 4.8))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setIconSize(QtCore.QSize(16, 16))
        self.toolbar.setFixedHeight(28)
        self.toolbar.setStyleSheet(
            """
            QToolBar { spacing: 2px; padding: 0px; }
            QToolButton { padding: 2px; margin: 0px; }
            """
        )

        gs = self.figure.add_gridspec(1, 2, wspace=0.25)
        self.ax_psd = self.figure.add_subplot(gs[0, 0])
        self.ax_integrated = self.figure.add_subplot(gs[0, 1])
        self._setup_axes()

        self.figure.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.13)

        main_layout.addWidget(self.control_group)
        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.canvas, stretch=1)

    def _setup_axes(self):
        self.ax_psd.set_xlabel("Frequency (Hz)")
        self.ax_psd.set_ylabel("Input-referred power (pA²/Hz)")
        self.ax_psd.set_xscale("log")
        self.ax_psd.set_yscale("log")

        self.ax_integrated.set_xlabel("Frequency (Hz)")
        self.ax_integrated.set_ylabel("Integrated noise current (pA_RMS)")
        self.ax_integrated.set_xscale("log")
        self.ax_integrated.set_yscale("log")

    def clear_plots(self):
        self.ax_psd.clear()
        self.ax_integrated.clear()
        self._setup_axes()
        self.canvas.draw_idle()

    def reset_metrics(self):
        self.info_label.setText("Noise analysis uses only the first 5 active files.")
        self.raw_ptp_title.setText("Raw I<sub>PtP</sub>: - nA")
        self.raw_rms_title.setText("Raw I<sub>RMS</sub>: - nA")
        self.res_ptp_title.setText("Resampled I<sub>PtP</sub>: - nA")
        self.res_rms_title.setText("Resampled I<sub>RMS</sub>: - nA")

    def apply_noise_results(self, result):
        if result is None:
            return

        freq = np.asarray(result.get("freq", []))
        psd = np.asarray(result.get("psd", []))
        rms = np.asarray(result.get("rms", []))

        self.clear_plots()

        if freq.size > 0 and psd.size > 0:
            self.ax_psd.plot(freq, psd * 1e6, color="tab:green")

        if freq.size > 0 and rms.size > 0:
            self.ax_integrated.plot(freq, rms * 1e3, color="tab:green")

        files_used_text = result.get("files_used_text")
        if not files_used_text:
            files_used_text = str(result.get("files_used", 0))
        self.info_label.setText(f"Files: {files_used_text}")
        self.raw_ptp_title.setText(f"Raw I<sub>PtP</sub>: {result.get('raw_ptp', 0.0):.3f} nA")
        self.raw_rms_title.setText(f"Raw I<sub>RMS</sub>: {result.get('raw_rms', 0.0):.3f} nA")
        self.res_ptp_title.setText(
            f"Resampled I<sub>PtP</sub>: {result.get('resampled_ptp', 0.0):.3f} nA"
        )
        self.res_rms_title.setText(
            f"Resampled I<sub>RMS</sub>: {result.get('resampled_rms', 0.0):.3f} nA"
        )

        self.canvas.draw_idle()
