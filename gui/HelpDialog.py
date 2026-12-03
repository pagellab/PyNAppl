__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


from pathlib import Path
from PyQt5 import QtWidgets
from PyQt5.QtGui import QIcon

ICON_PATH = Path(__file__).resolve().parents[1] / "assets" / "PyNAppl.ico"


class HelpDialog(QtWidgets.QDialog):
    """Modal dialog containing a compact user guide for the application."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PyNAppl Help")
        self.resize(900, 620)
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))

        layout = QtWidgets.QVBoxLayout(self)

        viewer = QtWidgets.QTextBrowser(self)
        viewer.setOpenExternalLinks(True)
        viewer.setHtml(
            """
            <h2>PyNAppl - Quick User Guide</h2>
            <p>
              This guide summarizes the typical workflow, parameter meaning, and practical troubleshooting steps.
            </p>

            <h3>1) Typical Workflow</h3>
            <ol>
              <li><b>Load data</b> with <i>Load Data</i> and verify active/inactive file lists.</li>
              <li><b>Inspect Data Viewer</b> (raw/resampled/threshold) and set processing parameters.</li>
              <li><b>Run Baseline QC</b> to flag problematic files (negative spikes, unstable baseline/noise).</li>
              <li><b>Run Event Detection</b> to extract events and inspect scatter + single-event traces.</li>
              <li><b>Review Event Analysis</b> for KDE centers and automatic calibration.</li>
              <li><b>Run Noise Analysis</b> to inspect PSD and RMS/PTP metrics.</li>
            </ol>

            <h3>2) Parameter Notes</h3>
            <ul>
              <li>
                <b>decimationFactor</b>: downsampling factor during resampling.<br/>
                Higher values reduce runtime and memory, but also reduce temporal detail and can smooth short events.
              </li>
              <li>
                <b>f_pass_kHz</b>: low-pass cutoff used before/with decimation.<br/>
                Lower values suppress high-frequency noise more strongly; too low can attenuate sharp event edges.
              </li>
              <li>
                <b>deviation_sigma</b>: threshold factor in adaptive event thresholding (multiplier on sigma, not a fixed percentile).<br/>
                Larger values move thresholds farther from the baseline model (stricter detection), smaller values detect more events but may increase false positives.
              </li>
              <li>
                <b>min_blockage</b> (ratio): minimum relative event depth required to accept an event.<br/>
                Larger values reject shallow events; smaller values include weaker blockages.
              </li>
              <li>
                <b>Baseline QC thresholds</b> (<i>negative / mean / std</i>): control file-level quality filtering.<br/>
                Tight thresholds remove more suspicious files, but can also remove borderline good data.
              </li>
            </ul>

            <h3>3) Event Detection vs. Event Analysis</h3>
            <ul>
              <li><b>Event Detection</b> shows the event scatter plot with 68% and 95% KDE contour lines only. Use it to inspect individual events.</li>
              <li><b>Event Analysis</b> shows the same scatter plot plus three interactive KDE centers and automatic calibration ratios.</li>
              <li>KDE contours indicate high-density regions in event scatter space (duration vs blockage).</li>
              <li>Two primary KDE centers (red/orange) and one calibrant center for DNA (green) appear as colored panels on the right in <b>Event Analysis</b>.</li>
              <li>Click a colored panel (empty or filled) to draw a rectangle in the scatter plot and set that KDE center (Esc cancels).</li>
              <li>Use the small <b>×</b> on a filled panel to remove that KDE center.</li>
              <li><b>Automatic Calibration</b> divides KDE 1 and KDE 2 blockage and duration by the calibrant values.</li>
            </ul>

            <h3>4) Things To Watch Out For</h3>
            <ul>
              <li>Very large datasets may take longer and can trigger temporary disk-backed buffers.</li>
              <li>Event detection is sensitive to baseline quality and resampling settings.</li>
              <li>If event quality degrades at the start of a run, consider excluding problematic initial files and rerunning.</li>
              <li>Changing active/inactive selection invalidates old QC overlays and event context.</li>
            </ul>

            <h3>5) If Something Goes Wrong</h3>
            <ul>
              <li><b>\"No active data available\"</b>: make sure files are loaded and at least one file is active.</li>
              <li><b>\"Resampling failed\"</b>: verify numeric input fields; try lower decimation and moderate cutoff values.</li>
              <li><b>\"Event detection failed\"</b>: verify threshold settings and baseline quality first.</li>
              <li><b>Unexpected UI state</b>: cancel running tasks, then rebuild from <i>Load Data</i> or baseline plot.</li>
            </ul>

            <h3>6) Recommended Recovery Sequence</h3>
            <ol>
              <li>Press <i>Cancel</i> and wait until progress is finalized.</li>
              <li>Verify active file selection.</li>
              <li>Run/refresh resampling and threshold plot.</li>
              <li>Repeat baseline QC and event detection.</li>
            </ol>
            """
        )
        layout.addWidget(viewer)

        close_button = QtWidgets.QPushButton("Close", self)
        close_button.clicked.connect(self.accept)
        layout.addWidget(close_button)
