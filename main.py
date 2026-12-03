__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import sys
import traceback
from pathlib import Path
from PyQt5.QtWidgets import QApplication, QMainWindow
from PyQt5.QtGui import QIcon

from gui.GUI import Ui_MainWindow
from gui.Controller import LogicHandler
from data_processing.event_persistence import _agent_log

BASE_DIR = Path(__file__).resolve().parent
APP_ICON_PATH = BASE_DIR / "assets" / "PyNAppl.ico"


class MainWindow(QMainWindow):
    """Top-level window hosting generated ``Ui_MainWindow`` widgets and ``LogicHandler``."""

    # Build UI from ``Ui_MainWindow`` and attach non-generated controller logic.
    def __init__(self):
        super().__init__()

        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        if APP_ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.logic = LogicHandler(self, self.ui)

        self.active_file_list = []

    def closeEvent(self, event):
        """
        Release memmap/temp files owned by ``LogicHandler`` datasets before exit.

        Parameters
        ----------
        event : QCloseEvent
            Qt close event forwarded to ``super`` after cleanup.
        """
        # Ensure temp-backed datasets are cleaned up when the app closes.
        try:
            if hasattr(self, "logic"):
                self.logic._cleanup_dataset(self.logic.preview_data)
                self.logic._cleanup_dataset(self.logic.active_data)
                if self.logic.full_data is not self.logic.active_data:
                    self.logic._cleanup_dataset(self.logic.full_data)
        finally:
            super().closeEvent(event)


def _debug_excepthook(exc_type, exc_value, exc_tb):
    # region agent log
    _agent_log(
        "X",
        "main.excepthook",
        "uncaught exception",
        {
            "type": getattr(exc_type, "__name__", str(exc_type)),
            "message": str(exc_value),
            "traceback": "".join(
                traceback.format_exception(exc_type, exc_value, exc_tb)
            )[-3000:],
        },
    )
    # endregion
    sys.__excepthook__(exc_type, exc_value, exc_tb)


def main():
    """Launch the PyNAppl GUI (entry point for ``pynappl`` / ``python main.py``)."""
    sys.excepthook = _debug_excepthook
    app = QApplication(sys.argv)
    if APP_ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(APP_ICON_PATH)))

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()