__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


# -*- coding: utf-8 -*-

from PyQt5 import QtCore, QtGui, QtWidgets

from gui.DataViewer import DataViewerTab
from gui.BaselineCheck import BaselineCheckTab
from gui.EventDetection import EventDetectionTab
from gui.EventAnalysisResults import EventAnalysisTab
from gui.NoiseAnalysis import NoiseAnalysisTab


class Ui_MainWindow(object):
    """Qt Designer-style shim that programmatically builds ``MainWindow`` widgets."""

    def setupUi(self, MainWindow):
        """
        Instantiate layouts, controls, tab widgets, and timers on ``MainWindow``.

        Parameters
        ----------
        MainWindow : QMainWindow
            Host window receiving ``centralwidget`` and docked child widgets.
        """
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1520, 860)
        MainWindow.setMinimumSize(1520, 860)

        font = QtGui.QFont()
        font.setPointSize(11)
        MainWindow.setFont(font)

        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")

        # Main layout
        self.main_layout = QtWidgets.QVBoxLayout(self.centralwidget)
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(10)

        # Horizontal split
        self.top_layout = QtWidgets.QHBoxLayout()
        self.top_layout.setSpacing(12)

        # Left and right areas
        self.left_layout = QtWidgets.QVBoxLayout()
        self.left_layout.setSpacing(10)

        self.right_layout = QtWidgets.QVBoxLayout()
        self.right_layout.setSpacing(10)

        # ------------------------------------------------------------
        # Top controls area on the left
        # ------------------------------------------------------------
        self.controls_layout = QtWidgets.QHBoxLayout()
        self.controls_layout.setSpacing(10)

        # Load + metadata block
        self.load_block_layout = QtWidgets.QVBoxLayout()
        self.load_block_layout.setSpacing(6)

        self.load_row = QtWidgets.QHBoxLayout()
        self.load_row.setSpacing(8)

        self.load_files_button = QtWidgets.QPushButton(self.centralwidget)
        self.load_files_button.setObjectName("load_files_button")
        self.load_files_button.setMinimumHeight(30)
        self.load_files_button.setMinimumWidth(150)
        self.load_files_button.setMaximumWidth(180)

        self.filetype_combo = QtWidgets.QComboBox(self.centralwidget)
        self.filetype_combo.setObjectName("filetype_combo")
        self.filetype_combo.addItems([".log", ".pkl", ".abf (later)"])
        self.filetype_combo.setMinimumHeight(30)
        self.filetype_combo.setMaximumWidth(120)

        self.load_row.addWidget(self.load_files_button, 0)
        self.load_row.addWidget(self.filetype_combo, 0)
        self.load_row.addStretch()

        # ─── Metadata Group ──────────────────────────────
        self.metadata_grp = QtWidgets.QGroupBox(self.centralwidget)
        self.metadata_grp.setObjectName("metadata_grp")
        self.metadata_grp.setMinimumHeight(90)
        self.metadata_grp.setMinimumWidth(420)
        self.metadata_grp.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

        self.loaded_files_label = QtWidgets.QLabel(self.centralwidget)
        self.loaded_files_label.setObjectName("loaded_files_label")
        self.loaded_files_label.setWordWrap(True)
        self.loaded_files_label.setMaximumHeight(40)
        self.loaded_files_label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

        meta_grid = QtWidgets.QGridLayout(self.metadata_grp)
        meta_grid.setContentsMargins(8, 6, 8, 8)
        meta_grid.setHorizontalSpacing(10)
        meta_grid.setVerticalSpacing(6)

        meta_items = [
            ("Sample Rate", "sample_rate"),
            ("Voltage", "voltage"),
            ("Mean Current", "mean"),
            ("Resampled Sigma", "std"),
        ]

        self.meta_labels = {}
        self.meta_units = {}

        for row, (label_text, key) in enumerate(meta_items[:2]):
            label = QtWidgets.QLabel(label_text + ":")
            value = QtWidgets.QLabel("-")
            unit = QtWidgets.QLabel("")
            value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

            self.meta_labels[key] = value
            self.meta_units[key] = unit

            meta_grid.addWidget(label, row, 0)
            meta_grid.addWidget(value, row, 1)
            meta_grid.addWidget(unit, row, 2)

        for row, (label_text, key) in enumerate(meta_items[2:]):
            label = QtWidgets.QLabel(label_text + ":")
            value = QtWidgets.QLabel("-")
            unit = QtWidgets.QLabel("")
            value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

            self.meta_labels[key] = value
            self.meta_units[key] = unit

            meta_grid.addWidget(label, row, 3)
            meta_grid.addWidget(value, row, 4)
            meta_grid.addWidget(unit, row, 5)

        meta_grid.setColumnStretch(1, 1)
        meta_grid.setColumnStretch(4, 1)

        self.load_block_layout.addLayout(self.load_row)
        self.load_block_layout.addSpacing(4)
        self.load_block_layout.addWidget(self.loaded_files_label)
        self.load_block_layout.addWidget(self.metadata_grp)

        _settings_panel_spacing = 8
        _compact_settings_box_height = 88
        _processing_column_height = (
            2 * _compact_settings_box_height + _settings_panel_spacing
        )
        _event_options_height = 66
        _plot_column_spacing = 4
        _plot_limits_height = (
            _processing_column_height
            - _event_options_height
            - _plot_column_spacing
        )
        _settings_panel_width_scale = 1.08
        _settings_label_col_width = int(round(132 * _settings_panel_width_scale))
        _settings_input_col_width = 50
        _settings_box_base_width = 16 + 132 + 6 + _settings_input_col_width + 6 + 28
        _settings_box_width = int(round(_settings_box_base_width * _settings_panel_width_scale))
        _settings_unit_col_width = _settings_box_width - (
            16 + _settings_label_col_width + 6 + _settings_input_col_width + 6
        )

        # ─── Data Processing Group ──────────────────────────────
        self.data_processing_grp = QtWidgets.QGroupBox(self.centralwidget)
        self.data_processing_grp.setObjectName("data_processing_grp")
        self.data_processing_grp.setFixedWidth(_settings_box_width)
        self.data_processing_grp.setFixedHeight(_compact_settings_box_height)

        data_grid = QtWidgets.QGridLayout(self.data_processing_grp)
        data_grid.setContentsMargins(8, 8, 8, 8)
        data_grid.setHorizontalSpacing(6)
        data_grid.setVerticalSpacing(4)

        self.decimationFactor_label = QtWidgets.QLabel(self.data_processing_grp)
        self.decimationFactor_label.setObjectName("decimationFactor_label")

        self.decimationFactor_input = QtWidgets.QLineEdit(self.data_processing_grp)
        self.decimationFactor_input.setObjectName("decimationFactor_input")
        self.decimationFactor_input.setText("50")
        self.decimationFactor_input.setFixedWidth(_settings_input_col_width)
        self.decimationFactor_input.setMinimumHeight(26)

        self.f_pass_kHz_label = QtWidgets.QLabel(self.data_processing_grp)
        self.f_pass_kHz_label.setObjectName("f_pass_kHz_label")

        self.f_pass_kHz_input = QtWidgets.QLineEdit(self.data_processing_grp)
        self.f_pass_kHz_input.setObjectName("f_pass_kHz_input")
        self.f_pass_kHz_input.setText("100")
        self.f_pass_kHz_input.setFixedWidth(_settings_input_col_width)
        self.f_pass_kHz_input.setMinimumHeight(26)

        self.f_pass_kHz_unit = QtWidgets.QLabel(self.data_processing_grp)
        self.f_pass_kHz_unit.setObjectName("f_pass_kHz_unit")
        self.decimationFactor_unit_spacer = QtWidgets.QLabel(self.data_processing_grp)

        data_grid.addWidget(self.decimationFactor_label, 0, 0)
        data_grid.addWidget(self.decimationFactor_input, 0, 1)
        data_grid.addWidget(self.decimationFactor_unit_spacer, 0, 2)
        data_grid.addWidget(self.f_pass_kHz_label, 1, 0)
        data_grid.addWidget(self.f_pass_kHz_input, 1, 1)
        data_grid.addWidget(self.f_pass_kHz_unit, 1, 2)
        data_grid.setColumnMinimumWidth(0, _settings_label_col_width)
        data_grid.setColumnMinimumWidth(1, _settings_input_col_width)

        # ─── Adaptive Threshold Group ──────────────────────────────
        self.adaptive_threshold_grp = QtWidgets.QGroupBox(self.centralwidget)
        self.adaptive_threshold_grp.setObjectName("adaptive_threshold_grp")
        self.adaptive_threshold_grp.setFixedWidth(_settings_box_width)
        self.adaptive_threshold_grp.setFixedHeight(_compact_settings_box_height)

        threshold_grid = QtWidgets.QGridLayout(self.adaptive_threshold_grp)
        threshold_grid.setContentsMargins(8, 8, 8, 8)
        threshold_grid.setHorizontalSpacing(6)
        threshold_grid.setVerticalSpacing(4)

        self.min_blockage_label = QtWidgets.QLabel(self.adaptive_threshold_grp)
        self.min_blockage_label.setObjectName("min_blockage_label")

        self.min_blockage_input = QtWidgets.QLineEdit(self.adaptive_threshold_grp)
        self.min_blockage_input.setObjectName("min_blockage_input")
        self.min_blockage_input.setText("10")
        self.min_blockage_input.setFixedWidth(_settings_input_col_width)
        self.min_blockage_input.setMinimumHeight(26)

        self.min_blockage_unit = QtWidgets.QLabel(self.adaptive_threshold_grp)
        self.min_blockage_unit.setObjectName("min_blockage_unit")

        self.deviation_sigma_label = QtWidgets.QLabel(self.adaptive_threshold_grp)
        self.deviation_sigma_label.setObjectName("deviation_sigma_label")

        self.deviation_sigma_input = QtWidgets.QLineEdit(self.adaptive_threshold_grp)
        self.deviation_sigma_input.setObjectName("deviation_sigma_input")
        self.deviation_sigma_input.setText("2")
        self.deviation_sigma_input.setFixedWidth(_settings_input_col_width)
        self.deviation_sigma_input.setMinimumHeight(26)

        self.deviation_sigma_unit_spacer = QtWidgets.QLabel(self.adaptive_threshold_grp)

        threshold_grid.addWidget(self.min_blockage_label, 0, 0)
        threshold_grid.addWidget(self.min_blockage_input, 0, 1)
        threshold_grid.addWidget(self.min_blockage_unit, 0, 2)
        threshold_grid.addWidget(self.deviation_sigma_label, 1, 0)
        threshold_grid.addWidget(self.deviation_sigma_input, 1, 1)
        threshold_grid.addWidget(self.deviation_sigma_unit_spacer, 1, 2)
        threshold_grid.setColumnMinimumWidth(0, _settings_label_col_width)
        threshold_grid.setColumnMinimumWidth(1, _settings_input_col_width)

        # ─── Plot axes / limits (Data Viewer, Baseline, scatter) ─────────────────
        self.plot_limits_grp = QtWidgets.QGroupBox(self.centralwidget)
        self.plot_limits_grp.setObjectName("plot_limits_grp")
        self.plot_limits_grp.setMinimumWidth(210)
        self.plot_limits_grp.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )
        self.plot_limits_grp.setFixedHeight(_plot_limits_height)

        plot_lim_grid = QtWidgets.QGridLayout(self.plot_limits_grp)
        plot_lim_grid.setContentsMargins(6, 2, 6, 2)
        plot_lim_grid.setHorizontalSpacing(4)
        plot_lim_grid.setVerticalSpacing(1)

        self.plot_limits_viewer_header = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_limits_viewer_header.setObjectName("plot_limits_viewer_header")

        self.plot_shared_y_min_label = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_shared_y_min_label.setObjectName("plot_shared_y_min_label")
        self.plot_shared_y_min_input = QtWidgets.QLineEdit(self.plot_limits_grp)
        self.plot_shared_y_min_input.setObjectName("plot_shared_y_min_input")
        self.plot_shared_y_min_input.setText("-0.5")
        self.plot_shared_y_min_input.setMaximumWidth(50)
        self.plot_shared_y_min_input.setMinimumHeight(26)

        self.plot_shared_y_max_label = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_shared_y_max_label.setObjectName("plot_shared_y_max_label")
        self.plot_shared_y_max_input = QtWidgets.QLineEdit(self.plot_limits_grp)
        self.plot_shared_y_max_input.setObjectName("plot_shared_y_max_input")
        self.plot_shared_y_max_input.setText("20")
        self.plot_shared_y_max_input.setMaximumWidth(50)
        self.plot_shared_y_max_input.setMinimumHeight(26)

        self.plot_limits_scatter_header = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_limits_scatter_header.setObjectName("plot_limits_scatter_header")

        self.plot_scatter_x_min_label = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_scatter_x_min_label.setObjectName("plot_scatter_x_min_label")
        self.plot_scatter_x_min_input = QtWidgets.QLineEdit(self.plot_limits_grp)
        self.plot_scatter_x_min_input.setObjectName("plot_scatter_x_min_input")
        self.plot_scatter_x_min_input.setText("-6")
        self.plot_scatter_x_min_input.setMaximumWidth(50)
        self.plot_scatter_x_min_input.setMinimumHeight(26)

        self.plot_scatter_x_max_label = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_scatter_x_max_label.setObjectName("plot_scatter_x_max_label")
        self.plot_scatter_x_max_input = QtWidgets.QLineEdit(self.plot_limits_grp)
        self.plot_scatter_x_max_input.setObjectName("plot_scatter_x_max_input")
        self.plot_scatter_x_max_input.setText("-2")
        self.plot_scatter_x_max_input.setMaximumWidth(50)
        self.plot_scatter_x_max_input.setMinimumHeight(26)

        self.plot_scatter_y_min_label = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_scatter_y_min_label.setObjectName("plot_scatter_y_min_label")
        self.plot_scatter_y_min_input = QtWidgets.QLineEdit(self.plot_limits_grp)
        self.plot_scatter_y_min_input.setObjectName("plot_scatter_y_min_input")
        self.plot_scatter_y_min_input.setText("0")
        self.plot_scatter_y_min_input.setMaximumWidth(50)
        self.plot_scatter_y_min_input.setMinimumHeight(26)

        self.plot_scatter_y_max_label = QtWidgets.QLabel(self.plot_limits_grp)
        self.plot_scatter_y_max_label.setObjectName("plot_scatter_y_max_label")
        self.plot_scatter_y_max_input = QtWidgets.QLineEdit(self.plot_limits_grp)
        self.plot_scatter_y_max_input.setObjectName("plot_scatter_y_max_input")
        self.plot_scatter_y_max_input.setText("6.5")
        self.plot_scatter_y_max_input.setMaximumWidth(50)
        self.plot_scatter_y_max_input.setMinimumHeight(26)

        plot_lim_grid.addWidget(
            self.plot_limits_viewer_header, 0, 0, 1, 2, alignment=QtCore.Qt.AlignTop
        )
        plot_lim_grid.addWidget(
            self.plot_limits_scatter_header, 0, 2, 1, 4, alignment=QtCore.Qt.AlignTop
        )
        plot_lim_grid.addWidget(self.plot_shared_y_min_label, 1, 0, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_shared_y_min_input, 1, 1, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_x_min_label, 1, 2, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_x_min_input, 1, 3, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_x_max_label, 1, 4, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_x_max_input, 1, 5, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_shared_y_max_label, 2, 0, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_shared_y_max_input, 2, 1, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_y_min_label, 2, 2, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_y_min_input, 2, 3, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_y_max_label, 2, 4, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.addWidget(self.plot_scatter_y_max_input, 2, 5, alignment=QtCore.Qt.AlignTop)
        plot_lim_grid.setRowStretch(3, 1)

        self.event_options_grp = QtWidgets.QGroupBox(self.centralwidget)
        self.event_options_grp.setObjectName("event_options_grp")
        self.event_options_grp.setFixedHeight(_event_options_height)
        self.event_options_grp.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

        event_options_layout = QtWidgets.QVBoxLayout(self.event_options_grp)
        event_options_layout.setContentsMargins(8, 8, 8, 8)
        event_options_layout.setSpacing(0)

        self.save_events_pkl_checkbox = QtWidgets.QCheckBox(self.event_options_grp)
        self.save_events_pkl_checkbox.setObjectName("save_events_pkl_checkbox")

        event_options_layout.addWidget(self.save_events_pkl_checkbox)

        self.plot_column_layout = QtWidgets.QVBoxLayout()
        self.plot_column_layout.setSpacing(_plot_column_spacing)
        self.plot_column_layout.addWidget(self.plot_limits_grp, 0)
        self.plot_column_layout.addWidget(self.event_options_grp, 0)

        self.processing_controls_layout = QtWidgets.QVBoxLayout()
        self.processing_controls_layout.setSpacing(_settings_panel_spacing)
        self.processing_controls_layout.addWidget(self.data_processing_grp, 0)
        self.processing_controls_layout.addWidget(self.adaptive_threshold_grp, 0)

        self.controls_layout.addLayout(self.load_block_layout, 0)
        self.controls_layout.addLayout(self.processing_controls_layout, 0)
        self.controls_layout.addLayout(self.plot_column_layout, 1)
        self.controls_layout.setAlignment(self.plot_column_layout, QtCore.Qt.AlignBottom)
        self.controls_layout.addStretch(0)

        self.left_layout.addLayout(self.controls_layout)

        # ─── Tabs ──────────────────────────────
        self.panel_widget = QtWidgets.QTabWidget(self.centralwidget)
        self.panel_widget.setObjectName("panel_widget")

        self.data_viewer_tab = DataViewerTab()
        self.panel_widget.addTab(self.data_viewer_tab, "Data Viewer")

        self.baseline_check_tab = BaselineCheckTab()
        self.panel_widget.addTab(self.baseline_check_tab, "Baseline Check")

        self.noise_analysis_tab = NoiseAnalysisTab()
        self.panel_widget.addTab(self.noise_analysis_tab, "Noise Analysis")

        self.event_detection_tab = EventDetectionTab()
        self.panel_widget.addTab(self.event_detection_tab, "Event Detection")

        self.event_analysis_tab = EventAnalysisTab()
        self.panel_widget.addTab(self.event_analysis_tab, "Event Analysis")

        self.left_layout.addWidget(self.panel_widget, 1)

        # ─── Console ──────────────────────────────
        self.console = QtWidgets.QTextEdit(self.centralwidget)
        self.console.setReadOnly(True)
        self.console.setObjectName("console")
        self.console.setMinimumHeight(90)
        self.console.setMaximumHeight(100)

        self.left_layout.addWidget(self.console, 0)

        self.left_layout.setStretch(0, 0)
        self.left_layout.setStretch(1, 1)
        self.left_layout.setStretch(2, 0)

        # ------------------------------------------------------------
        # Right side
        # ------------------------------------------------------------

        # Date and time label (now part of grid)
        self.datetime_label = QtWidgets.QLabel(self.centralwidget)
        self.datetime_label.setAlignment(QtCore.Qt.AlignCenter)
        self.datetime_label.setMinimumHeight(30)
        self.datetime_label.setMaximumWidth(165)
        self.datetime_label.setStyleSheet("font-size: 10pt;")

        # Buttons
        self.help_button = QtWidgets.QPushButton(self.centralwidget)
        self.help_button.setObjectName("help_button")
        self.help_button.setMinimumHeight(30)
        self.help_button.setMaximumWidth(165)

        self.plot_all_button = QtWidgets.QPushButton(self.centralwidget)
        self.plot_all_button.setObjectName("plot_all_button")
        self.plot_all_button.setMinimumHeight(30)
        self.plot_all_button.setMaximumWidth(165)

        self.threshold_button = QtWidgets.QPushButton(self.centralwidget)
        self.threshold_button.setObjectName("threshold_button")
        self.threshold_button.setMinimumHeight(30)
        self.threshold_button.setMaximumWidth(165)

        self.find_events = QtWidgets.QPushButton(self.centralwidget)
        self.find_events.setObjectName("find_events")
        self.find_events.setMinimumHeight(30)
        self.find_events.setMaximumWidth(165)

        self.secondary_action_button = QtWidgets.QPushButton(self.centralwidget)
        self.secondary_action_button.setObjectName("secondary_action_button")
        self.secondary_action_button.setMinimumHeight(30)
        self.secondary_action_button.setMaximumWidth(165)
        self.resample_button = self.secondary_action_button

        self.batch_process_button = QtWidgets.QPushButton(self.centralwidget)
        self.batch_process_button.setObjectName("batch_process_button")
        self.batch_process_button.setMinimumHeight(30)
        self.batch_process_button.setMaximumWidth(165)

        self.size_calc = QtWidgets.QPushButton(self.centralwidget)
        self.size_calc.setObjectName("size_calc")
        self.size_calc.setMinimumHeight(30)
        self.size_calc.setMaximumWidth(165)

        # Grid layout (2 columns × 3 rows)
        self.right_button_grid = QtWidgets.QGridLayout()
        self.right_button_grid.setHorizontalSpacing(8)
        self.right_button_grid.setVerticalSpacing(12)

        # Row 0
        self.right_button_grid.addWidget(self.help_button, 0, 0)
        self.right_button_grid.addWidget(self.datetime_label, 0, 1)

        # Row 1
        self.right_button_grid.addWidget(self.plot_all_button, 1, 0)
        self.right_button_grid.addWidget(self.size_calc, 1, 1)

        # Row 2
        self.right_button_grid.addWidget(self.threshold_button, 2, 0)
        self.right_button_grid.addWidget(self.find_events, 2, 1)

        # Row 3
        self.right_button_grid.addWidget(self.secondary_action_button, 3, 0)
        self.right_button_grid.addWidget(self.batch_process_button, 3, 1)

        # Add to right layout
        self.right_layout.addLayout(self.right_button_grid)

        # ─── File lists area ──────────────────────────────
        self.file_lists_container = QtWidgets.QWidget(self.centralwidget)
        self.file_lists_layout = QtWidgets.QGridLayout(self.file_lists_container)
        self.file_lists_layout.setContentsMargins(0, 0, 0, 0)
        self.file_lists_layout.setHorizontalSpacing(8)
        self.file_lists_layout.setVerticalSpacing(6)

        self.active_data_label = QtWidgets.QLabel("Active Data")
        self.active_data_label.setAlignment(QtCore.Qt.AlignCenter)
        self.active_data_label.setStyleSheet("font-size: 11pt; font-weight: bold;")

        self.inactive_data_label = QtWidgets.QLabel("Inactive Data")
        self.inactive_data_label.setAlignment(QtCore.Qt.AlignCenter)
        self.inactive_data_label.setStyleSheet("font-size: 11pt; font-weight: bold;")

        self.active_file_list = QtWidgets.QListWidget(self.centralwidget)
        self.active_file_list.setObjectName("active_file_list")
        self.active_file_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.active_file_list.setMinimumWidth(120)
        self.active_file_list.setMaximumWidth(135)
        self.active_file_list.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Expanding,
        )

        self.inactive_file_list = QtWidgets.QListWidget(self.centralwidget)
        self.inactive_file_list.setObjectName("inactive_file_list")
        self.inactive_file_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.inactive_file_list.setMinimumWidth(120)
        self.inactive_file_list.setMaximumWidth(135)
        self.inactive_file_list.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Expanding,
        )

        self.arrow_button_widget = QtWidgets.QWidget(self.centralwidget)
        self.arrow_button_layout = QtWidgets.QVBoxLayout(self.arrow_button_widget)
        self.arrow_button_layout.setContentsMargins(0, 0, 0, 0)
        self.arrow_button_layout.setSpacing(8)
        self.arrow_button_layout.addStretch()

        self.move_inactive_button = QtWidgets.QPushButton(self.centralwidget)
        self.move_inactive_button.setObjectName("move_inactive_button")
        self.move_inactive_button.setMinimumSize(44, 32)
        self.move_inactive_button.setMaximumWidth(44)

        self.move_active_button = QtWidgets.QPushButton(self.centralwidget)
        self.move_active_button.setObjectName("move_active_button")
        self.move_active_button.setMinimumSize(44, 32)
        self.move_active_button.setMaximumWidth(44)

        self.arrow_button_layout.addWidget(self.move_inactive_button)
        self.arrow_button_layout.addWidget(self.move_active_button)
        self.arrow_button_layout.addStretch()

        self.file_lists_layout.addWidget(self.active_data_label, 0, 0)
        self.file_lists_layout.addWidget(QtWidgets.QLabel(""), 0, 1)
        self.file_lists_layout.addWidget(self.inactive_data_label, 0, 2)

        self.file_lists_layout.addWidget(self.active_file_list, 1, 0)
        self.file_lists_layout.addWidget(self.arrow_button_widget, 1, 1)
        self.file_lists_layout.addWidget(self.inactive_file_list, 1, 2)

        self.file_lists_layout.setColumnStretch(0, 0)
        self.file_lists_layout.setColumnStretch(1, 0)
        self.file_lists_layout.setColumnStretch(2, 0)
        self.file_lists_layout.setRowStretch(1, 1)
        self.file_lists_layout.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignHCenter)
        self.file_lists_container.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Expanding,
        )

        self.right_layout.addWidget(self.file_lists_container, 1)

        # ─── Progress Bar ──────────────────────────────
        self.progress_grp = QtWidgets.QGroupBox(self.centralwidget)
        self.progress_grp.setObjectName("progress_grp")
        self.progress_grp.setFixedHeight(86)
        self.progress_grp.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred,
            QtWidgets.QSizePolicy.Fixed,
        )

        progress_outer_layout = QtWidgets.QVBoxLayout(self.progress_grp)
        progress_outer_layout.setContentsMargins(8, 8, 8, 8)
        progress_outer_layout.setSpacing(6)

        progress_top_row = QtWidgets.QHBoxLayout()
        progress_top_row.setSpacing(8)

        self.progress_label = QtWidgets.QLabel("0 %")
        self.progress_label.setAlignment(
            QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter
        )
        self.progress_label.setWordWrap(False)
        self.progress_label.setFixedHeight(22)
        self.progress_label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )
        self.progress_label.setStyleSheet("font-size: 11px; font-weight: bold;")

        self.cancel_button = QtWidgets.QPushButton(self.progress_grp)
        self.cancel_button.setObjectName("cancel_button")
        self.cancel_button.setMinimumHeight(28)
        self.cancel_button.setMaximumWidth(100)
        self.cancel_button.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed,
        )

        progress_top_row.addWidget(self.progress_label, 1)
        progress_top_row.addWidget(self.cancel_button, 0)

        self.progressBar = QtWidgets.QProgressBar()
        self.progressBar.setTextVisible(False)
        self.progressBar.setFixedHeight(20)
        self.progressBar.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed,
        )

        progress_outer_layout.addLayout(progress_top_row)
        progress_outer_layout.addWidget(self.progressBar)

        self.right_layout.addWidget(self.progress_grp)

        self.right_layout.setStretch(0, 0)
        self.right_layout.setStretch(1, 1)
        self.right_layout.setStretch(2, 0)

        # Final split proportions
        self.right_layout.setAlignment(QtCore.Qt.AlignTop)
        self.top_layout.addLayout(self.left_layout, 1)
        self.top_layout.addLayout(self.right_layout, 0)

        self.main_layout.addLayout(self.top_layout)

        MainWindow.setCentralWidget(self.centralwidget)

        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 1520, 26))
        self.menubar.setObjectName("menubar")
        MainWindow.setMenuBar(self.menubar)

        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.update_datetime()
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_datetime)
        self.timer.start(1000)

        self.retranslateUi(MainWindow)
        self.panel_widget.setCurrentIndex(0)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        """Apply all user-visible strings via ``QCoreApplication.translate``."""
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "PyNAppl"))
        self.find_events.setText(_translate("MainWindow", "Find Events"))
        self.resample_button.setText(_translate("MainWindow", "Resample"))
        self.batch_process_button.setText(_translate("MainWindow", "Batch Process"))
        self.size_calc.setText(_translate("MainWindow", "Pore Size Calc."))
        self.load_files_button.setText(_translate("MainWindow", "Load Data"))
        self.move_inactive_button.setText(_translate("MainWindow", "→"))
        self.move_active_button.setText(_translate("MainWindow", "←"))
        self.metadata_grp.setTitle(_translate("MainWindow", "Metadata"))
        self.loaded_files_label.setText(_translate("MainWindow", "Loaded files: -"))

        self.panel_widget.setTabText(
            self.panel_widget.indexOf(self.data_viewer_tab),
            _translate("MainWindow", "Data Viewer")
        )
        self.panel_widget.setTabText(
            self.panel_widget.indexOf(self.baseline_check_tab),
            _translate("MainWindow", "Baseline Check")
        )
        self.panel_widget.setTabText(
            self.panel_widget.indexOf(self.event_detection_tab),
            _translate("MainWindow", "Event Detection")
        )
        self.panel_widget.setTabText(
            self.panel_widget.indexOf(self.event_analysis_tab),
            _translate("MainWindow", "Event Analysis")
        )
        self.panel_widget.setTabText(
            self.panel_widget.indexOf(self.noise_analysis_tab),
            _translate("MainWindow", "Noise Analysis")
        )

        self.plot_limits_grp.setTitle(_translate("MainWindow", "Plot axes"))
        self.plot_limits_viewer_header.setText(
            _translate("MainWindow", "Data Viewer / Baseline")
        )
        self.plot_shared_y_min_label.setText(_translate("MainWindow", "Y min"))
        self.plot_shared_y_max_label.setText(_translate("MainWindow", "Y max"))
        self.plot_limits_scatter_header.setText(
            _translate("MainWindow", "Event scatter")
        )
        self.plot_scatter_x_min_label.setText(_translate("MainWindow", "X min"))
        self.plot_scatter_x_max_label.setText(_translate("MainWindow", "X max"))
        self.plot_scatter_y_min_label.setText(_translate("MainWindow", "Y min"))
        self.plot_scatter_y_max_label.setText(_translate("MainWindow", "Y max"))

        self.event_options_grp.setTitle(_translate("MainWindow", "Events"))
        self.save_events_pkl_checkbox.setText(
            _translate("MainWindow", "save events in .pkl")
        )

        self.data_processing_grp.setTitle(_translate("MainWindow", "Data Processing"))
        self.decimationFactor_label.setText(_translate("MainWindow", "decimationFactor:"))
        self.f_pass_kHz_label.setText(_translate("MainWindow", "f_pass_kHz:"))
        self.f_pass_kHz_unit.setText(_translate("MainWindow", "kHz"))

        self.adaptive_threshold_grp.setTitle(_translate("MainWindow", "adaptive Threshold"))
        self.min_blockage_label.setText(_translate("MainWindow", "min_blockage:"))
        self.deviation_sigma_label.setText(_translate("MainWindow", "deviation_sigma"))
        self.min_blockage_unit.setText(_translate("MainWindow", "%"))

        self.progress_grp.setTitle(_translate("MainWindow", "Progress"))
        self.cancel_button.setText(_translate("MainWindow", "Cancel"))
        self.help_button.setText(_translate("MainWindow", "Help"))
        self.threshold_button.setText(_translate("MainWindow", "Show Threshold"))
        self.plot_all_button.setText(_translate("MainWindow", "Advanced settings"))

    # ----------------------------- simple GUI functions ---------------------------------------------------------

    # Refresh the footer clock label once per second.
    def update_datetime(self):
        current = QtCore.QDateTime.currentDateTime()
        self.datetime_label.setText(current.toString("dd.MM.yyyy\nHH:mm:ss"))

    # Populate the active/inactive QListWidgets from controller-provided sets.
    def update_file_lists(self, active_files, inactive_files):
        self.active_file_list.clear()
        self.inactive_file_list.clear()

        self.active_file_list.addItems(sorted(active_files))
        self.inactive_file_list.addItems(sorted(inactive_files))