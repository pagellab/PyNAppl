__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


from PyQt5 import QtCore, QtWidgets


class AdvancedSettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, initial_values=None, defaults=None):
        super().__init__(parent)
        self.setWindowTitle("Advanced settings")
        self.resize(760, 620)
        font = self.font()
        font.setPointSize(11)
        self.setFont(font)

        self._defaults = defaults or {}
        self._fields = {}
        self._tooltips = {
            "decimationFactor": "Resampling factor. Higher values reduce sample count more strongly.",
            "f_pass_kHz": "Low-pass cutoff used during resampling in kHz.",
            "n_pad": "Padding window multiplier for edge handling during resampling.",
            "min_blockage_percent": "Minimum blockage depth in percent for event candidates.",
            "deviation_sigma": "Sigma threshold for adaptive event deviation detection.",
            "negative_threshold": "QC threshold for negative spikes.",
            "mean_threshold": "QC threshold for allowed mean drift per file.",
            "std_threshold": "QC threshold for allowed standard deviation increase.",
            "min_spacing": "Minimum spacing between neighboring events.",
            "min_duration": "Minimum allowed event duration.",
            "max_duration": "Maximum allowed event duration.",
            "baseline_min": "Minimum baseline level required around an event.",
            "SSA_Method": "Enable SSA-based event refinement filter.",
            "SSA_limit": "Sensitivity/limit used by SSA refinement.",
            "save_event_steps": "Save a zoomed PNG/SVG figure per event for each detection step (find_edges, refine, SSA).",
            "event_end_first_above": "find_edges: define the event end as the first sample above the threshold instead of the last sample below it.",
            "refine_edges_above_threshold": "refine_edges: force the refined start/end onto the baseline side of the threshold (skips intermediate steps of multi-level events).",
            "ssa_edge_method": "Trend used for SSA-step border snapping: 'ssa' (original), 'tvd' (edge-preserving total-variation), or 'cusum' (change-point step fit).",
            "ssa_edge_strength": "Sensitivity of the tvd/cusum edge filter as a multiple of the baseline noise sigma (higher = smoother, fewer steps).",
            "scatter_threshold_percent": "Relative derivative threshold for scatter point extraction.",
            "scatter_max_points_per_event": "Maximum number of scatter points kept per event.",
            "scatter_ignore_edge_points": "Ignore this many edge samples when extracting scatter points.",
            "scatter_ddy_thresh": "Second-derivative threshold for scatter point filtering.",
            "scatter_alpha": "Point transparency of the event scatter plot.",
            "scatter_binwidth_x": "Histogram bin width on scatter X axis.",
            "scatter_binwidth_y": "Histogram bin width on scatter Y axis.",
            "kde_max_centers": "Maximum KDE centers from separate 95% density islands.",
            "kde_secondary_class_enabled": "Add a KDE center from a separate KDE on points inside the minority ROI only.",
            "kde_secondary_blockage_min": "Lower blockage depth [nA] for the minority-class ROI.",
            "kde_secondary_blockage_max": "Upper blockage depth [nA] for the minority-class ROI.",
            "kde_secondary_duration_us_min": "Lower event duration [µs] for the minority-class ROI.",
            "kde_secondary_duration_us_max": "Upper event duration [µs] for the minority-class ROI.",
            "kde_secondary_min_points": "Minimum scatter points in the ROI before the local minority KDE is evaluated.",
            "baseline_raw_target_columns": "Target horizontal resolution for raw overlay downsampling.",
            "noise_chunk_duration_s": "Chunk duration in seconds for noise PtP/RMS averaging.",
            "plot_shared_y_min": "Lower Y-limit for Data Viewer and Baseline plots.",
            "plot_shared_y_max": "Upper Y-limit for Data Viewer and Baseline plots.",
            "plot_scatter_x_min": "Lower X-limit for event scatter plot.",
            "plot_scatter_x_max": "Upper X-limit for event scatter plot.",
            "plot_scatter_y_min": "Lower Y-limit for event scatter plot.",
            "plot_scatter_y_max": "Upper Y-limit for event scatter plot.",
        }

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll_content = QtWidgets.QWidget()
        self.form_layout = QtWidgets.QHBoxLayout(scroll_content)
        self.form_layout.setContentsMargins(6, 6, 6, 6)
        self.form_layout.setSpacing(12)
        self.left_col_layout = QtWidgets.QVBoxLayout()
        self.left_col_layout.setSpacing(10)
        self.right_col_layout = QtWidgets.QVBoxLayout()
        self.right_col_layout.setSpacing(10)

        self._build_group(
            "Data processing",
            [
                ("decimationFactor", "Decimation factor", "int"),
                ("f_pass_kHz", "f_pass_kHz", "float"),
                ("n_pad", "n_pad", "int"),
            ],
            column="left",
        )
        self._build_group(
            "Adaptive threshold",
            [
                ("min_blockage_percent", "min_blockage (%)", "float"),
                ("deviation_sigma", "deviation_sigma", "float"),
            ],
            column="left",
        )
        self._build_group(
            "Baseline QC",
            [
                ("negative_threshold", "negative_threshold", "float"),
                ("mean_threshold", "mean_threshold", "float"),
                ("std_threshold", "std_threshold", "float"),
            ],
            column="left",
        )
        self._build_group(
            "Event detection",
            [
                ("min_duration", "Min. event duration", "float"),
                ("max_duration", "Max. event duration", "float"),
                ("min_spacing", "Min. event spacing", "float"),
                ("baseline_min", "Baseline deviation", "float"),
                ("SSA_Method", "SSA Method", "bool"),
                ("SSA_limit", "SSA threshold", "float"),
                ("event_end_first_above", "End = first pt > thr.", "bool"),
                ("refine_edges_above_threshold", "Refine edges >= thr.", "bool"),
                ("ssa_edge_method", "SSA edge method", "choice", ["ssa", "tvd", "cusum"]),
                ("ssa_edge_strength", "Edge filter strength", "float"),
                ("save_event_steps", "Save event steps", "bool"),
            ],
            column="left",
        )
        self._build_group(
            "Scatter plot",
            [
                ("scatter_max_points_per_event", "Max. points per event", "int"),
                ("scatter_ignore_edge_points", "Edge points ignored", "int"),
                ("scatter_threshold_percent", "Threshold percent", "float"),
                ("scatter_alpha", "Point transparency", "float"),
                ("scatter_binwidth_x", "Hist. binwidth_x", "float"),
                ("scatter_binwidth_y", "Hist. binwidth_y", "float"),
            ],
            column="right",
        )
        self._build_group(
            "KDE centers",
            [
                ("kde_max_centers", "Max. primary centers", "int"),
                ("kde_secondary_class_enabled", "Minor-class ROI center", "bool"),
                ("kde_secondary_blockage_min", "ROI blockage min [nA]", "float"),
                ("kde_secondary_blockage_max", "ROI blockage max [nA]", "float"),
                ("kde_secondary_duration_us_min", "ROI duration min [µs]", "float"),
                ("kde_secondary_duration_us_max", "ROI duration max [µs]", "float"),
                ("kde_secondary_min_points", "ROI min. points", "int"),
            ],
            column="right",
        )
        self.left_col_layout.addStretch(1)
        self.right_col_layout.addStretch(1)
        self.form_layout.addLayout(self.left_col_layout, 1)
        self.form_layout.addLayout(self.right_col_layout, 1)

        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)

        button_row = QtWidgets.QHBoxLayout()
        self.reset_button = QtWidgets.QPushButton("Reset to defaults")
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.apply_button = QtWidgets.QPushButton("Apply")
        self.apply_button.setDefault(True)
        button_row.addWidget(self.reset_button)
        button_row.addStretch(1)
        button_row.addWidget(self.cancel_button)
        button_row.addWidget(self.apply_button)
        main_layout.addLayout(button_row)

        self.reset_button.clicked.connect(self._reset_to_defaults)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self._accept_if_valid)

        self._set_values(initial_values or self._defaults)

    def _build_group(self, title, items, column="left"):
        group = QtWidgets.QGroupBox(title, self)
        form = QtWidgets.QFormLayout(group)
        form.setContentsMargins(8, 8, 8, 8)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)

        for item in items:
            key, label, field_type = item[0], item[1], item[2]
            choices = item[3] if len(item) > 3 else None
            if field_type == "bool":
                widget = QtWidgets.QCheckBox(group)
            elif field_type == "choice":
                widget = QtWidgets.QComboBox(group)
                widget.addItems([str(c) for c in (choices or [])])
                widget.setMinimumHeight(26)
            else:
                widget = QtWidgets.QLineEdit(group)
                widget.setMinimumHeight(26)
                widget.setMaximumWidth(110)
            tip = self._tooltips.get(key, "")
            if tip:
                widget.setToolTip(tip)
            label_widget = QtWidgets.QLabel(label)
            if tip:
                label_widget.setToolTip(tip)
            self._fields[key] = (widget, field_type)
            form.addRow(label_widget, widget)

        if column == "right":
            self.right_col_layout.addWidget(group)
        else:
            self.left_col_layout.addWidget(group)

    def _set_values(self, values):
        for key, (widget, field_type) in self._fields.items():
            if key not in values:
                continue
            value = values[key]
            if field_type == "bool":
                widget.setChecked(bool(value))
            elif field_type == "choice":
                idx = widget.findText(str(value))
                widget.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                widget.setText(str(value))

    def _reset_to_defaults(self):
        self._set_values(self._defaults)

    def _accept_if_valid(self):
        data = self.get_values()
        if data is None:
            return
        self._parsed_values = data
        self.accept()

    def get_values(self):
        parsed = {}
        for key, (widget, field_type) in self._fields.items():
            try:
                if field_type == "bool":
                    parsed[key] = widget.isChecked()
                elif field_type == "choice":
                    parsed[key] = widget.currentText()
                elif field_type == "int":
                    parsed[key] = int(widget.text().strip())
                elif field_type == "float":
                    parsed[key] = float(widget.text().strip())
                else:
                    parsed[key] = widget.text().strip()
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid value",
                    f"Invalid value for '{key}'. Please enter a valid {field_type}.",
                )
                return None

        if parsed["scatter_max_points_per_event"] < 1:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid value",
                "scatter_max_points_per_event must be >= 1.",
            )
            return None
        if parsed["scatter_ignore_edge_points"] < 0:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid value",
                "scatter_ignore_edge_points must be >= 0.",
            )
            return None
        if parsed["kde_max_centers"] < 1:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid value",
                "kde_max_centers must be >= 1.",
            )
            return None
        if parsed["kde_secondary_min_points"] < 1:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid value",
                "kde_secondary_min_points must be >= 1.",
            )
            return None
        return parsed

