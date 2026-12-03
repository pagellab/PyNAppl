from __future__ import annotations

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


# PoreSizeCalc.py
#
# Source
# ------
# This implementation follows the pore-dimension extraction method described in:
#
# Charron, M.; Roelen, Z.; Wadhwa, D.; Tabard-Cossa, V.
# Improved Conductance Blockage Modeling of Cylindrical Nanopores, from 2D to Thick Membranes
# Nano Letters 2024, 24, 10527-10533
# DOI: 10.1021/acs.nanolett.4c02538
#
# In particular, the pore extraction solver is based on Supporting Information, Section S7:
# "Extracting Pore Dimensions from Open and Blocked Conductance Values"
#
# Notes
# -----
# - Known-length mode uses the analytical solution.
# - Unknown-length mode follows the SI S7 root-based extraction method.
# - Multiple physical roots are handled explicitly.
# - Legacy fallback is retained as a last-resort option.

import math
from typing import List, Optional, Tuple

import numpy as np
from PyQt5 import QtCore, QtWidgets
from scipy.optimize import brentq
from scipy.special import ellipk


class NumericLineEdit(QtWidgets.QLineEdit):
    """
    QLineEdit that automatically converts comma to dot.
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.textEdited.connect(self._replace_comma_with_dot)

    def _replace_comma_with_dot(self, text: str):
        if "," not in text:
            return

        cursor_pos = self.cursorPosition()
        new_text = text.replace(",", ".")
        self.blockSignals(True)
        self.setText(new_text)
        self.blockSignals(False)
        self.setCursorPosition(cursor_pos)


class PoreSizeDialog(QtWidgets.QDialog):
    """
    Compact pore size calculator dialog.
    """

    def __init__(
        self,
        parent=None,
        suggested_voltage_mv: Optional[float] = None,
        suggested_open_current_na: Optional[float] = None,
        suggested_open_conductance_ns: Optional[float] = None,
    ):
        super().__init__(parent)

        self.setWindowTitle("Pore Size Calculation")
        self.resize(620, 340)

        font = self.font()
        font.setPointSize(10)
        self.setFont(font)

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(6)

        # ------------------------------------------------------------
        # Top option row
        # ------------------------------------------------------------
        options_layout = QtWidgets.QHBoxLayout()
        options_layout.setSpacing(12)

        self.known_length_checkbox = QtWidgets.QCheckBox("Known pore length")
        self.known_length_checkbox.toggled.connect(self.update_input_state)

        self.use_legacy_fallback_checkbox = QtWidgets.QCheckBox("Use legacy fallback")
        self.use_legacy_fallback_checkbox.setChecked(True)

        options_layout.addWidget(self.known_length_checkbox)
        options_layout.addWidget(self.use_legacy_fallback_checkbox)
        options_layout.addStretch()

        main_layout.addLayout(options_layout)

        # ------------------------------------------------------------
        # Main content layout
        # ------------------------------------------------------------
        content_layout = QtWidgets.QGridLayout()
        content_layout.setSpacing(8)
        content_layout.setColumnStretch(0, 1)
        content_layout.setColumnStretch(1, 1)
        content_layout.setRowStretch(0, 1)
        content_layout.setRowStretch(1, 1)
        main_layout.addLayout(content_layout)

        # ------------------------------------------------------------
        # Geometry and Electrolyte
        # ------------------------------------------------------------
        geometry_group = QtWidgets.QGroupBox("Geometry and Electrolyte")
        geometry_layout = QtWidgets.QGridLayout(geometry_group)
        geometry_layout.setHorizontalSpacing(6)
        geometry_layout.setVerticalSpacing(4)
        geometry_layout.setColumnStretch(3, 1)

        self.conductivity_label = QtWidgets.QLabel("Conductivity:")
        self.conductivity_input = NumericLineEdit("")
        self.conductivity_unit = QtWidgets.QLabel("S/m")

        self.molecule_label = QtWidgets.QLabel("Mol. Diameter (dsDNA):")
        self.molecule_input = NumericLineEdit("2.2")
        self.molecule_unit = QtWidgets.QLabel("nm")

        self.length_label = QtWidgets.QLabel("Known Length:")
        self.length_input = NumericLineEdit("12")
        self.length_unit = QtWidgets.QLabel("nm")

        self.membrane_label = QtWidgets.QLabel("Membrane:")
        self.membrane_input = NumericLineEdit("12")
        self.membrane_unit = QtWidgets.QLabel("nm")

        self._setup_compact_line_edit(self.conductivity_input)
        self._setup_compact_line_edit(self.molecule_input)
        self._setup_compact_line_edit(self.length_input)
        self._setup_compact_line_edit(self.membrane_input)

        geometry_layout.addWidget(self.conductivity_label, 0, 0)
        geometry_layout.addWidget(self.conductivity_input, 0, 1)
        geometry_layout.addWidget(self.conductivity_unit, 0, 2)

        geometry_layout.addWidget(self.molecule_label, 1, 0)
        geometry_layout.addWidget(self.molecule_input, 1, 1)
        geometry_layout.addWidget(self.molecule_unit, 1, 2)

        geometry_layout.addWidget(self.length_label, 2, 0)
        geometry_layout.addWidget(self.length_input, 2, 1)
        geometry_layout.addWidget(self.length_unit, 2, 2)

        geometry_layout.addWidget(self.membrane_label, 3, 0)
        geometry_layout.addWidget(self.membrane_input, 3, 1)
        geometry_layout.addWidget(self.membrane_unit, 3, 2)

        content_layout.addWidget(geometry_group, 0, 0)

        # ------------------------------------------------------------
        # Open Pore
        # ------------------------------------------------------------
        open_group = QtWidgets.QGroupBox("Open Pore")
        open_layout = QtWidgets.QGridLayout(open_group)
        open_layout.setHorizontalSpacing(6)
        open_layout.setVerticalSpacing(4)
        open_layout.setColumnStretch(3, 1)

        self.open_conductance_label = QtWidgets.QLabel("Conductance:")
        self.open_conductance_input = NumericLineEdit()
        self.open_conductance_unit = QtWidgets.QLabel("nS")

        self.open_current_label = QtWidgets.QLabel("Current:")
        self.open_current_input = NumericLineEdit()
        self.open_current_unit = QtWidgets.QLabel("nA")

        self.voltage_label = QtWidgets.QLabel("Voltage:")
        self.voltage_input = NumericLineEdit()
        self.voltage_unit = QtWidgets.QLabel("mV")

        self.calculate_open_button = QtWidgets.QPushButton("Calc Conductance")
        self.calculate_open_button.clicked.connect(self.calculate_open_conductance)

        self.auto_fill_label = QtWidgets.QLabel("")
        self.auto_fill_label.setStyleSheet("color: gray;")
        self.auto_fill_label.setWordWrap(True)

        self._setup_compact_line_edit(self.open_conductance_input)
        self._setup_compact_line_edit(self.open_current_input)
        self._setup_compact_line_edit(self.voltage_input)
        self._setup_compact_button(self.calculate_open_button, 145)

        open_layout.addWidget(self.open_conductance_label, 0, 0)
        open_layout.addWidget(self.open_conductance_input, 0, 1)
        open_layout.addWidget(self.open_conductance_unit, 0, 2)

        open_layout.addWidget(self.open_current_label, 1, 0)
        open_layout.addWidget(self.open_current_input, 1, 1)
        open_layout.addWidget(self.open_current_unit, 1, 2)

        open_layout.addWidget(self.voltage_label, 2, 0)
        open_layout.addWidget(self.voltage_input, 2, 1)
        open_layout.addWidget(self.voltage_unit, 2, 2)

        open_layout.addWidget(
            self.calculate_open_button,
            3,
            1,
            1,
            2,
            alignment=QtCore.Qt.AlignRight,
        )
        open_layout.addWidget(self.auto_fill_label, 4, 0, 1, 4)

        content_layout.addWidget(open_group, 0, 1)

        # ------------------------------------------------------------
        # Blockage
        # ------------------------------------------------------------
        blockage_group = QtWidgets.QGroupBox("Blockage")
        blockage_layout = QtWidgets.QGridLayout(blockage_group)
        blockage_layout.setHorizontalSpacing(6)
        blockage_layout.setVerticalSpacing(4)
        blockage_layout.setColumnStretch(3, 1)

        self.blockage_label = QtWidgets.QLabel("Blockage:")
        self.blockage_input = NumericLineEdit()
        self.blockage_unit = QtWidgets.QLabel("nS")

        self.blockage_current_label = QtWidgets.QLabel("Current Drop:")
        self.blockage_current_input = NumericLineEdit()
        self.blockage_current_unit = QtWidgets.QLabel("nA")

        self.calculate_blockage_button = QtWidgets.QPushButton("Calc Blockage")
        self.calculate_blockage_button.clicked.connect(self.calculate_blockage_conductance)

        self._setup_compact_line_edit(self.blockage_input)
        self._setup_compact_line_edit(self.blockage_current_input)
        self._setup_compact_button(self.calculate_blockage_button, 145)

        blockage_layout.addWidget(self.blockage_label, 0, 0)
        blockage_layout.addWidget(self.blockage_input, 0, 1)
        blockage_layout.addWidget(self.blockage_unit, 0, 2)

        blockage_layout.addWidget(self.blockage_current_label, 1, 0)
        blockage_layout.addWidget(self.blockage_current_input, 1, 1)
        blockage_layout.addWidget(self.blockage_current_unit, 1, 2)

        blockage_layout.addWidget(
            self.calculate_blockage_button,
            2,
            1,
            1,
            2,
            alignment=QtCore.Qt.AlignRight,
        )

        content_layout.addWidget(blockage_group, 1, 0)

        # ------------------------------------------------------------
        # Results
        # ------------------------------------------------------------
        result_group = QtWidgets.QGroupBox("Results")
        result_layout = QtWidgets.QGridLayout(result_group)
        result_layout.setHorizontalSpacing(8)
        result_layout.setVerticalSpacing(4)
        result_layout.setColumnStretch(4, 1)

        self.result_diameter_label = QtWidgets.QLabel("Diameter:")
        self.result_diameter_value = QtWidgets.QLabel("-")
        self.result_diameter_unit = QtWidgets.QLabel("nm")

        self.result_length_label = QtWidgets.QLabel("Length:")
        self.result_length_value = QtWidgets.QLabel("-")
        self.result_length_unit = QtWidgets.QLabel("nm")

        self.result_quality_label = QtWidgets.QLabel("Quality:")
        self.result_quality_value = QtWidgets.QLabel("-")

        self.result_method_label = QtWidgets.QLabel("Method:")
        self.result_method_value = QtWidgets.QLabel("-")
        self.result_method_value.setStyleSheet("color: #444444;")

        self.result_other_root_label = QtWidgets.QLabel("Other Root:")
        self.result_other_root_value = QtWidgets.QLabel("-")
        self.result_other_root_value.setWordWrap(True)

        result_font = self.font()
        for label in [
            self.result_diameter_label,
            self.result_diameter_value,
            self.result_diameter_unit,
            self.result_length_label,
            self.result_length_value,
            self.result_length_unit,
            self.result_quality_label,
            self.result_quality_value,
            self.result_method_label,
            self.result_method_value,
            self.result_other_root_label,
            self.result_other_root_value,
        ]:
            label.setFont(result_font)

        result_layout.addWidget(self.result_diameter_label, 0, 0)
        result_layout.addWidget(self.result_diameter_value, 0, 1)
        result_layout.addWidget(self.result_diameter_unit, 0, 2)

        result_layout.addWidget(self.result_length_label, 0, 3)
        result_layout.addWidget(self.result_length_value, 0, 4)
        result_layout.addWidget(self.result_length_unit, 0, 5)

        result_layout.addWidget(self.result_quality_label, 1, 0)
        result_layout.addWidget(self.result_quality_value, 1, 1)

        result_layout.addWidget(self.result_method_label, 1, 3)
        result_layout.addWidget(self.result_method_value, 1, 4, 1, 2)

        result_layout.addWidget(self.result_other_root_label, 2, 0)
        result_layout.addWidget(self.result_other_root_value, 2, 1, 1, 5)

        content_layout.addWidget(result_group, 1, 1)

        # ------------------------------------------------------------
        # Calculate button
        # ------------------------------------------------------------
        self.calculate_button = QtWidgets.QPushButton("Calculate Pore Geometry")
        self.calculate_button.clicked.connect(self.calculate_pore_size)
        self._setup_compact_button(self.calculate_button, 180)

        calculate_layout = QtWidgets.QHBoxLayout()
        calculate_layout.addStretch()
        calculate_layout.addWidget(self.calculate_button)
        main_layout.addLayout(calculate_layout)

        # ------------------------------------------------------------
        # Style units
        # ------------------------------------------------------------
        unit_style = "color: #555555;"

        for label in [
            self.conductivity_unit,
            self.molecule_unit,
            self.length_unit,
            self.membrane_unit,
            self.open_conductance_unit,
            self.open_current_unit,
            self.voltage_unit,
            self.blockage_unit,
            self.blockage_current_unit,
            self.result_diameter_unit,
            self.result_length_unit,
        ]:
            label.setStyleSheet(unit_style)

        if suggested_voltage_mv is not None:
            self.voltage_input.setText(f"{suggested_voltage_mv:.3f}")

        if suggested_open_current_na is not None:
            self.open_current_input.setText(f"{suggested_open_current_na:.3f}")

        if suggested_open_conductance_ns is not None:
            self.open_conductance_input.setText(f"{suggested_open_conductance_ns:.6f}")
            self.auto_fill_label.setText(
                "Open pore conductance was auto-filled from loaded data."
            )

        self.update_input_state(False)

    def _setup_compact_line_edit(self, line_edit: QtWidgets.QLineEdit):
        """
        Make input fields compact.
        """
        line_edit.setFixedWidth(70)
        line_edit.setAlignment(QtCore.Qt.AlignRight)
        line_edit.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed,
        )

    def _setup_compact_button(self, button: QtWidgets.QPushButton, width: int = 140):
        """
        Make buttons compact and non-stretching.
        """
        button.setMinimumWidth(width)
        button.setMaximumWidth(width)
        button.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed,
            QtWidgets.QSizePolicy.Fixed,
        )

    # ------------------------------------------------------------
    # GUI helpers
    # ------------------------------------------------------------

    def update_input_state(self, known_length_checked: bool):
        """
        Enable or disable fields depending on whether pore length is known.
        """
        self.blockage_input.setEnabled(not known_length_checked)
        self.blockage_current_input.setEnabled(not known_length_checked)
        self.calculate_blockage_button.setEnabled(not known_length_checked)
        self.molecule_input.setEnabled(not known_length_checked)

        self.length_input.setEnabled(known_length_checked)

        self.result_length_label.setEnabled(not known_length_checked)
        self.result_length_value.setEnabled(not known_length_checked)
        self.result_length_unit.setEnabled(not known_length_checked)

    def calculate_open_conductance(self):
        """
        Calculate open pore conductance from current and voltage.
        """
        try:
            current_na = abs(float(self.open_current_input.text()))
            voltage_mv = abs(float(self.voltage_input.text()))
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter valid numeric values for open pore current and voltage.",
            )
            return

        if voltage_mv <= 0:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Voltage must be greater than zero.",
            )
            return

        g_open_ns = 1000.0 * current_na / voltage_mv
        self.open_conductance_input.setText(f"{g_open_ns:.6f}")

    def calculate_blockage_conductance(self):
        """
        Calculate conductance blockage from current drop and voltage.
        """
        try:
            current_drop_na = abs(float(self.blockage_current_input.text()))
            voltage_mv = abs(float(self.voltage_input.text()))
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter valid numeric values for blockage current drop and voltage.",
            )
            return

        if voltage_mv <= 0:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Voltage must be greater than zero.",
            )
            return

        delta_g_ns = 1000.0 * current_drop_na / voltage_mv
        self.blockage_input.setText(f"{delta_g_ns:.6f}")

    # ------------------------------------------------------------
    # Main calculation
    # ------------------------------------------------------------

    def calculate_pore_size(self):
        """
        Read GUI inputs and calculate pore geometry.
        """
        self.result_other_root_value.setText("-")
        self.result_method_value.setText("-")
        self.result_quality_value.setText("-")
        self.result_diameter_value.setText("-")
        self.result_length_value.setText("-")

        try:
            sigma = float(self.conductivity_input.text())
            g_open_ns = float(self.open_conductance_input.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter valid numeric values for conductivity and open pore conductance.",
            )
            return

        if sigma <= 0 or g_open_ns <= 0:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Conductivity and open pore conductance must be positive.",
            )
            return

        try:
            if self.known_length_checkbox.isChecked():
                known_length_nm = float(self.length_input.text())
                if known_length_nm <= 0:
                    raise ValueError

                pore_diameter_nm = solve_diameter_known_length(
                    sigma_s_per_m=sigma,
                    g_open_ns=g_open_ns,
                    pore_length_nm=known_length_nm,
                )

                self.result_diameter_value.setText(f"{pore_diameter_nm:.2f}")
                self.result_length_value.setText("-")
                self.result_quality_value.setText("Exact")
                self.result_method_value.setText("New model\n(Charron et al.)")

            else:
                delta_g_ns = float(self.blockage_input.text())
                molecule_diameter_nm = float(self.molecule_input.text() or "2.2")

                if delta_g_ns <= 0 or molecule_diameter_nm <= 0:
                    raise ValueError

                membrane_thickness_nm = None
                membrane_text = self.membrane_input.text().strip()
                if membrane_text:
                    membrane_thickness_nm = float(membrane_text)
                    if membrane_thickness_nm <= 0:
                        raise ValueError

                try:
                    result = solve_diameter_and_length_full_model(
                        sigma_s_per_m=sigma,
                        g_open_ns=g_open_ns,
                        delta_g_ns=delta_g_ns,
                        molecule_diameter_nm=molecule_diameter_nm,
                        membrane_thickness_nm=membrane_thickness_nm,
                        prefer_membrane_root=membrane_thickness_nm is not None,
                    )

                    self.result_diameter_value.setText(f"{result['diameter_nm']:.2f}")
                    self.result_length_value.setText(f"{result['length_nm']:.2f}")
                    self.result_quality_value.setText(result["fit_quality"])
                    self.result_method_value.setText("New model\n(Charron et al.)")

                    other_root = result["other_root"]
                    if other_root is None:
                        self.result_other_root_value.setText("-")
                    else:
                        self.result_other_root_value.setText(
                            f"d = {other_root['diameter_nm']:.2f} nm, "
                            f"L = {other_root['length_nm']:.2f} nm"
                        )

                except RuntimeError:
                    if not self.use_legacy_fallback_checkbox.isChecked():
                        raise

                    pore_diameter_nm, pore_length_nm = solve_with_legacy_formula(
                        sigma_s_per_m=sigma,
                        g_open_ns=g_open_ns,
                        delta_g_ns=delta_g_ns,
                        molecule_diameter_nm=molecule_diameter_nm,
                    )

                    self.result_diameter_value.setText(f"{pore_diameter_nm:.2f}")
                    self.result_length_value.setText(f"{pore_length_nm:.2f}")
                    self.result_quality_value.setText("Approximation")
                    self.result_method_value.setText("Legacy method\n(Kowalczyk et al.)")
                    self.result_other_root_value.setText("-")

        except RuntimeError as exc:
            QtWidgets.QMessageBox.warning(self, "Calculation Failed", str(exc))
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                "Please enter valid positive numeric values.",
            )


# -------------------------------------------------------------------
# Core conductance model
# -------------------------------------------------------------------

def open_pore_conductance(sigma: float, d_pore: float, length: float) -> float:
    """
    Open-pore conductance from Eq. 1.
    """
    denominator = (4.0 * length) / (math.pi * d_pore**2) + (1.0 / d_pore)
    return sigma / denominator


def blocked_pore_conductance_cylindrical(
    sigma: float,
    d_pore: float,
    length: float,
    d_molecule: float,
) -> float:
    """
    Blocked-state conductance from the improved cylindrical obstruction model.
    """
    if d_pore <= d_molecule:
        return np.nan

    k = d_molecule / d_pore
    K = ellipk(k**2)

    denominator = (
        (4.0 * length) / (math.pi * (d_pore**2 - d_molecule**2))
        + (2.0 * K) / (math.pi * d_pore)
    )

    return sigma / denominator


def pore_length_from_open_conductance(
    sigma: float,
    g_open_s: float,
    d_pore: float,
) -> float:
    """
    L(d_pore) isolated from the open-pore equation.
    """
    term = (sigma / g_open_s) - (1.0 / d_pore)
    return (math.pi / 4.0) * d_pore**2 * term


def root_function_s7(
    d_pore: float,
    sigma: float,
    g_open_s: float,
    g_blocked_s: float,
    d_molecule: float,
) -> float:
    """
    Root function f(x) from SI Section S7.
    """
    if d_pore <= d_molecule:
        return np.nan

    k = d_molecule / d_pore
    K = ellipk(k**2)

    term_blocked = (sigma / g_blocked_s) - (2.0 * K) / (math.pi * d_pore)
    term_open = (sigma / g_open_s) - (1.0 / d_pore)

    return (1.0 - (d_molecule**2 / d_pore**2)) * term_blocked - term_open


# -------------------------------------------------------------------
# Solver helpers
# -------------------------------------------------------------------

def deduplicate_roots(roots_m: List[float], tolerance_nm: float = 1e-4) -> List[float]:
    """
    Remove duplicated roots caused by neighboring brackets.
    """
    if not roots_m:
        return []

    unique_roots = [roots_m[0]]
    for root in roots_m[1:]:
        if abs(root - unique_roots[-1]) > tolerance_nm * 1e-9:
            unique_roots.append(root)

    return unique_roots


def is_physical_solution(d_nm: float, l_nm: float, molecule_diameter_nm: float) -> bool:
    """
    Check whether a candidate solution is physically admissible.
    """
    if not np.isfinite(d_nm) or not np.isfinite(l_nm):
        return False
    if d_nm <= molecule_diameter_nm:
        return False
    if l_nm <= 0:
        return False
    return True


# -------------------------------------------------------------------
# Known length solver
# -------------------------------------------------------------------

def solve_diameter_known_length(
    sigma_s_per_m: float,
    g_open_ns: float,
    pore_length_nm: float,
) -> float:
    """
    Analytical diameter solution for known pore length.
    """
    g_open_s = g_open_ns * 1e-9
    length_m = pore_length_nm * 1e-9

    if sigma_s_per_m <= 0 or g_open_s <= 0 or length_m <= 0:
        raise RuntimeError("Known-length calculation received invalid inputs.")

    diameter_m = (g_open_s / (2.0 * sigma_s_per_m)) * (
        1.0 + math.sqrt(1.0 + (16.0 * sigma_s_per_m * length_m) / (math.pi * g_open_s))
    )

    if not np.isfinite(diameter_m) or diameter_m <= 0:
        raise RuntimeError("No physical diameter could be determined.")

    return diameter_m * 1e9


# -------------------------------------------------------------------
# Full geometry solver using SI S7
# -------------------------------------------------------------------

def solve_diameter_and_length_full_model(
    sigma_s_per_m: float,
    g_open_ns: float,
    delta_g_ns: float,
    molecule_diameter_nm: float,
    membrane_thickness_nm: Optional[float] = None,
    prefer_membrane_root: bool = False,
) -> dict:
    """
    Solve pore diameter and length by following SI Section S7.
    """
    g_open_s = g_open_ns * 1e-9
    delta_g_s = delta_g_ns * 1e-9
    g_blocked_s = g_open_s - delta_g_s
    d_molecule_m = molecule_diameter_nm * 1e-9

    if sigma_s_per_m <= 0:
        raise RuntimeError("Conductivity must be positive.")
    if g_open_s <= 0:
        raise RuntimeError("Open pore conductance must be positive.")
    if delta_g_s <= 0:
        raise RuntimeError("Conductance blockage must be positive.")
    if g_blocked_s <= 0:
        raise RuntimeError(
            "Blocked conductance must remain positive. "
            "Please check that Delta G is smaller than G_open."
        )
    if d_molecule_m <= 0:
        raise RuntimeError("Molecule diameter must be positive.")

    lower_bound = d_molecule_m * (1.0 + 1e-8)
    upper_bound = 500.0e-9

    scan_points = np.geomspace(lower_bound, upper_bound, 8000)
    values = []

    for d_val in scan_points:
        try:
            f_val = root_function_s7(
                d_val,
                sigma_s_per_m,
                g_open_s,
                g_blocked_s,
                d_molecule_m,
            )
        except Exception:
            f_val = np.nan
        values.append(f_val)

    values = np.asarray(values, dtype=float)

    roots_m: List[float] = []

    for i in range(len(scan_points) - 1):
        x1 = scan_points[i]
        x2 = scan_points[i + 1]
        y1 = values[i]
        y2 = values[i + 1]

        if not np.isfinite(y1) or not np.isfinite(y2):
            continue

        if y1 == 0.0:
            roots_m.append(x1)
            continue

        if y1 * y2 < 0.0:
            try:
                root = brentq(
                    root_function_s7,
                    x1,
                    x2,
                    args=(sigma_s_per_m, g_open_s, g_blocked_s, d_molecule_m),
                    xtol=1e-18,
                    rtol=1e-14,
                    maxiter=1000,
                )
                roots_m.append(root)
            except ValueError:
                continue

    roots_m = sorted(roots_m)
    roots_m = deduplicate_roots(roots_m)

    if not roots_m:
        raise RuntimeError(
            "No physical pore geometry root was found with the new model."
        )

    solutions = []
    for d_root_m in roots_m:
        length_m = pore_length_from_open_conductance(
            sigma_s_per_m,
            g_open_s,
            d_root_m,
        )

        d_nm = d_root_m * 1e9
        l_nm = length_m * 1e9

        if not is_physical_solution(d_nm, l_nm, molecule_diameter_nm):
            continue

        g_open_check = open_pore_conductance(sigma_s_per_m, d_root_m, length_m)
        g_blocked_check = blocked_pore_conductance_cylindrical(
            sigma_s_per_m,
            d_root_m,
            length_m,
            d_molecule_m,
        )

        rel_err_open = abs(g_open_check - g_open_s) / g_open_s
        rel_err_blocked = abs(g_blocked_check - g_blocked_s) / g_blocked_s
        rel_err = max(rel_err_open, rel_err_blocked)

        solutions.append(
            {
                "diameter_nm": d_nm,
                "length_nm": l_nm,
                "relative_error": rel_err,
            }
        )

    if not solutions:
        raise RuntimeError(
            "Roots were found, but all corresponding thickness solutions were unphysical."
        )

    solutions.sort(key=lambda item: (item["diameter_nm"], item["length_nm"]))

    selected_index = 0
    if prefer_membrane_root and membrane_thickness_nm is not None and membrane_thickness_nm > 0:
        selected_index = min(
            range(len(solutions)),
            key=lambda i: abs(solutions[i]["length_nm"] - membrane_thickness_nm),
        )

    selected = solutions[selected_index]

    other_root = None
    if len(solutions) > 1:
        remaining = [sol for i, sol in enumerate(solutions) if i != selected_index]
        if remaining:
            other_root = {
                "diameter_nm": remaining[0]["diameter_nm"],
                "length_nm": remaining[0]["length_nm"],
                "error": remaining[0]["relative_error"],
            }

    return {
        "diameter_nm": selected["diameter_nm"],
        "length_nm": selected["length_nm"],
        "fit_quality": "Exact",
        "warning": None,
        "note": "",
        "other_root": other_root,
        "all_roots": solutions,
    }


# -------------------------------------------------------------------
# Legacy fallback
# -------------------------------------------------------------------

def solve_with_legacy_formula(
    sigma_s_per_m: float,
    g_open_ns: float,
    delta_g_ns: float,
    molecule_diameter_nm: float,
) -> Tuple[float, float]:
    """
    Legacy fallback approximation.
    """
    g_open_s = g_open_ns * 1e-9
    delta_g_s = delta_g_ns * 1e-9
    d_molecule_m = molecule_diameter_nm * 1e-9

    if sigma_s_per_m <= 0 or g_open_s <= 0 or delta_g_s <= 0 or d_molecule_m <= 0:
        raise RuntimeError("Legacy fallback received invalid inputs.")

    pore_length_m = sigma_s_per_m * math.pi * d_molecule_m**2 / (4.0 * delta_g_s)
    pore_length_nm = pore_length_m * 1e9

    pore_diameter_nm = solve_diameter_known_length(
        sigma_s_per_m=sigma_s_per_m,
        g_open_ns=g_open_ns,
        pore_length_nm=pore_length_nm,
    )

    return pore_diameter_nm, pore_length_nm