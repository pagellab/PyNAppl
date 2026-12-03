"""Shared KDE helpers and UI widgets for event scatter plots."""

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"

from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtCore import pyqtSignal
import numpy as np
from scipy import stats
from scipy import ndimage

KDE_SLOT_COUNT = 3
KDE_SLOT_COLORS = ["#d62728", "#ff7f0e", "#2ca02c"]
KDE_SLOT_TITLES = ["KDE center 1", "KDE center 2", "KDE calibrant (DNA)"]
KDE_SLOT_TEXT_Y = [0.98, 0.78, 0.58]
KDE_MANUAL_MIN_POINTS = 20


class KdeSlotBox(QtWidgets.QFrame):
    """Clickable colored panel showing one KDE slot."""

    clicked = pyqtSignal()
    clear_requested = pyqtSignal()

    def __init__(self, title, color, parent=None):
        super().__init__(parent)
        self._color = color
        self._pending = False
        self._has_value = False

        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setLineWidth(2)
        self.setCursor(QtCore.Qt.PointingHandCursor)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        header = QtWidgets.QHBoxLayout()
        header.setSpacing(4)

        self.title_label = QtWidgets.QLabel(title)
        title_font = self.title_label.font()
        title_font.setBold(True)
        self.title_label.setFont(title_font)

        self.clear_button = QtWidgets.QToolButton()
        self.clear_button.setText("×")
        self.clear_button.setToolTip("Remove KDE center")
        self.clear_button.setFixedSize(18, 18)
        self.clear_button.setVisible(False)
        self.clear_button.clicked.connect(self.clear_requested.emit)

        header.addWidget(self.title_label, stretch=1)
        header.addWidget(self.clear_button, alignment=QtCore.Qt.AlignRight)

        self.value_label = QtWidgets.QLabel("Click to set KDE…")
        self.value_label.setWordWrap(True)
        self.value_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)

        layout.addLayout(header)
        layout.addWidget(self.value_label)

        self._apply_style()

    def _apply_style(self):
        border = self._color
        if self._pending:
            border = "#1f77b4"
        background = QtGui.QColor(self._color)
        background.setAlpha(30 if self._has_value else 18)
        self.setStyleSheet(
            f"""
            QFrame {{
                border: 2px solid {border};
                border-radius: 4px;
                background-color: rgba({background.red()}, {background.green()}, {background.blue()}, {background.alpha()});
            }}
            QLabel {{
                background: transparent;
                border: none;
            }}
            QToolButton {{
                border: none;
                font-weight: bold;
            }}
            """
        )

    def set_slot_data(self, slot_data):
        self._has_value = slot_data is not None
        self.clear_button.setVisible(self._has_value)
        if slot_data is None:
            self.value_label.setText("Click to set KDE…")
        else:
            kde_x = float(slot_data["x"])
            kde_y = float(slot_data["y"])
            self.value_label.setText(
                f"duration = {10**kde_x * 1000:.3f} ms\n"
                f"blockage = {kde_y:.2f} nA"
            )
        self._apply_style()

    def set_pending(self, pending):
        self._pending = bool(pending)
        self._apply_style()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            if self.clear_button.isVisible():
                local_pos = self.clear_button.mapFrom(self, event.pos())
                if self.clear_button.rect().contains(local_pos):
                    super().mousePressEvent(event)
                    return
            self.clicked.emit()
        super().mousePressEvent(event)


def kde_hdr_level(zz, mass):
    z = zz.ravel()
    order = np.argsort(z)[::-1]
    z_sorted = z[order]
    cdf = np.cumsum(z_sorted)
    cdf /= cdf[-1]
    idx = np.searchsorted(cdf, mass, side="left")
    idx = min(max(idx, 0), z_sorted.size - 1)
    return float(z_sorted[idx])


def kde_centers_per_95_region(zz, level_95, max_centers=3, min_cells=30):
    """Return one density peak per disjoint 95% HDR island (grid row, col)."""
    mask = zz >= level_95
    labeled, n_regions = ndimage.label(mask)
    candidates = []
    for region_id in range(1, n_regions + 1):
        region_mask = labeled == region_id
        if int(region_mask.sum()) < min_cells:
            continue
        vals = np.where(region_mask, zz, -np.inf)
        flat_idx = int(np.argmax(vals))
        row, col = np.unravel_index(flat_idx, zz.shape)
        candidates.append((float(zz[row, col]), int(row), int(col)))

    if not candidates:
        row, col = np.unravel_index(int(np.argmax(zz)), zz.shape)
        return [(int(row), int(col))]

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(row, col) for _, row, col in candidates[:max_centers]]


def kde_secondary_roi_center(
    x_data,
    y_data,
    *,
    blockage_min,
    blockage_max,
    duration_us_min,
    duration_us_max,
    min_points,
    existing_centers_xy,
):
    """Peak from a KDE built only on scatter points inside the minority ROI."""
    x_min = float(np.log10(duration_us_min * 1e-6))
    x_max = float(np.log10(duration_us_max * 1e-6))
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if blockage_min > blockage_max:
        blockage_min, blockage_max = blockage_max, blockage_min

    data_mask = (
        (y_data >= blockage_min)
        & (y_data <= blockage_max)
        & (x_data >= x_min)
        & (x_data <= x_max)
    )
    xk = np.asarray(x_data[data_mask], dtype=float)
    yk = np.asarray(y_data[data_mask], dtype=float)
    if xk.size < int(min_points):
        return None

    points = np.vstack([xk, yk])
    try:
        local_kde = stats.gaussian_kde(points)
    except np.linalg.LinAlgError:
        return None

    x_span = max(x_max - x_min, 1e-6)
    y_span = max(blockage_max - blockage_min, 1e-6)
    x_pad = max(0.08 * x_span, 0.02)
    y_pad = max(0.12 * y_span, 0.1)
    gx0, gx1 = x_min - x_pad, x_max + x_pad
    gy0, gy1 = blockage_min - y_pad, blockage_max + y_pad

    gxx, gyy = np.mgrid[gx0:gx1:100j, gy0:gy1:100j]
    gzz = local_kde(np.vstack([gxx.ravel(), gyy.ravel()])).reshape(gxx.shape)
    row, col = np.unravel_index(int(np.argmax(gzz)), gzz.shape)
    kde_x = float(gxx[row, col])
    kde_y = float(gyy[row, col])

    for ex, ey in existing_centers_xy:
        dist = np.hypot((kde_x - float(ex)) / 0.35, (kde_y - float(ey)) / 1.5)
        if dist < 1.0:
            return None
    return kde_x, kde_y


def compute_global_kde_grid(x, y):
    """Build the global KDE grid used for contour lines and auto centers."""
    mask = (
        (y > np.percentile(y, 2))
        & (y < np.percentile(y, 98))
        & (x > np.percentile(x, 2))
        & (x < np.percentile(x, 98))
    )
    xk = x[mask]
    yk = y[mask]
    if xk.size < 20:
        return None

    points = np.vstack([xk, yk])
    kde = stats.gaussian_kde(points)

    xx, yy = np.mgrid[
        xk.min():xk.max():200j,
        yk.min():yk.max():200j,
    ]
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    level_95 = kde_hdr_level(zz, 0.95)
    if float(np.max(zz)) <= 0:
        return None

    return xx, yy, zz, level_95


def histogram_counts(values, binwidth):
    """Bin ``values`` with a fixed width. Returns edges and counts, or None."""
    values = np.asarray(values, dtype=float)
    width = float(binwidth)
    if values.size == 0 or not np.isfinite(width) or width <= 0:
        return None
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    edges = np.arange(vmin, vmax + width, width)
    if edges.size < 2:
        edges = np.array([vmin, vmin + width], dtype=float)
    counts, edges = np.histogram(finite, bins=edges)
    return {"edges": edges, "counts": counts}


def draw_histogram_bars(ax, hist, *, orientation="vertical"):
    """Draw a histogram that was already counted off the GUI thread."""
    if not hist:
        return
    edges = np.asarray(hist["edges"], dtype=float)
    counts = np.asarray(hist["counts"], dtype=float)
    if edges.size < 2 or counts.size == 0:
        return
    widths = np.diff(edges)
    if orientation == "horizontal":
        ax.barh(edges[:-1], counts, height=widths, align="edge")
    else:
        ax.bar(edges[:-1], counts, width=widths, align="edge")


def draw_kde_contours(ax, xx, yy, zz, levels=None):
    """Draw 68% and 95% KDE contour lines on an axis."""
    if levels is None:
        levels = [kde_hdr_level(zz, p) for p in (0.68, 0.95)]
    levels = sorted(set(float(level) for level in levels))
    if not levels:
        return

    ax.contour(
        xx,
        yy,
        zz,
        levels=levels,
        colors="black",
        linewidths=1.2,
    )


def build_auto_kde_slots(x, y, xx, yy, zz, level_95, settings):
    """Primary density peaks plus the optional minority-ROI center."""
    slots = [None, None, None]
    chosen = kde_centers_per_95_region(zz, level_95, max_centers=2)
    existing_centers_xy = []
    for slot_idx, (row, col) in enumerate(chosen[:2]):
        kde_x = float(xx[row, col])
        kde_y = float(yy[row, col])
        slots[slot_idx] = {"x": kde_x, "y": kde_y, "source": "auto"}
        existing_centers_xy.append((kde_x, kde_y))

    if settings.get("enabled", True):
        secondary_xy = kde_secondary_roi_center(
            x,
            y,
            blockage_min=settings["blockage_min"],
            blockage_max=settings["blockage_max"],
            duration_us_min=settings["duration_us_min"],
            duration_us_max=settings["duration_us_max"],
            min_points=settings["min_points"],
            existing_centers_xy=existing_centers_xy,
        )
        if secondary_xy is not None:
            slots[2] = {
                "x": float(secondary_xy[0]),
                "y": float(secondary_xy[1]),
                "source": "auto",
                "roi": {
                    "x_min": float(np.log10(settings["duration_us_min"] * 1e-6)),
                    "x_max": float(np.log10(settings["duration_us_max"] * 1e-6)),
                    "y_min": float(settings["blockage_min"]),
                    "y_max": float(settings["blockage_max"]),
                },
            }
    return slots


def prepare_scatter_display(
    x,
    y,
    *,
    binwidth_x=0.2,
    binwidth_y=0.2,
    kde_secondary_class_enabled=True,
    kde_secondary_blockage_min=1.5,
    kde_secondary_blockage_max=4.0,
    kde_secondary_duration_us_min=20.0,
    kde_secondary_duration_us_max=40.0,
    kde_secondary_min_points=100,
):
    """Histogram counts and KDE grid for both scatter tabs.

    All numerical work lives here so the GUI thread only draws the result.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    display = {
        "hist_x": histogram_counts(x, binwidth_x),
        "hist_y": histogram_counts(y, binwidth_y),
        "kde": None,
    }
    if x.size <= 50 or y.size <= 50:
        return display

    grid = compute_global_kde_grid(x, y)
    if grid is None:
        return display

    xx, yy, zz, level_95 = grid
    levels = sorted({kde_hdr_level(zz, 0.68), kde_hdr_level(zz, 0.95)})
    settings = {
        "enabled": bool(kde_secondary_class_enabled),
        "blockage_min": float(kde_secondary_blockage_min),
        "blockage_max": float(kde_secondary_blockage_max),
        "duration_us_min": float(kde_secondary_duration_us_min),
        "duration_us_max": float(kde_secondary_duration_us_max),
        "min_points": int(kde_secondary_min_points),
    }
    display["kde"] = {
        "xx": xx,
        "yy": yy,
        "zz": zz,
        "levels": levels,
        "auto_slots": build_auto_kde_slots(x, y, xx, yy, zz, level_95, settings),
    }
    return display


def kde_center_in_rect(x_data, y_data, x_min, x_max, y_min, y_max, min_points):
    """Peak from a KDE built only on scatter points inside a rectangle."""
    if x_min > x_max:
        x_min, x_max = x_max, x_min
    if y_min > y_max:
        y_min, y_max = y_max, y_min

    data_mask = (
        (x_data >= x_min)
        & (x_data <= x_max)
        & (y_data >= y_min)
        & (y_data <= y_max)
    )
    xk = np.asarray(x_data[data_mask], dtype=float)
    yk = np.asarray(y_data[data_mask], dtype=float)
    if xk.size < int(min_points):
        return None

    points = np.vstack([xk, yk])
    try:
        local_kde = stats.gaussian_kde(points)
    except np.linalg.LinAlgError:
        return None

    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    x_pad = max(0.08 * x_span, 0.02)
    y_pad = max(0.12 * y_span, 0.1)
    gx0, gx1 = x_min - x_pad, x_max + x_pad
    gy0, gy1 = y_min - y_pad, y_max + y_pad

    gxx, gyy = np.mgrid[gx0:gx1:100j, gy0:gy1:100j]
    gzz = local_kde(np.vstack([gxx.ravel(), gyy.ravel()])).reshape(gxx.shape)
    row, col = np.unravel_index(int(np.argmax(gzz)), gzz.shape)
    return float(gxx[row, col]), float(gyy[row, col])


def slot_duration_seconds(slot):
    """Convert a KDE slot log10-duration coordinate to seconds."""
    if slot is None:
        return None
    return float(10 ** float(slot["x"]))


def compute_calibration_ratios(kde_slots):
    """
    Return blockage and duration ratios of KDE 1/2 relative to the calibrant.

    Returns
    -------
    dict with keys ``blockage`` and ``duration``, each mapping slot index 0/1
    to a float ratio or None when values are missing.
    """
    calibrant = kde_slots[2] if len(kde_slots) > 2 else None
    if calibrant is None:
        return {
            "blockage": {0: None, 1: None},
            "duration": {0: None, 1: None},
        }

    cal_blockage = float(calibrant["y"])
    cal_duration = slot_duration_seconds(calibrant)
    if cal_blockage == 0 or cal_duration is None or cal_duration == 0:
        return {
            "blockage": {0: None, 1: None},
            "duration": {0: None, 1: None},
        }

    blockage = {}
    duration = {}
    for slot_idx in (0, 1):
        slot = kde_slots[slot_idx]
        if slot is None:
            blockage[slot_idx] = None
            duration[slot_idx] = None
            continue
        slot_duration = slot_duration_seconds(slot)
        blockage[slot_idx] = float(slot["y"]) / cal_blockage
        duration[slot_idx] = (
            slot_duration / cal_duration if slot_duration is not None else None
        )

    return {"blockage": blockage, "duration": duration}
