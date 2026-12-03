"""Headless scatter + KDE export for batch processing."""

from __future__ import annotations

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, stats


def _kde_hdr_level(zz, mass):
    z = zz.ravel()
    order = np.argsort(z)[::-1]
    z_sorted = z[order]
    cdf = np.cumsum(z_sorted)
    cdf /= cdf[-1]
    idx = np.searchsorted(cdf, mass, side="left")
    idx = min(max(idx, 0), z_sorted.size - 1)
    return float(z_sorted[idx])


def _kde_centers_per_95_region(zz, level_95, max_centers=3, min_cells=30):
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


def _kde_secondary_roi_center(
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


def _add_kde_overlays(
    ax,
    x,
    y,
    *,
    kde_max_centers,
    kde_secondary_class_enabled,
    kde_secondary_blockage_min,
    kde_secondary_blockage_max,
    kde_secondary_duration_us_min,
    kde_secondary_duration_us_max,
    kde_secondary_min_points,
):
    mask = (
        (y > np.percentile(y, 2))
        & (y < np.percentile(y, 98))
        & (x > np.percentile(x, 2))
        & (x < np.percentile(x, 98))
    )
    xk = x[mask]
    yk = y[mask]
    if xk.size < 20:
        return

    points = np.vstack([xk, yk])
    kde = stats.gaussian_kde(points)
    xx, yy = np.mgrid[xk.min() : xk.max() : 200j, yk.min() : yk.max() : 200j]
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    levels = []
    level_95 = None
    for p in (0.68, 0.95):
        level = _kde_hdr_level(zz, p)
        levels.append(level)
        if p == 0.95:
            level_95 = level
    levels = sorted(set(levels))
    ax.contour(xx, yy, zz, levels=levels, colors="black", linewidths=1.2)

    max_value = float(np.max(zz))
    if max_value <= 0 or level_95 is None:
        return

    chosen = _kde_centers_per_95_region(
        zz,
        level_95,
        max_centers=int(max(1, kde_max_centers)),
    )
    center_labels = []
    existing_centers_xy = []
    for row, col in chosen:
        center_labels.append(("primary", int(row), int(col)))
        existing_centers_xy.append((float(xx[row, col]), float(yy[row, col])))

    if kde_secondary_class_enabled:
        secondary_xy = _kde_secondary_roi_center(
            x,
            y,
            blockage_min=float(kde_secondary_blockage_min),
            blockage_max=float(kde_secondary_blockage_max),
            duration_us_min=float(kde_secondary_duration_us_min),
            duration_us_max=float(kde_secondary_duration_us_max),
            min_points=int(kde_secondary_min_points),
            existing_centers_xy=existing_centers_xy,
        )
        if secondary_xy is not None:
            center_labels.append(("secondary", secondary_xy[0], secondary_xy[1]))

    center_colors = ["#d62728", "#ff7f0e", "#f2c94c"]
    for i, item in enumerate(center_labels):
        kind = item[0]
        if kind == "secondary":
            kde_x, kde_y = float(item[1]), float(item[2])
            color = "#2ca02c"
            title = "KDE center (minor class)"
        else:
            row, col = int(item[1]), int(item[2])
            kde_x = float(xx[row, col])
            kde_y = float(yy[row, col])
            color = center_colors[i % len(center_colors)]
            title = f"KDE center {i + 1}"

        ax.scatter(kde_x, kde_y, c=color, s=64, marker="x", linewidths=1.8)
        ax.text(
            0.98,
            0.98 - i * 0.20,
            (
                f"{title}:\n"
                f"duration = {10**kde_x * 1000:.3f} ms\n"
                f"blockage = {kde_y:.2f} nA"
            ),
            transform=ax.transAxes,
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
        )


def save_scatter_exports(scatter_data, png_path, svg_path, plot_settings):
    """Render scatter + marginal histograms + KDE and save PNG and SVG."""
    x = np.asarray(scatter_data.get("x", []), dtype=float)
    y = np.asarray(scatter_data.get("y", []), dtype=float)

    alpha = float(plot_settings.get("alpha", 0.05))
    binwidth_x = float(plot_settings.get("binwidth_x", 0.2))
    binwidth_y = float(plot_settings.get("binwidth_y", 0.2))
    x_lim = plot_settings.get("x_lim", (-6.0, -2.0))
    y_lim = plot_settings.get("y_lim", (0.0, 6.5))
    title = str(plot_settings.get("title", ""))

    fig = plt.figure(figsize=(8, 6))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=(7, 2),
        height_ratios=(2, 7),
        wspace=0.05,
        hspace=0.05,
    )
    ax_scatter = fig.add_subplot(gs[1, 0])
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_scatter)
    ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_scatter)
    ax_histx.tick_params(axis="x", labelbottom=False)
    ax_histy.tick_params(axis="y", labelleft=False)

    if x.size > 0 and y.size > 0:
        ax_scatter.scatter(x, y, alpha=alpha)
        bins_x = np.arange(np.min(x), np.max(x) + binwidth_x, binwidth_x)
        bins_y = np.arange(np.min(y), np.max(y) + binwidth_y, binwidth_y)
        ax_histx.hist(x, bins=bins_x)
        ax_histy.hist(y, bins=bins_y, orientation="horizontal")
        if x.size > 50:
            try:
                _add_kde_overlays(
                    ax_scatter,
                    x,
                    y,
                    kde_max_centers=int(plot_settings.get("kde_max_centers", 3)),
                    kde_secondary_class_enabled=bool(
                        plot_settings.get("kde_secondary_class_enabled", True)
                    ),
                    kde_secondary_blockage_min=float(
                        plot_settings.get("kde_secondary_blockage_min", 1.5)
                    ),
                    kde_secondary_blockage_max=float(
                        plot_settings.get("kde_secondary_blockage_max", 4.0)
                    ),
                    kde_secondary_duration_us_min=float(
                        plot_settings.get("kde_secondary_duration_us_min", 20.0)
                    ),
                    kde_secondary_duration_us_max=float(
                        plot_settings.get("kde_secondary_duration_us_max", 40.0)
                    ),
                    kde_secondary_min_points=int(
                        plot_settings.get("kde_secondary_min_points", 100)
                    ),
                )
            except Exception:
                pass
    else:
        ax_scatter.text(
            0.5,
            0.5,
            "No scatter points",
            transform=ax_scatter.transAxes,
            ha="center",
            va="center",
        )

    ax_scatter.set_xlabel("log10(Duration [s])")
    ax_scatter.set_ylabel("Blockage Depth [nA]")
    ax_scatter.set_xlim(x_lim[0], x_lim[1])
    ax_scatter.set_ylim(y_lim[0], y_lim[1])
    if title:
        ax_scatter.set_title(title)

    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    fig.savefig(svg_path)
    plt.close(fig)
