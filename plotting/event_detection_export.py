"""Headless per-event diagnostic plots for the three event-detection stages.

For every detection stage (``find_edges``, ``refine_event_edges`` and
``SSA_event_edges``) a separate zoomed PNG/SVG figure is written for each event
(up to ``max_events``). Every figure shows the (raw) current, the baseline, the
threshold and the start/end of the event at that stage.

All figures use the same fixed zoom (identical time-window width and y-range) so
that events are directly comparable. For the SSA stage the full SSA trend and the
SSA threshold are overlaid on top so the border shift becomes visible.
"""

from __future__ import annotations

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from data_processing.event import select_scatter_samples
from plotting.plot import downsample_minmax_per_pixel

_STEP_DIRS = {
    1: "step1_find_edges",
    2: "step2_refine_edges",
    3: "step3_ssa_edges",
}

_STEP_LABELS = {
    1: "Step 1 find_edges",
    2: "Step 2 refine_edges",
    3: "Step 3 ssa_edges",
}

DEFAULT_MAX_EVENTS = 50

_STEP_SUBDIRS = tuple(_STEP_DIRS.values())


def prepare_step_plots_output_dir(output_dir: Path | str) -> Path:
    """Create a clean per-run output directory for event step plots."""
    out = Path(output_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for subdir in _STEP_SUBDIRS:
        (out / subdir).mkdir(parents=True, exist_ok=True)
    return out


def _event_filename(prefix: str, index: int) -> str:
    if prefix:
        return f"{prefix}_event_{index:04d}"
    return f"event_{index:04d}"


def _resampled_time_axis(pp) -> np.ndarray:
    return np.linspace(0, pp.total_time, len(pp.resampled))


def _samples_per_second(pp) -> float:
    data = np.asarray(pp.data)
    if data.size == 0 or pp.total_time <= 0:
        return 0.0
    return data.size / pp.total_time


def compute_shared_view(
    pp,
    adaptive_mean: np.ndarray,
    adaptive_threshold: np.ndarray,
    edge_df,
    *,
    window_factor: float = 4.0,
) -> dict:
    """Determine one fixed time-window width and y-range used by all event plots.

    The window width is derived from the candidate event durations (90th
    percentile) so that a typical event plus context fits into every figure. The
    y-range is derived from robust percentiles of the resampled current combined
    with the baseline/threshold envelope.
    """
    resampled = np.asarray(pp.resampled, dtype=float)
    adaptive_mean = np.asarray(adaptive_mean, dtype=float)
    adaptive_threshold = np.asarray(adaptive_threshold, dtype=float)

    total_time = float(pp.total_time)

    durations = np.array([], dtype=float)
    if edge_df is not None and not edge_df.empty:
        durations = (
            edge_df["end_t"].to_numpy(dtype=float)
            - edge_df["start_t"].to_numpy(dtype=float)
        )
        durations = durations[np.isfinite(durations) & (durations > 0)]

    if durations.size:
        base = float(np.percentile(durations, 90))
    else:
        base = total_time * 0.01

    window_sec = base * window_factor
    if not np.isfinite(window_sec) or window_sec <= 0:
        window_sec = max(total_time * 0.01, 1e-6)
    window_sec = min(window_sec, total_time if total_time > 0 else window_sec)

    # Y-range: show at least min(current) - 1 .. max(current) + 1 (same for all
    # events). Based on the resampled analysis signal plus the baseline/threshold
    # envelope so all reference lines stay visible.
    if resampled.size:
        lo = float(np.min(resampled))
        hi = float(np.max(resampled))
    else:
        lo, hi = 0.0, 1.0
    if adaptive_threshold.size:
        lo = min(lo, float(np.min(adaptive_threshold)))
    if adaptive_mean.size:
        hi = max(hi, float(np.max(adaptive_mean)))

    y_lim = (lo - 1.0, hi + 1.0)

    return {"window_sec": float(window_sec), "y_lim": y_lim}


def _clamped_window(center: float, window_sec: float, total_time: float) -> tuple[float, float]:
    half = window_sec / 2.0
    t0 = center - half
    t1 = center + half
    if total_time > 0 and window_sec < total_time:
        if t0 < 0:
            t0, t1 = 0.0, window_sec
        elif t1 > total_time:
            t0, t1 = total_time - window_sec, total_time
    return t0, t1


def _raw_window(pp, t0: float, t1: float, max_points: int = 4000):
    sps = _samples_per_second(pp)
    if sps <= 0:
        return None
    data = np.asarray(pp.data)
    i0 = max(0, int(t0 * sps))
    i1 = min(data.size, int(t1 * sps) + 1)
    if i1 <= i0:
        return None
    y = np.asarray(data[i0:i1], dtype=float)
    x = np.linspace(i0 / sps, (i1 - 1) / sps, len(y))
    if len(y) > max_points:
        x, y = downsample_minmax_per_pixel(x, y, max_points)
    return x, y


def _plot_event_window(
    pp,
    adaptive_mean: np.ndarray,
    adaptive_threshold: np.ndarray,
    *,
    start: float,
    end: float,
    view: dict,
    title: str,
    output_stem: Path,
    current_source: str = "raw",
    ssa_full_time: np.ndarray | None = None,
    ssa_full_trend: np.ndarray | None = None,
    ssa_threshold: float | None = None,
    trend_label: str = "Trend",
    scatter_times: np.ndarray | None = None,
    scatter_currents: np.ndarray | None = None,
) -> bool:
    output_stem = Path(output_stem).resolve()
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    total_time = float(pp.total_time)
    window_sec = float(view["window_sec"])
    y_lim = view["y_lim"]
    center = 0.5 * (start + end)
    t0, t1 = _clamped_window(center, window_sec, total_time)

    adaptive_mean = np.asarray(adaptive_mean, dtype=float)
    adaptive_threshold = np.asarray(adaptive_threshold, dtype=float)
    time_axis = _resampled_time_axis(pp)

    if current_source == "resampled":
        # find_edges operates on the resampled signal, so the threshold crossing
        # (and therefore the event edges) only line up when the resampled current
        # is shown. Slice on the same grid to avoid unexplained shifts.
        resampled = np.asarray(pp.resampled, dtype=float)
        mask = (time_axis >= t0) & (time_axis <= t1)
        if not mask.any():
            return False
        current_label = "Current (resampled)"
        current_x = time_axis[mask]
        current_y = resampled[mask]
        baseline_y = adaptive_mean[mask]
        threshold_y = adaptive_threshold[mask]
    else:
        raw = _raw_window(pp, t0, t1)
        if raw is None:
            return False
        current_label = "Current"
        current_x, current_y = raw
        baseline_y = np.interp(current_x, time_axis, adaptive_mean)
        threshold_y = np.interp(current_x, time_axis, adaptive_threshold)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(current_x, current_y, color="tab:blue", linewidth=0.7, label=current_label)
    ax.plot(current_x, baseline_y, color="tab:orange", linewidth=1.0, label="Baseline")
    ax.plot(
        current_x,
        threshold_y,
        color="tab:red",
        linewidth=1.0,
        linestyle="--",
        label="Threshold",
    )

    legend_handles = [
        Line2D([0], [0], color="tab:blue", linewidth=1.5, label=current_label),
        Line2D([0], [0], color="tab:orange", linewidth=1.5, label="Baseline"),
        Line2D([0], [0], color="tab:red", linewidth=1.5, linestyle="--", label="Threshold"),
    ]

    if ssa_full_time is not None and ssa_full_trend is not None and len(ssa_full_time):
        ax.plot(
            np.asarray(ssa_full_time, dtype=float),
            np.asarray(ssa_full_trend, dtype=float),
            color="tab:cyan",
            linewidth=1.3,
            label=trend_label,
        )
        legend_handles.append(
            Line2D([0], [0], color="tab:cyan", linewidth=1.5, label=trend_label)
        )
    if ssa_threshold is not None and np.isfinite(ssa_threshold):
        ax.axhline(
            float(ssa_threshold),
            color="tab:brown",
            linewidth=1.0,
            linestyle=":",
            label="SSA threshold",
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="tab:brown",
                linewidth=1.5,
                linestyle=":",
                label="SSA threshold",
            )
        )

    if scatter_times is not None and scatter_currents is not None:
        scatter_times = np.asarray(scatter_times, dtype=float)
        scatter_currents = np.asarray(scatter_currents, dtype=float)
        if scatter_times.size:
            ax.scatter(
                scatter_times,
                scatter_currents,
                s=28,
                color="magenta",
                edgecolors="white",
                linewidths=0.4,
                zorder=6,
                label="Scatter points",
            )
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="magenta",
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    markersize=7,
                    linestyle="None",
                    label="Scatter points",
                )
            )

    if np.isfinite(start) and np.isfinite(end) and end >= start:
        ax.axvspan(start, end, color="tab:green", alpha=0.12, linewidth=0)
    ax.axvline(start, color="tab:green", linewidth=1.0)
    ax.axvline(end, color="tab:purple", linewidth=1.0)
    legend_handles.extend(
        [
            Line2D([0], [0], color="tab:green", linewidth=1.5, label="Event start"),
            Line2D([0], [0], color="tab:purple", linewidth=1.5, label="Event end"),
            Patch(facecolor="tab:green", alpha=0.12, label="Event window"),
        ]
    )

    ax.set_xlim(t0, t1)
    ax.set_ylim(y_lim[0], y_lim[1])
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(f"Current [{pp.unit}]")
    ax.set_title(title)
    ax.legend(handles=legend_handles, loc="upper right", fontsize=7)
    fig.tight_layout()

    png_path = output_stem.with_suffix(".png")
    svg_path = output_stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=150)
    fig.savefig(svg_path)
    plt.close(fig)
    if not png_path.is_file() or png_path.stat().st_size <= 0:
        return False
    return True


def _event_count_limit(total: int, max_events: int | None) -> int:
    if max_events is None or max_events <= 0:
        return total
    return min(total, max_events)


def save_step1_find_edges_event_plots(
    pp,
    adaptive_mean: np.ndarray,
    adaptive_threshold: np.ndarray,
    edge_df,
    output_dir: Path | str,
    *,
    view: dict,
    prefix: str = "",
    max_events: int | None = DEFAULT_MAX_EVENTS,
) -> int:
    """One fixed-zoom figure per candidate edge."""
    if edge_df is None or edge_df.empty:
        return 0

    step_dir = Path(output_dir) / _STEP_DIRS[1]
    n = _event_count_limit(len(edge_df), max_events)
    written = 0
    for i in range(n):
        row = edge_df.iloc[i]
        ok = _plot_event_window(
            pp,
            adaptive_mean,
            adaptive_threshold,
            start=float(row["start_t"]),
            end=float(row["end_t"]),
            view=view,
            title=f"{_STEP_LABELS[1]} - event {i}",
            output_stem=step_dir / _event_filename(prefix, i),
            current_source="resampled",
        )
        written += int(ok)
    return written


def _save_event_plots_from_container(
    pp,
    adaptive_mean: np.ndarray,
    adaptive_threshold: np.ndarray,
    events,
    output_dir: Path | str,
    *,
    step: int,
    view: dict,
    prefix: str,
    max_events: int | None,
    with_ssa: bool,
    scatter_threshold_percent: float = 0.05,
    scatter_max_points_per_event: int = 10,
    scatter_ignore_edge_points: int = 32,
    scatter_ddy_thresh: float = 0.0,
    ssa_edge_method: str = "ssa",
) -> int:
    event_list = getattr(events, "events", events) or []
    if not event_list:
        return 0

    step_dir = Path(output_dir) / _STEP_DIRS[step]
    n = _event_count_limit(len(event_list), max_events)
    written = 0
    for i in range(n):
        event = event_list[i]
        ssa_time = getattr(event, "ssa_full_time", None) if with_ssa else None
        ssa_trend = getattr(event, "ssa_full_trend", None) if with_ssa else None
        ssa_threshold = getattr(event, "ssa_threshold", None) if with_ssa else None
        scatter_times = None
        scatter_currents = None
        trend_label = "Trend"
        if with_ssa:
            method = (ssa_edge_method or getattr(event, "edge_method", "ssa") or "ssa").lower()
            trend_label = f"Trend ({method})"
            scatter_times, scatter_currents = select_scatter_samples(
                event,
                threshold_percent=scatter_threshold_percent,
                max_points_per_event=scatter_max_points_per_event,
                ignore_edge_points=scatter_ignore_edge_points,
                ddy_thresh=scatter_ddy_thresh,
            )
        ok = _plot_event_window(
            pp,
            adaptive_mean,
            adaptive_threshold,
            start=float(event.start_time),
            end=float(event.end_time),
            view=view,
            title=f"{_STEP_LABELS[step]} - event {i}",
            output_stem=step_dir / _event_filename(prefix, i),
            ssa_full_time=ssa_time,
            ssa_full_trend=ssa_trend,
            ssa_threshold=ssa_threshold,
            trend_label=trend_label,
            scatter_times=scatter_times,
            scatter_currents=scatter_currents,
        )
        written += int(ok)
    return written


def save_step2_refine_edges_event_plots(
    pp,
    adaptive_mean: np.ndarray,
    adaptive_threshold: np.ndarray,
    events,
    output_dir: Path | str,
    *,
    view: dict,
    prefix: str = "",
    max_events: int | None = DEFAULT_MAX_EVENTS,
) -> int:
    """One fixed-zoom figure per refined event."""
    return _save_event_plots_from_container(
        pp,
        adaptive_mean,
        adaptive_threshold,
        events,
        output_dir,
        step=2,
        view=view,
        prefix=prefix,
        max_events=max_events,
        with_ssa=False,
    )


def save_step3_ssa_edges_event_plots(
    pp,
    adaptive_mean: np.ndarray,
    adaptive_threshold: np.ndarray,
    events,
    output_dir: Path | str,
    *,
    view: dict,
    prefix: str = "",
    max_events: int | None = DEFAULT_MAX_EVENTS,
    scatter_threshold_percent: float = 0.05,
    scatter_max_points_per_event: int = 10,
    scatter_ignore_edge_points: int = 32,
    scatter_ddy_thresh: float = 0.0,
    ssa_edge_method: str = "ssa",
) -> int:
    """One fixed-zoom figure per SSA event incl. trend, threshold and scatter points."""
    return _save_event_plots_from_container(
        pp,
        adaptive_mean,
        adaptive_threshold,
        events,
        output_dir,
        step=3,
        view=view,
        prefix=prefix,
        max_events=max_events,
        with_ssa=True,
        scatter_threshold_percent=scatter_threshold_percent,
        scatter_max_points_per_event=scatter_max_points_per_event,
        scatter_ignore_edge_points=scatter_ignore_edge_points,
        scatter_ddy_thresh=scatter_ddy_thresh,
        ssa_edge_method=ssa_edge_method,
    )
