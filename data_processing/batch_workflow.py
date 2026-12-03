"""Batch processing for Date/Sample folder trees with QC, events, and scatter export."""

from __future__ import annotations

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import csv
import gc
import re
from pathlib import Path

from fileimport.LoadFiles import loadFilesParallel
from gui.FileHandler import extract_active_pyporedata_by_indices
from data_processing.baseline_qc import run_baseline_qc
from data_processing.event_persistence import save_events_for_source_files
from plotting.batch_scatter_export import save_scatter_exports

BATCH_SUMMARY_FIELDS = [
    "date",
    "sample",
    "sample_path",
    "n_files_total",
    "n_files_excluded",
    "excluded_files",
    "excluded_reasons",
    "n_events",
    "png_path",
    "svg_path",
    "events_pkl_path",
    "status",
    "error_message",
]


def build_plot_basename(date_name: str, sample_name: str) -> str:
    safe_date = re.sub(r'[<>:"/\\|?*]', "_", str(date_name))
    safe_sample = re.sub(r'[<>:"/\\|?*]', "_", str(sample_name))
    return f"{safe_date}_{safe_sample}_Scatterplot"


def discover_sample_dirs(root: str | Path) -> list[tuple[str, str, Path]]:
    root_path = Path(root)
    if not root_path.is_dir():
        return []

    samples: list[tuple[str, str, Path]] = []
    for date_dir in sorted(root_path.iterdir(), key=lambda p: p.name.lower()):
        if not date_dir.is_dir():
            continue
        if date_dir.name.lower() == "results":
            continue
        for sample_dir in sorted(date_dir.iterdir(), key=lambda p: p.name.lower()):
            if not sample_dir.is_dir():
                continue
            log_files = sorted(sample_dir.glob("*.log"))
            if log_files:
                samples.append((date_dir.name, sample_dir.name, sample_dir))
    return samples


def _cleanup_dataset(dataset) -> None:
    if dataset is None:
        return
    if hasattr(dataset, "cleanup_temp_files"):
        dataset.cleanup_temp_files()


def _empty_report_row(
    date_name: str,
    sample_name: str,
    sample_path: Path,
    *,
    status: str,
    error_message: str = "",
    n_files_total: int = 0,
    n_files_excluded: int = 0,
    excluded_files: str = "",
    excluded_reasons: str = "",
    n_events: int = 0,
    png_path: str = "",
    svg_path: str = "",
    events_pkl_path: str = "",
) -> dict:
    return {
        "date": date_name,
        "sample": sample_name,
        "sample_path": str(sample_path),
        "n_files_total": n_files_total,
        "n_files_excluded": n_files_excluded,
        "excluded_files": excluded_files,
        "excluded_reasons": excluded_reasons,
        "n_events": n_events,
        "png_path": png_path,
        "svg_path": svg_path,
        "events_pkl_path": events_pkl_path,
        "status": status,
        "error_message": error_message,
    }


def write_batch_summary_csv(rows: list[dict], csv_path: str | Path) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BATCH_SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in BATCH_SUMMARY_FIELDS})


def process_sample(
    sample_path: Path,
    date_name: str,
    sample_name: str,
    params: dict,
    results_dir: Path,
    *,
    log_fn=None,
    cancel_check=None,
) -> dict:
    if cancel_check and cancel_check():
        return _empty_report_row(
            date_name,
            sample_name,
            sample_path,
            status="cancelled",
            error_message="Batch cancelled",
        )

    log_files = sorted(str(p) for p in sample_path.glob("*.log"))
    if not log_files:
        return _empty_report_row(
            date_name,
            sample_name,
            sample_path,
            status="skipped",
            error_message="No .log files found",
        )

    full_data = None
    active_data = None
    try:
        if log_fn:
            log_fn(f"Loading {len(log_files)} file(s) from {sample_path}")

        full_data = loadFilesParallel(
            log_files,
            verbose=False,
            cores=0,
        )

        processing = params["processing"]
        full_data.resampleDecimate(
            decimationFactor=int(processing["decimationFactor"]),
            f_pass_kHz=float(processing["f_pass_kHz"]),
            n_pad=int(processing.get("n_pad", 2)),
            verbose=False,
            cores=0,
        )

        if cancel_check and cancel_check():
            return _empty_report_row(
                date_name,
                sample_name,
                sample_path,
                status="cancelled",
                error_message="Batch cancelled",
                n_files_total=len(log_files),
            )

        if log_fn:
            log_fn("Running baseline QC")

        qc_result = run_baseline_qc(
            pyporedata=full_data,
            negative_threshold=float(params["qc"]["negative_threshold"]),
            mean_threshold=float(params["qc"]["mean_threshold"]),
            std_threshold=float(params["qc"]["std_threshold"]),
        )

        excluded_paths: list[str] = []
        excluded_reasons: list[str] = []
        active_indices: list[int] = []
        for item in qc_result.get("file_results", []):
            if item.get("is_flagged"):
                excluded_paths.append(str(item.get("file_path", "")))
                reason = str(item.get("reason", "") or "flagged")
                severity = item.get("severity")
                if severity:
                    reason = f"{severity}: {reason}"
                excluded_reasons.append(reason)
            else:
                active_indices.append(int(item["index"]))

        excluded_joined = ";".join(excluded_paths)
        reasons_joined = ";".join(excluded_reasons)
        basename = build_plot_basename(date_name, sample_name)
        png_path = results_dir / f"{basename}.png"
        svg_path = results_dir / f"{basename}.svg"

        if not active_indices:
            if log_fn:
                log_fn("No active files after QC; exporting empty scatter")
            plot_settings = dict(params.get("scatter_plot", {}))
            plot_settings["title"] = f"{date_name} / {sample_name} (no active files)"
            save_scatter_exports(
                {"x": [], "y": [], "event_indices": []},
                png_path,
                svg_path,
                plot_settings,
            )
            return _empty_report_row(
                date_name,
                sample_name,
                sample_path,
                status="qc_excluded_all",
                n_files_total=len(log_files),
                n_files_excluded=len(excluded_paths),
                excluded_files=excluded_joined,
                excluded_reasons=reasons_joined,
                n_events=0,
                png_path=str(png_path),
                svg_path=str(svg_path),
            )

        active_data = extract_active_pyporedata_by_indices(full_data, active_indices)
        if active_data is None:
            raise ValueError("Could not build active dataset after QC")

        active_data.resampleDecimate(
            decimationFactor=int(processing["decimationFactor"]),
            f_pass_kHz=float(processing["f_pass_kHz"]),
            n_pad=int(processing.get("n_pad", 2)),
            verbose=False,
            cores=0,
        )

        if cancel_check and cancel_check():
            return _empty_report_row(
                date_name,
                sample_name,
                sample_path,
                status="cancelled",
                error_message="Batch cancelled",
                n_files_total=len(log_files),
                n_files_excluded=len(excluded_paths),
                excluded_files=excluded_joined,
                excluded_reasons=reasons_joined,
            )

        if log_fn:
            log_fn("Running event detection")

        detection = params["detection"]
        events = active_data.findEvents(
            deviation_sigma=float(detection["deviation_sigma"]),
            min_blockage_ratio=float(detection["min_blockage_ratio"]),
            min_spacing=float(detection["min_spacing"]),
            min_duration=float(detection["min_duration"]),
            max_duration=float(detection["max_duration"]),
            baseline_min=float(detection["baseline_min"]),
            f_pass_kHz=float(detection["f_pass_kHz"]),
            SSA_Method=bool(detection["SSA_Method"]),
            SSA_limit=float(detection["SSA_limit"]),
            show_plots=False,
            verbose=False,
            step_plots_dir=results_dir if bool(detection.get("save_event_steps", False)) else None,
            step_plots_prefix=basename,
            event_end_first_above=bool(detection.get("event_end_first_above", False)),
            refine_edges_above_threshold=bool(
                detection.get("refine_edges_above_threshold", False)
            ),
            ssa_edge_method=str(detection.get("ssa_edge_method", "ssa")),
            ssa_edge_strength=float(detection.get("ssa_edge_strength", 2.0)),
            scatter_threshold_percent=float(
                detection.get("scatter_threshold_percent", 0.05)
            ),
            scatter_max_points_per_event=int(
                detection.get("scatter_max_points_per_event", 10)
            ),
            scatter_ignore_edge_points=int(
                detection.get("scatter_ignore_edge_points", 32)
            ),
            scatter_ddy_thresh=float(detection.get("scatter_ddy_thresh", 0.0)),
        )

        scatter_cfg = params.get("scatter_data", {})
        scatter_data = events.get_scatter_data(
            threshold_percent=float(scatter_cfg.get("threshold_percent", 0.05)),
            max_points_per_event=int(scatter_cfg.get("max_points_per_event", 10)),
            ignore_edge_points=int(scatter_cfg.get("ignore_edge_points", 32)),
            ddy_thresh=float(scatter_cfg.get("ddy_thresh", 0.0)),
        )

        plot_settings = dict(params.get("scatter_plot", {}))
        plot_settings["title"] = f"{date_name} / {sample_name}"
        save_scatter_exports(scatter_data, png_path, svg_path, plot_settings)

        events_pkl_path = ""
        if bool(params.get("save_events_pkl", False)):
            try:
                if not getattr(events, "file_list", None):
                    events.file_list = list(log_files)
                saved_path = save_events_for_source_files(events, log_files)
                if saved_path is None:
                    raise OSError(
                        f"Could not resolve sample folder for {sample_path}"
                    )
                events_pkl_path = str(saved_path)
                if log_fn:
                    log_fn(f"Saved events to {events_pkl_path}")
            except Exception as exc:
                if log_fn:
                    log_fn(f"Failed to save events pickle: {exc}")
        elif log_fn:
            log_fn("Skipped events pickle (save_events_pkl is off)")

        n_events = len(events)
        if log_fn:
            log_fn(f"Finished sample with {n_events} events")

        return _empty_report_row(
            date_name,
            sample_name,
            sample_path,
            status="ok",
            n_files_total=len(log_files),
            n_files_excluded=len(excluded_paths),
            excluded_files=excluded_joined,
            excluded_reasons=reasons_joined,
            n_events=n_events,
            png_path=str(png_path),
            svg_path=str(svg_path),
            events_pkl_path=events_pkl_path,
        )
    except Exception as exc:
        return _empty_report_row(
            date_name,
            sample_name,
            sample_path,
            status="error",
            error_message=str(exc),
            n_files_total=len(log_files),
        )
    finally:
        _cleanup_dataset(active_data)
        _cleanup_dataset(full_data)
        active_data = None
        full_data = None
        gc.collect()
