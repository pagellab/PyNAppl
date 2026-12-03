"""Save and load ``EventContainer`` pickles next to source measurement folders."""

from __future__ import annotations

__author__ = "Michael Götze, Wesley Pietsch"
__maintainer__ = "Michael Götze, Wesley Pietsch"
__contributors__ = "Frederic Rupprecht"
__email__ = "m.goetze@fu-berlin.de"
__status__ = "Development"


import json
import os
import re
import time
from pathlib import Path

from data_processing.event import EventContainer

EVENTS_PKL_SUFFIX = "_Events.pkl"
_DEBUG_LOG_PATH = Path(__file__).resolve().parents[1] / "debug-1b28bf.log"


def _agent_log(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    # region agent log
    try:
        payload = {
            "sessionId": "1b28bf",
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000),
        }
        with _DEBUG_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
    except OSError:
        pass
    # endregion


def events_pkl_filename_for_directory(directory: str | Path) -> str:
    """Build ``{folder_name}_Events.pkl`` for the given source folder."""
    folder_name = Path(directory).name or "events"
    safe_name = re.sub(r'[<>:"/\\|?*]', "_", str(folder_name))
    return f"{safe_name}{EVENTS_PKL_SUFFIX}"


def source_directory_from_paths(file_paths: list[str | Path]) -> Path | None:
    """Return the directory where event pickles should be stored."""
    if not file_paths:
        return None

    parents = {Path(p).resolve().parent for p in file_paths}
    if len(parents) == 1:
        return parents.pop()

    try:
        return Path(os.path.commonpath([str(p) for p in parents]))
    except ValueError:
        return Path(file_paths[0]).resolve().parent


def events_pkl_path(directory: str | Path, filename: str | None = None) -> Path:
    if filename is None:
        filename = events_pkl_filename_for_directory(directory)
    return Path(directory) / filename


def load_events_pkl(path: str | Path) -> EventContainer:
    return EventContainer.from_file(str(path))


def save_events_to_directory(
    events: EventContainer,
    directory: str | Path,
    *,
    filename: str | None = None,
) -> Path:
    """Persist events as ``{folder_name}_Events.pkl`` inside ``directory``."""
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = events_pkl_path(target_dir, filename=filename)
    _agent_log(
        "C",
        "event_persistence.save_events_to_directory",
        "saving events pickle",
        {"directory": str(target_dir), "target_path": str(target_path)},
    )
    events.save_to_file(str(target_path))
    return target_path


def save_events_for_source_files(
    events: EventContainer,
    source_files: list[str | Path],
    *,
    filename: str | None = None,
) -> Path | None:
    """Save events next to the folder that contained ``source_files``."""
    directory = source_directory_from_paths(source_files)
    if directory is None:
        _agent_log(
            "B",
            "event_persistence.save_events_for_source_files",
            "no source directory resolved",
            {"n_source_files": len(source_files)},
        )
        return None
    return save_events_to_directory(events, directory, filename=filename)
