"""Where a finished Render is stored.

Source Videos stay in the project directory they were imported into. A Render
is moved here only after it has been validated, into
``<output root>/<source-name>/<YYYY-MM-DD>/``. The day is UTC, matching the
timestamps stored on the Render.

A caller that already chose an exact file passes it as ``explicit``. That path
is created if needed and used unchanged — it is not rewritten into the dated
layout.
"""

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sanitize_source_name(name: str) -> str:
    """A source title safe to use as one directory name.

    Slashes, ``..``, and other path characters collapse to hyphens, so a title
    cannot escape the output root.
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    return cleaned[:80] or "clip"


def output_root_from_settings(settings: object) -> Path:
    """The directory dated clip folders live under.

    Real settings expose ``output_dir`` (``data/output``). Tests that only stub
    a media directory still get a sibling ``output`` folder rather than failing.
    """
    configured = getattr(settings, "output_dir", None)
    if configured:
        return Path(configured)
    data_dir = getattr(settings, "data_dir", None)
    if data_dir:
        return Path(data_dir) / "output"
    for name in ("batches_dir", "projects_dir"):
        directory = getattr(settings, name, None)
        if directory:
            return Path(directory).parent / "output"
    return Path("output")


def _as_utc(when: datetime | None) -> datetime:
    moment = when or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def clip_output_directory(
    source_name: str, root: Path, when: datetime | None = None
) -> Path:
    """``root/<source-name>/<YYYY-MM-DD>/`` for one source on one UTC day."""
    day = _as_utc(when).strftime("%Y-%m-%d")
    return root / sanitize_source_name(source_name) / day


def _unique_destination(directory: Path, filename: str, disambiguator: str) -> Path:
    """A file in ``directory`` that does not replace an existing Render."""
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    suffix = Path(filename).suffix
    stem = Path(filename).stem
    token = sanitize_source_name(disambiguator)[:8] or "2"
    candidate = directory / f"{stem}-{token}{suffix}"
    index = 2
    while candidate.exists():
        candidate = directory / f"{stem}-{token}-{index}{suffix}"
        index += 1
    return candidate


def place_finished_clip(
    finished: Path,
    *,
    source_name: str,
    filename: str,
    root: Path,
    when: datetime | None = None,
    explicit: Path | None = None,
    disambiguator: str = "",
) -> Path:
    """Move one finished Render into its folder and return the path stored.

    Only ``finished`` is moved. The Source Video is not a parameter and is
    left where the import wrote it.
    """
    if explicit is not None:
        destination = explicit
    else:
        directory = clip_output_directory(source_name, root, when)
        destination = _unique_destination(directory, filename, disambiguator)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_file = finished.resolve()
    target = destination.resolve()
    if source_file != target:
        shutil.move(source_file, target)
    return target


def remove_organized_clips(paths: list[Path], *, output_root: Path) -> None:
    """Delete finished clips under ``output_root`` and prune empty dated folders.

    Paths outside that root are ignored, so a Source Video or any other file
    handed in by mistake stays on disk. The output root itself is kept.
    """
    root = output_root.resolve()
    for path in paths:
        try:
            resolved = Path(path).resolve()
        except OSError:
            continue
        if resolved == root or root not in resolved.parents:
            continue
        Path(path).unlink(missing_ok=True)
        parent = resolved.parent
        while parent != root and root in parent.parents:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
