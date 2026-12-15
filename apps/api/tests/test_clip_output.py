"""Finished clips land in output/<source-name>/<YYYY-MM-DD>/."""

import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.services.clip_output import (
    place_finished_clip,
    remove_organized_clips,
    sanitize_source_name,
)
from app.services.media import inspect_media, render_vertical


needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="FFmpeg and FFprobe are required to export a clip",
)


def _finished(tmp_path: Path, name: str = "clip-farm-vertical.mp4") -> Path:
    path = tmp_path / "scratch" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"render")
    return path


def test_a_finished_clip_lands_in_a_source_and_date_folder(tmp_path) -> None:
    finished = _finished(tmp_path)
    source = tmp_path / "originals" / "landscape.mp4"
    source.parent.mkdir()
    source.write_bytes(b"original")

    placed = place_finished_clip(
        finished,
        source_name="Monday pulls",
        filename="clip-farm-vertical.mp4",
        root=tmp_path / "output",
        when=datetime(2026, 12, 15, 18, 0, tzinfo=timezone.utc),
    )

    assert placed == (
        tmp_path / "output" / "Monday-pulls" / "2026-12-15" / "clip-farm-vertical.mp4"
    ).resolve()
    assert placed.read_bytes() == b"render"
    assert not finished.exists()
    assert source.read_bytes() == b"original"


def test_an_explicit_output_path_is_not_rewritten(tmp_path) -> None:
    finished = _finished(tmp_path)
    explicit = tmp_path / "chosen" / "exact.mp4"

    placed = place_finished_clip(
        finished,
        source_name="Monday pulls",
        filename="clip-farm-vertical.mp4",
        root=tmp_path / "output",
        when=datetime(2026, 12, 15, tzinfo=timezone.utc),
        explicit=explicit,
    )

    assert placed == explicit.resolve()
    assert explicit.read_bytes() == b"render"
    assert not (tmp_path / "output").exists()


def test_the_date_folder_is_the_utc_day(tmp_path) -> None:
    eastern = timezone(timedelta(hours=-5))
    placed = place_finished_clip(
        _finished(tmp_path),
        source_name="evening",
        filename="clip-farm-vertical.mp4",
        root=tmp_path / "output",
        # 8pm in New York is already the next UTC day.
        when=datetime(2026, 12, 15, 20, 0, tzinfo=eastern),
    )

    assert placed.parent.name == "2026-12-16"


def test_a_second_render_the_same_day_does_not_replace_the_first(tmp_path) -> None:
    root = tmp_path / "output"
    when = datetime(2026, 12, 15, tzinfo=timezone.utc)
    first = place_finished_clip(
        _finished(tmp_path),
        source_name="Monday",
        filename="clip-farm-vertical.mp4",
        root=root,
        when=when,
        disambiguator="aaaaaaaa-1111",
    )
    second = place_finished_clip(
        _finished(tmp_path, "again.mp4"),
        source_name="Monday",
        filename="clip-farm-vertical.mp4",
        root=root,
        when=when,
        disambiguator="bbbbbbbb-2222",
    )

    assert first.name == "clip-farm-vertical.mp4"
    assert second.name == "clip-farm-vertical-bbbbbbbb.mp4"
    assert first.read_bytes() == b"render"
    assert second.read_bytes() == b"render"


def test_a_source_name_cannot_escape_the_output_root(tmp_path) -> None:
    placed = place_finished_clip(
        _finished(tmp_path),
        source_name="../../etc/passwd",
        filename="clip-farm-vertical.mp4",
        root=tmp_path / "output",
        when=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    assert sanitize_source_name("../../etc/passwd") == "etc-passwd"
    assert placed.is_relative_to(tmp_path / "output")
    assert placed.parent.parent.name == "etc-passwd"


def test_cleanup_removes_organized_clips_and_leaves_other_files(tmp_path) -> None:
    output_root = tmp_path / "output"
    finished = output_root / "clip" / "2026-12-15" / "clip-farm-vertical.mp4"
    finished.parent.mkdir(parents=True)
    finished.write_bytes(b"render")
    source = tmp_path / "projects" / "clip" / "source.mp4"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original")

    remove_organized_clips([finished, source], output_root=output_root)

    assert not finished.exists()
    assert not (output_root / "clip").exists()
    assert output_root.is_dir()
    assert source.read_bytes() == b"original"


def _landscape(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x2244aa:size=320x180:rate=30:duration=0.4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def _display_aspect(path: Path) -> str:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=display_aspect_ratio,sample_aspect_ratio",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return stream.get("display_aspect_ratio") or ""


@needs_ffmpeg
@pytest.mark.parametrize("layout", ["fit_background", "smart_crop"])
def test_a_landscape_source_exports_vertical_without_touching_the_original(
    tmp_path, layout: str
) -> None:
    source = tmp_path / "originals" / "landscape.mp4"
    _landscape(source)
    original = source.read_bytes()
    scratch = tmp_path / "scratch" / "clip-farm-vertical.mp4"

    render_vertical(
        source=source,
        output=scratch,
        temp_dir=tmp_path / "scratch",
        layout=layout,
        start_ms=0,
        end_ms=400,
        crop_center_x=50,
        caption_segments=[],
        captions_enabled=False,
        caption_style="bold",
        caption_position="bottom",
        image_overlays=[],
    )
    placed = place_finished_clip(
        scratch,
        source_name="landscape",
        filename="clip-farm-vertical.mp4",
        root=tmp_path / "output",
        when=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    metadata = inspect_media(placed)
    assert (metadata["width"], metadata["height"]) == (1080, 1920)
    assert _display_aspect(placed) == "9:16"
    assert source.read_bytes() == original
    assert placed.parent == (tmp_path / "output" / "landscape" / "2026-12-15").resolve()
