from __future__ import annotations

from pathlib import Path
from typing import Sequence

from utils import ffmpeg


def _remux_with_metadata(
    video_path: str,
    metadata_pairs: Sequence[tuple[str, str]],
    *,
    dry_run: bool,
    verbose: bool,
) -> str:
    source = Path(video_path)
    temp = source.with_name(f"{source.stem}.metadata_tmp{source.suffix}")

    cmd: list[str] = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(source),
        "-map",
        "0",
        "-c",
        "copy",
    ]

    for key, value in metadata_pairs:
        cmd.extend(["-metadata:s:v:0", f"{key}={value}"])

    cmd.append(str(temp))

    ffmpeg.run(cmd, dry_run=dry_run, verbose=verbose)

    if dry_run:
        return ffmpeg.command_to_string(cmd)

    if not temp.exists():
        raise ffmpeg.FFmpegError("Metadata remux did not produce an output file")

    try:
        temp.replace(source)
    except Exception as exc:
        raise ffmpeg.FFmpegError(f"Failed to finalize metadata remux: {exc}") from exc

    return ffmpeg.command_to_string(cmd)


def inject_stereo_metadata(video_path: str, layout: str, *, dry_run: bool = False, verbose: bool = False) -> str:
    token = str(layout).lower()
    if token == "sbs":
        stereo_mode = "left_right"
    elif token == "tb":
        stereo_mode = "top_bottom"
    else:
        raise ValueError(f"Unsupported stereo metadata layout: {layout}")

    return _remux_with_metadata(
        video_path,
        (("stereo_mode", stereo_mode),),
        dry_run=dry_run,
        verbose=verbose,
    )


def inject_spherical_metadata(video_path: str, *, dry_run: bool = False, verbose: bool = False) -> str:
    return _remux_with_metadata(
        video_path,
        (("spherical_mapping", "equirectangular"),),
        dry_run=dry_run,
        verbose=verbose,
    )
