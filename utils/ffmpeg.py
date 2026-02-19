from __future__ import annotations

import json
import shlex
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence


class FFmpegError(RuntimeError):
    """Raised when ffmpeg/ffprobe fails."""


def command_to_string(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def _parse_fps(raw_fps: str | None) -> float:
    if not raw_fps:
        return 0.0
    try:
        return float(Fraction(raw_fps))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def probe(input_path: str) -> dict[str, Any]:
    path = Path(input_path)
    if not path.exists() or not path.is_file():
        raise FFmpegError(f"Input file does not exist: {input_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(path),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        raise FFmpegError(f"Failed to run ffprobe: {exc}") from exc

    if proc.returncode != 0:
        message = proc.stderr.strip() or proc.stdout.strip() or "Unknown ffprobe error"
        raise FFmpegError(f"ffprobe failed: {message}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"ffprobe returned invalid JSON: {exc}") from exc

    video_stream = None
    for stream in payload.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break

    if video_stream is None:
        raise FFmpegError("No video stream found in input file")

    fps = _parse_fps(video_stream.get("avg_frame_rate"))
    if fps <= 0:
        fps = _parse_fps(video_stream.get("r_frame_rate"))

    duration = float(payload.get("format", {}).get("duration") or 0.0)
    pix_fmt = str(video_stream.get("pix_fmt") or "")

    return {
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "fps": fps,
        "duration": duration,
        "duration_hms": _format_duration(duration),
        "codec": str(video_stream.get("codec_name") or "unknown"),
        "pix_fmt": pix_fmt,
        "is_grayscale": pix_fmt.startswith("gray") or pix_fmt.startswith("monow"),
        "raw": payload,
    }


def video_codec_args(codec: str, quality: int, preset: str) -> list[str]:
    codec = codec.lower()
    if codec == "h264":
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(int(quality))]
    if codec == "h265":
        return ["-c:v", "libx265", "-preset", preset, "-crf", str(int(quality))]
    if codec == "prores":
        return [
            "-c:v",
            "prores_ks",
            "-profile:v",
            "3",
            "-vendor",
            "apl0",
            "-pix_fmt",
            "yuv422p10le",
        ]
    raise ValueError(f"Unsupported codec: {codec}")


def build_encode_cmd(
    *,
    input_path: str,
    filter_complex: str,
    output_path: str,
    codec: str,
    quality: int,
    preset: str,
    output_fps: float | None,
    duration: float | None,
    map_label: str = "[out]",
    copy_audio: bool = True,
) -> list[str]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        input_path,
        "-filter_complex",
        filter_complex,
        "-map",
        map_label,
    ]

    if copy_audio:
        cmd.extend(["-map", "0:a?", "-c:a", "copy"])
    else:
        cmd.append("-an")

    if output_fps and output_fps > 0:
        cmd.extend(["-r", f"{output_fps:.6f}".rstrip("0").rstrip(".")])

    if duration and duration > 0:
        cmd.extend(["-t", f"{duration:.3f}".rstrip("0").rstrip(".")])

    cmd.extend(video_codec_args(codec=codec, quality=quality, preset=preset))
    cmd.append(output_path)
    return cmd


def run(cmd: Sequence[str], *, dry_run: bool = False, verbose: bool = False) -> None:
    pretty = command_to_string(cmd)
    if verbose or dry_run:
        print(pretty)

    if dry_run:
        return

    try:
        proc = subprocess.run(list(cmd), capture_output=True, text=True)
    except OSError as exc:
        raise FFmpegError(f"Failed to run ffmpeg command: {exc}") from exc

    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip() or "Unknown ffmpeg error"
        raise FFmpegError(stderr)
