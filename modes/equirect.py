from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils import ffmpeg
from utils.projection import compute_remap_luts, infer_vfov

FILL_BORDER_MODES = {
    "black": cv2.BORDER_CONSTANT,
    "mirror": cv2.BORDER_REFLECT_101,
    "tile": cv2.BORDER_WRAP,
    "stretch": cv2.BORDER_REPLICATE,
}


def parse_resolution(value: str) -> tuple[int, int]:
    text = value.lower().strip()
    if "x" not in text:
        raise ValueError("Resolution must be in WIDTHxHEIGHT format, e.g. 4096x2048")
    w_text, h_text = text.split("x", 1)
    width = int(w_text)
    height = int(h_text)
    if width <= 0 or height <= 0:
        raise ValueError("Resolution values must be positive")
    return width, height


def preview_resolution(width: int, height: int, max_width: int = 960) -> tuple[int, int]:
    if width <= max_width:
        return width, height
    scale = max_width / float(width)
    out_h = int(round(height * scale))
    if out_h % 2:
        out_h += 1
    return max_width, max(2, out_h)


def _codec_args(codec: str, quality: int, preset: str) -> list[str]:
    return ffmpeg.video_codec_args(codec=codec, quality=quality, preset=preset)


def _stereo_decode_filter(args: Any, source_fps: float) -> str:
    method = str(args.stereo_method)
    if method == "rgb":
        left = str(args.left_channels)
        right = str(args.right_channels)
        return (
            "format=rgb24,split=2[left_src][right_src];"
            f"[left_src]colorchannelmixer=rr={1 if 'r' in left else 0}:gg={1 if 'g' in left else 0}:bb={1 if 'b' in left else 0}[left];"
            f"[right_src]colorchannelmixer=rr={1 if 'r' in right else 0}:gg={1 if 'g' in right else 0}:bb={1 if 'b' in right else 0}[right];"
            "[left][right]hstack[out]"
        )

    delay_frames = int(args.delay)
    if getattr(args, "delay_ms", None) is not None:
        delay_frames = max(1, int(round(float(args.delay_ms) / 1000.0 * source_fps)))

    return (
        "format=rgb24,split=2[cur][delay_src];"
        f"[delay_src]tpad=start={delay_frames}:start_mode=clone[delayed];"
        "[cur][delayed]hstack[out]"
    )


def _build_decode_cmd(
    *,
    input_path: str,
    fps: float,
    duration: float | None,
    stereo: bool,
    stereo_filter: str | None,
) -> list[str]:
    cmd = ["ffmpeg", "-v", "error", "-i", input_path]

    if duration and duration > 0:
        cmd.extend(["-t", f"{duration:.3f}".rstrip("0").rstrip(".")])

    if stereo:
        if not stereo_filter:
            raise ValueError("Missing stereo filter")
        cmd.extend(["-filter_complex", stereo_filter, "-map", "[out]"])
    elif fps > 0:
        fps_text = f"{fps:.6f}".rstrip("0").rstrip(".")
        cmd.extend(["-vf", f"fps={fps_text}"])

    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-an", "pipe:1"])
    return cmd


def _build_encode_cmd(
    *,
    out_w: int,
    out_h: int,
    fps: float,
    output_path: str,
    codec: str,
    quality: int,
    preset: str,
) -> list[str]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.6f}".rstrip("0").rstrip("."),
        "-i",
        "pipe:0",
    ]
    cmd.extend(_codec_args(codec=codec, quality=quality, preset=preset))
    cmd.extend(["-an", output_path])
    return cmd


def process(
    args: Any,
    probe_data: dict[str, Any],
    *,
    output_path: str,
    is_preview: bool,
    output_fps: float,
    duration: float | None,
    codec: str,
    quality: int,
    preset: str,
    dry_run: bool,
    verbose: bool,
) -> dict[str, Any]:
    src_w = int(probe_data["width"])
    src_h = int(probe_data["height"])

    target_w, target_h = parse_resolution(str(args.resolution))
    if is_preview:
        target_w, target_h = preview_resolution(target_w, target_h)

    stereo = bool(getattr(args, "stereo", False))
    decode_w = src_w * 2 if stereo else src_w

    vfov = float(args.vfov) if args.vfov is not None else infer_vfov(float(args.fov), src_w, src_h)

    map_x, map_y, _ = compute_remap_luts(
        target_w,
        target_h,
        float(args.fov),
        vfov,
        float(args.yaw),
        float(args.pitch),
        float(args.roll),
        src_w,
        src_h,
    )

    border_mode = FILL_BORDER_MODES[str(args.fill)]

    stereo_filter = _stereo_decode_filter(args, float(probe_data.get("fps") or 0.0)) if stereo else None
    decode_cmd = _build_decode_cmd(
        input_path=str(args.input),
        fps=output_fps,
        duration=duration,
        stereo=stereo,
        stereo_filter=stereo_filter,
    )

    out_w = target_w * 2 if stereo else target_w
    out_h = target_h
    encode_cmd = _build_encode_cmd(
        out_w=out_w,
        out_h=out_h,
        fps=output_fps,
        output_path=output_path,
        codec=codec,
        quality=quality,
        preset=preset,
    )

    decode_str = ffmpeg.command_to_string(decode_cmd)
    encode_str = ffmpeg.command_to_string(encode_cmd)

    if verbose or dry_run:
        print(decode_str)
        print(encode_str)

    if dry_run:
        return {
            "decode_cmd": decode_str,
            "encode_cmd": encode_str,
            "output_width": out_w,
            "output_height": out_h,
        }

    decode_proc = subprocess.Popen(
        decode_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    encode_proc = subprocess.Popen(
        encode_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if decode_proc.stdout is None or encode_proc.stdin is None:
        raise ffmpeg.FFmpegError("Failed to open FFmpeg pipes for equirect mode")

    frame_size = decode_w * src_h * 3

    try:
        while True:
            raw = decode_proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape(src_h, decode_w, 3)

            if stereo:
                left = frame[:, :src_w, :]
                right = frame[:, src_w:, :]

                left_out = cv2.remap(left, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border_mode)
                right_out = cv2.remap(right, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border_mode)
                output = np.hstack((left_out, right_out))
            else:
                output = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=border_mode)

            encode_proc.stdin.write(output.tobytes())
    finally:
        try:
            encode_proc.stdin.close()
        except Exception:
            pass

    decode_rc = decode_proc.wait()
    encode_rc = encode_proc.wait()

    decode_err = ""
    encode_err = ""
    if decode_proc.stderr is not None:
        decode_err = decode_proc.stderr.read().decode("utf-8", errors="replace").strip()
    if encode_proc.stderr is not None:
        encode_err = encode_proc.stderr.read().decode("utf-8", errors="replace").strip()

    if decode_rc != 0:
        raise ffmpeg.FFmpegError(f"Equirect decode failed: {decode_err or 'Unknown FFmpeg decode error'}")
    if encode_rc != 0:
        raise ffmpeg.FFmpegError(f"Equirect encode failed: {encode_err or 'Unknown FFmpeg encode error'}")

    return {
        "decode_cmd": decode_str,
        "encode_cmd": encode_str,
        "output_width": out_w,
        "output_height": out_h,
    }
