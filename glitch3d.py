from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from modes import equirect, rgb, temporal
from utils import export, ffmpeg, metadata

PREVIEW_MAX_WIDTH = 960
PREVIEW_CRF = 23
PREVIEW_PRESET = "ultrafast"
FULL_PRESET = "slow"


@dataclass
class RenderRecord:
    kind: str
    path: Path
    commands: list[str]
    width: int
    height: int


def parse_resolution(value: str) -> tuple[int, int]:
    text = value.lower().strip()
    if "x" not in text:
        raise ValueError("Resolution must be WIDTHxHEIGHT (e.g. 3840x1080)")
    width_text, height_text = text.split("x", 1)
    width = int(width_text)
    height = int(height_text)
    if width <= 0 or height <= 0:
        raise ValueError("Resolution must contain positive integers")
    return width, height


def preview_dimensions(width: int, height: int) -> tuple[int, int]:
    if width <= PREVIEW_MAX_WIDTH:
        return width, height
    scale = PREVIEW_MAX_WIDTH / float(width)
    out_h = int(round(height * scale))
    if out_h % 2:
        out_h += 1
    return PREVIEW_MAX_WIDTH, max(out_h, 2)


def render_targets(args: argparse.Namespace, paths: dict[str, Any]) -> list[tuple[str, Path, bool]]:
    targets: list[tuple[str, Path, bool]] = []
    if not args.no_preview:
        targets.append(("preview", Path(paths["preview"]), True))
    if not args.preview_only:
        targets.append(("full", Path(paths["full"]), False))
    return targets


def _estimate_packed_dimensions(
    *,
    per_eye_width: int,
    per_eye_height: int,
    layout: str,
    half: bool,
) -> tuple[int, int]:
    if layout == "sbs":
        return (per_eye_width if half else per_eye_width * 2, per_eye_height)
    if layout == "tb":
        return (per_eye_width, per_eye_height if half else per_eye_height * 2)
    return per_eye_width, per_eye_height


def _append_scale(filter_complex: str, current_label: str, width: int, height: int, next_label: str) -> tuple[str, str]:
    segment = f"[{current_label}]scale={width}:{height}[{next_label}]"
    if filter_complex:
        filter_complex = f"{filter_complex};{segment}"
    else:
        filter_complex = segment
    return filter_complex, next_label


def _append_preview_scale(filter_complex: str, current_label: str, next_label: str) -> tuple[str, str]:
    segment = f"[{current_label}]scale='if(gt(iw,{PREVIEW_MAX_WIDTH}),{PREVIEW_MAX_WIDTH},iw)':-2[{next_label}]"
    if filter_complex:
        filter_complex = f"{filter_complex};{segment}"
    else:
        filter_complex = segment
    return filter_complex, next_label


def build_ffmpeg_filter(
    args: argparse.Namespace,
    probe_data: dict[str, Any],
    *,
    is_preview: bool,
    delay_frames: int | None,
) -> tuple[str, str, tuple[int, int]]:
    if args.mode == "rgb":
        filter_complex = rgb.build_filter(args, probe_data, final_label="mode_out")
    elif args.mode == "temporal":
        if delay_frames is None:
            raise ValueError("Internal error: delay_frames must be resolved for temporal mode")
        filter_complex = temporal.build_filter(
            args,
            probe_data,
            delay_frames=delay_frames,
            final_label="mode_out",
        )
    else:
        raise ValueError(f"Unsupported mode for FFmpeg filter rendering: {args.mode}")

    base_w = int(probe_data["width"])
    base_h = int(probe_data["height"])
    if args.resolution:
        base_w, base_h = parse_resolution(args.resolution)

    out_w, out_h = _estimate_packed_dimensions(
        per_eye_width=base_w,
        per_eye_height=base_h,
        layout=args.layout,
        half=bool(args.half),
    )

    current_label = "mode_out"

    if args.resolution:
        filter_complex, current_label = _append_scale(filter_complex, current_label, out_w, out_h, "resized")

    if is_preview:
        filter_complex, current_label = _append_preview_scale(filter_complex, current_label, "preview_out")
        out_w, out_h = preview_dimensions(out_w, out_h)

    map_label = f"[{current_label}]"
    return filter_complex, map_label, (out_w, out_h)


def _validate_args(args: argparse.Namespace) -> None:
    if args.no_preview and args.preview_only:
        raise ValueError("--no-preview and --preview-only cannot be used together")

    if args.preview_duration <= 0:
        raise ValueError("--preview-duration must be greater than 0")

    if args.codec in {"h264", "h265"} and not (0 <= args.quality <= 51):
        raise ValueError("--quality for h264/h265 should be in range 0-51")

    if args.mode in {"rgb", "temporal"} and args.resolution is not None:
        parse_resolution(args.resolution)

    if args.mode == "equirect":
        equirect.parse_resolution(args.resolution)


def _warn_for_input_characteristics(args: argparse.Namespace, probe_data: dict[str, Any], delay_frames: int | None) -> None:
    if args.mode == "rgb" and probe_data.get("is_grayscale"):
        raise ValueError("Input appears to be grayscale; rgb mode needs color channels")

    if args.mode in {"rgb", "temporal"} and args.half:
        width = int(probe_data.get("width") or 0)
        if width and width < 640:
            print("Warning: low source resolution with --half may reduce stereo detail")

    if args.mode == "temporal":
        if delay_frames and delay_frames > 10:
            print("Warning: high delay can introduce strong ghosting")

        if args.delay_ms is not None:
            video_streams = [s for s in probe_data.get("raw", {}).get("streams", []) if s.get("codec_type") == "video"]
            if video_streams:
                stream = video_streams[0]
                if stream.get("avg_frame_rate") != stream.get("r_frame_rate"):
                    print("Warning: variable framerate source detected, --delay-ms uses average fps")


def _assert_not_overwriting(paths: dict[str, Any], targets: list[tuple[str, Path, bool]], write_nfo: bool) -> None:
    to_check = [path for _, path, _ in targets]
    if write_nfo:
        to_check.append(Path(paths["nfo"]))

    for path in to_check:
        if path.exists():
            raise ValueError(f"Refusing to overwrite existing file: {path}")


def _settings_lines(args: argparse.Namespace, delay_frames: int | None, computed_vfov: float | None) -> list[tuple[str, str]]:
    if args.mode == "rgb":
        return [
            ("Left channels", args.left_channels),
            ("Right channels", args.right_channels),
            ("Shift", str(args.shift)),
            ("Convergence", str(args.convergence)),
            ("Layout", args.layout),
            ("Half", "yes" if args.half else "no"),
            ("Resolution override", args.resolution or "none"),
        ]

    if args.mode == "temporal":
        values = [
            ("Delay frames", str(delay_frames or args.delay)),
            ("Delay ms", "none" if args.delay_ms is None else str(args.delay_ms)),
            ("Direction", args.direction),
            ("Blend", str(args.blend)),
            ("Combine RGB", "yes" if args.combine_rgb else "no"),
            ("Layout", args.layout),
            ("Half", "yes" if args.half else "no"),
            ("Resolution override", args.resolution or "none"),
        ]
        if args.combine_rgb:
            values.extend(
                [
                    ("Left channels", args.left_channels),
                    ("Right channels", args.right_channels),
                ]
            )
        return values

    return [
        ("FOV", str(args.fov)),
        ("VFOV", str(computed_vfov if computed_vfov is not None else args.vfov)),
        ("Yaw", str(args.yaw)),
        ("Pitch", str(args.pitch)),
        ("Roll", str(args.roll)),
        ("Fill", args.fill),
        ("Resolution", args.resolution),
        ("Stereo", "yes" if args.stereo else "no"),
        ("Stereo method", args.stereo_method),
    ]


def _build_nfo(
    *,
    args: argparse.Namespace,
    probe_data: dict[str, Any],
    paths: dict[str, Any],
    output_fps: float,
    delay_frames: int | None,
    render_records: list[RenderRecord],
    computed_vfov: float | None,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d")
    source = Path(args.input)

    full_record = next((r for r in render_records if r.kind == "full"), None)
    preview_record = next((r for r in render_records if r.kind == "preview"), None)

    primary_record = full_record or preview_record
    out_resolution = (
        f"{primary_record.width}x{primary_record.height}" if primary_record else "unknown"
    )

    lines: list[str] = []
    lines.append("glitch3d render info")
    lines.append("====================")
    lines.append("")
    lines.append(f"Date:           {now}")
    lines.append(f"Version:        {paths['version_tag']}")
    lines.append(f"Mode:           {args.mode}")
    lines.append("")
    lines.append("Source")
    lines.append("------")
    lines.append(f"File:           {source}")
    lines.append(f"Resolution:     {probe_data['width']}x{probe_data['height']}")
    lines.append(f"FPS:            {probe_data['fps']}")
    lines.append(f"Duration:       {probe_data['duration_hms']}")
    lines.append(f"Codec:          {probe_data['codec']}")
    lines.append("")
    lines.append("Settings")
    lines.append("--------")
    for key, value in _settings_lines(args, delay_frames, computed_vfov):
        lines.append(f"{key + ':':<15} {value}")
    lines.append("")
    lines.append("Output")
    lines.append("------")
    lines.append(f"Full file:      {Path(paths['full']).name if full_record else '(skipped)'}")
    lines.append(f"Preview file:   {Path(paths['preview']).name if preview_record else '(skipped)'}")
    lines.append(f"Resolution:     {out_resolution}")
    lines.append(f"FPS:            {output_fps}")
    lines.append(f"Codec:          {args.codec}")
    lines.append(f"Quality (CRF):  {args.quality}")
    lines.append("")
    lines.append("FFmpeg Command")
    lines.append("--------------")

    for record in render_records:
        lines.append(f"[{record.kind}] {record.path.name}")
        for cmd in record.commands:
            lines.append(cmd)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _run_non_equirect(
    args: argparse.Namespace,
    probe_data: dict[str, Any],
    *,
    output_path: Path,
    is_preview: bool,
    output_fps: float,
    duration: float | None,
    quality: int,
    preset: str,
    delay_frames: int | None,
) -> RenderRecord:
    filter_complex, map_label, (out_w, out_h) = build_ffmpeg_filter(
        args,
        probe_data,
        is_preview=is_preview,
        delay_frames=delay_frames,
    )

    cmd = ffmpeg.build_encode_cmd(
        input_path=str(args.input),
        filter_complex=filter_complex,
        output_path=str(output_path),
        codec=args.codec,
        quality=quality,
        preset=preset,
        output_fps=output_fps,
        duration=duration,
        map_label=map_label,
        copy_audio=True,
    )

    ffmpeg.run(cmd, dry_run=args.dry_run, verbose=args.verbose)

    commands = [ffmpeg.command_to_string(cmd)]
    if args.layout in {"sbs", "tb"}:
        commands.append(
            metadata.inject_stereo_metadata(
                str(output_path),
                args.layout,
                dry_run=args.dry_run,
                verbose=args.verbose,
            )
        )

    return RenderRecord(
        kind="preview" if is_preview else "full",
        path=output_path,
        commands=commands,
        width=out_w,
        height=out_h,
    )


def _run_equirect(
    args: argparse.Namespace,
    probe_data: dict[str, Any],
    *,
    output_path: Path,
    is_preview: bool,
    output_fps: float,
    duration: float | None,
    quality: int,
    preset: str,
) -> RenderRecord:
    result = equirect.process(
        args,
        probe_data,
        output_path=str(output_path),
        is_preview=is_preview,
        output_fps=output_fps,
        duration=duration,
        codec=args.codec,
        quality=quality,
        preset=preset,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )

    commands = [result["decode_cmd"], result["encode_cmd"]]
    commands.append(
        metadata.inject_spherical_metadata(
            str(output_path),
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
    )

    if args.stereo:
        commands.append(
            metadata.inject_stereo_metadata(
                str(output_path),
                "sbs",
                dry_run=args.dry_run,
                verbose=args.verbose,
            )
        )

    return RenderRecord(
        kind="preview" if is_preview else "full",
        path=output_path,
        commands=commands,
        width=int(result["output_width"]),
        height=int(result["output_height"]),
    )


def _add_shared_options(parser: argparse.ArgumentParser, *, supports_resolution: bool) -> None:
    parser.add_argument("-i", "--input", required=True, help="Input video path")
    parser.add_argument("--codec", default="h264", choices=["h264", "h265", "prores"], help="Output codec")
    parser.add_argument("--quality", type=int, default=18, help="CRF for h264/h265")
    parser.add_argument("--fps", type=float, default=None, help="Override output FPS")

    parser.add_argument("--export-dir", default="./Export", help="Export root directory")
    parser.add_argument("--version", type=int, default=None, help="Force version number")
    parser.add_argument("--name", default=None, help="Custom settings slug")
    parser.add_argument("--no-preview", action="store_true", help="Skip preview render")
    parser.add_argument("--preview-only", action="store_true", help="Only render preview")
    parser.add_argument("--preview-duration", type=float, default=10.0, help="Preview duration in seconds")

    parser.add_argument("--verbose", action="store_true", help="Print FFmpeg commands")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and paths, do not execute")

    if supports_resolution:
        parser.add_argument("--resolution", default=None, help="Output resolution WIDTHxHEIGHT")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glitch3d",
        description="Algorithmic stereoscopic / 360 video converter powered by FFmpeg",
    )

    subparsers = parser.add_subparsers(dest="mode", required=True)

    rgb_parser = subparsers.add_parser("rgb", help="RGB channel split stereo")
    _add_shared_options(rgb_parser, supports_resolution=True)
    rgb_parser.add_argument("--left-channels", default="rg", help="Left eye channels (r/g/b combination)")
    rgb_parser.add_argument("--right-channels", default="bg", help="Right eye channels (r/g/b combination)")
    rgb_parser.add_argument("--shift", type=int, default=0, help="Horizontal shift per eye")
    rgb_parser.add_argument("--convergence", type=int, default=0, help="Horizontal convergence offset")
    rgb_parser.add_argument("--layout", default="sbs", choices=["sbs", "tb", "anaglyph"], help="Stereo layout")
    rgb_parser.add_argument("--half", action="store_true", help="Half resolution per eye")

    temporal_parser = subparsers.add_parser("temporal", help="Frame offset stereo")
    _add_shared_options(temporal_parser, supports_resolution=True)
    temporal_parser.add_argument("--delay", type=int, default=1, help="Frame delay")
    temporal_parser.add_argument("--delay-ms", type=float, default=None, help="Delay in milliseconds")
    temporal_parser.add_argument("--direction", default="right", choices=["left", "right"], help="Delayed eye")
    temporal_parser.add_argument("--blend", type=float, default=0.0, help="Blend delayed frame 0..1")
    temporal_parser.add_argument("--layout", default="sbs", choices=["sbs", "tb", "anaglyph"], help="Stereo layout")
    temporal_parser.add_argument("--half", action="store_true", help="Half resolution per eye")
    temporal_parser.add_argument("--combine-rgb", action="store_true", help="Apply RGB split after temporal offset")
    temporal_parser.add_argument("--left-channels", default="rg", help="Left eye channels when --combine-rgb")
    temporal_parser.add_argument("--right-channels", default="bg", help="Right eye channels when --combine-rgb")

    equirect_parser = subparsers.add_parser("equirect", help="2D to 360 equirect projection")
    _add_shared_options(equirect_parser, supports_resolution=False)
    equirect_parser.add_argument("--fov", type=float, default=120.0, help="Horizontal FOV in degrees")
    equirect_parser.add_argument("--vfov", type=float, default=None, help="Vertical FOV (auto if omitted)")
    equirect_parser.add_argument("--yaw", type=float, default=0.0, help="Yaw rotation in degrees")
    equirect_parser.add_argument("--pitch", type=float, default=0.0, help="Pitch rotation in degrees")
    equirect_parser.add_argument("--roll", type=float, default=0.0, help="Roll rotation in degrees")
    equirect_parser.add_argument("--fill", default="black", choices=["black", "mirror", "tile", "stretch"], help="Out-of-bounds fill mode")
    equirect_parser.add_argument("--resolution", default="4096x2048", help="Output resolution WIDTHxHEIGHT")
    equirect_parser.add_argument("--stereo", action="store_true", help="Generate stereoscopic equirect output")
    equirect_parser.add_argument("--stereo-method", default="temporal", choices=["rgb", "temporal"], help="Stereo method for --stereo")
    equirect_parser.add_argument("--left-channels", default="rg", help="Left channels for stereo rgb method")
    equirect_parser.add_argument("--right-channels", default="bg", help="Right channels for stereo rgb method")
    equirect_parser.add_argument("--delay", type=int, default=1, help="Delay for stereo temporal method")
    equirect_parser.add_argument("--delay-ms", type=float, default=None, help="Delay in ms for stereo temporal method")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _validate_args(args)
        probe_data = ffmpeg.probe(args.input)

        delay_frames: int | None = None
        if args.mode == "temporal":
            delay_frames = temporal.resolve_delay_frames(args, float(probe_data.get("fps") or 0.0))

        _warn_for_input_characteristics(args, probe_data, delay_frames)

        slug = export.generate_slug(args.mode, args, delay_frames=delay_frames)
        layout = export.layout_token(args.mode, args)
        paths = export.get_paths(args.export_dir, args.mode, args, slug=slug, layout=layout)
        targets = render_targets(args, paths)

        if not targets:
            raise ValueError("No render target selected; remove --no-preview or --preview-only")

        if not args.dry_run:
            export.ensure_dirs(paths["dir"])
            _assert_not_overwriting(paths, targets, write_nfo=True)

        output_fps = float(args.fps) if args.fps else float(probe_data.get("fps") or 30.0)
        if output_fps <= 0:
            output_fps = 30.0

        records: list[RenderRecord] = []

        for index, (kind, output_path, is_preview) in enumerate(targets, start=1):
            label = "preview" if is_preview else "full quality"
            print(f"[{index}/{len(targets)}] Rendering {label}...")

            preset = PREVIEW_PRESET if is_preview else FULL_PRESET
            quality = PREVIEW_CRF if is_preview else int(args.quality)
            duration = float(args.preview_duration) if is_preview else None

            started = time.perf_counter()
            if args.mode == "equirect":
                record = _run_equirect(
                    args,
                    probe_data,
                    output_path=output_path,
                    is_preview=is_preview,
                    output_fps=output_fps,
                    duration=duration,
                    quality=quality,
                    preset=preset,
                )
            else:
                record = _run_non_equirect(
                    args,
                    probe_data,
                    output_path=output_path,
                    is_preview=is_preview,
                    output_fps=output_fps,
                    duration=duration,
                    quality=quality,
                    preset=preset,
                    delay_frames=delay_frames,
                )

            elapsed = time.perf_counter() - started
            suffix = "dry-run" if args.dry_run else f"done, {elapsed:.1f}s"
            print(f"  -> {output_path}  ({suffix})")
            records.append(record)

        computed_vfov: float | None = None
        if args.mode == "equirect":
            computed_vfov = float(args.vfov) if args.vfov is not None else equirect.infer_vfov(
                float(args.fov),
                int(probe_data["width"]),
                int(probe_data["height"]),
            )

        nfo_content = _build_nfo(
            args=args,
            probe_data=probe_data,
            paths=paths,
            output_fps=output_fps,
            delay_frames=delay_frames,
            render_records=records,
            computed_vfov=computed_vfov,
        )

        if args.dry_run:
            print("\n--- Export paths ---")
            print(f"Preview: {paths['preview']}")
            print(f"Full:    {paths['full']}")
            print(f"NFO:     {paths['nfo']}")
            print("\n--- NFO preview ---")
            print(nfo_content)
            return 0

        export.write_nfo(paths["nfo"], nfo_content)
        print(f"  -> {paths['nfo']}")
        return 0

    except (ValueError, ffmpeg.FFmpegError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
