from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any


def ensure_dirs(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower())
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug or "custom"


def layout_token(mode: str, args: Any) -> str:
    if mode in {"rgb", "temporal"}:
        return str(args.layout)
    if mode == "equirect":
        return "sbs" if getattr(args, "stereo", False) else "erp"
    return "out"


def generate_slug(mode: str, args: Any, *, delay_frames: int | None = None) -> str:
    custom_name = getattr(args, "name", None)
    if custom_name:
        return sanitize_slug(custom_name)

    if mode == "rgb":
        parts = [f"{args.left_channels}-{args.right_channels}"]
        if int(args.shift) != 0:
            parts.append(f"shift{int(args.shift)}")
        if int(args.convergence) != 0:
            parts.append(f"conv{int(args.convergence)}")
        return "_".join(parts)

    if mode == "temporal":
        delay = int(delay_frames if delay_frames is not None else args.delay)
        parts = [f"d{delay}"]

        blend = float(args.blend)
        if blend > 0:
            parts.append(f"blend{int(round(blend * 10)):02d}")

        if args.direction != "right":
            parts.append(args.direction)
        if args.combine_rgb:
            parts.append("rgb")

        return "_".join(parts)

    if mode == "equirect":
        parts = [f"fov{int(round(float(args.fov)))}", sanitize_slug(args.fill)]
        if getattr(args, "stereo", False):
            parts.append(f"stereo-{args.stereo_method}")
        return "_".join(parts)

    return "render"


def _next_version(date_dir: Path, prefix: str) -> int:
    if not date_dir.exists():
        return 1

    pattern = re.compile(rf"^{re.escape(prefix)}_v(\d{{3}})(?:_preview)?\.(?:mp4|nfo)$")
    max_version = 0

    for item in date_dir.iterdir():
        if not item.is_file():
            continue
        match = pattern.match(item.name)
        if match:
            max_version = max(max_version, int(match.group(1)))

    return max_version + 1 if max_version else 1


def get_paths(
    export_dir: str,
    mode: str,
    args: Any,
    *,
    slug: str,
    layout: str,
) -> dict[str, Any]:
    date_stamp = datetime.now().strftime("%y%m%d")
    date_dir = Path(export_dir) / date_stamp
    prefix = f"{date_stamp}_{mode}_{slug}_{layout}"

    if getattr(args, "version", None) is not None:
        version = int(args.version)
    else:
        version = _next_version(date_dir, prefix)

    version_tag = f"v{version:03d}"
    base_name = f"{prefix}_{version_tag}"

    full = date_dir / f"{base_name}.mp4"
    preview = date_dir / f"{base_name}_preview.mp4"
    nfo = date_dir / f"{base_name}.nfo"

    return {
        "date": date_stamp,
        "dir": date_dir,
        "base_name": base_name,
        "version": version,
        "version_tag": version_tag,
        "full": full,
        "preview": preview,
        "nfo": nfo,
    }


def write_nfo(path: str | Path, content: str) -> None:
    Path(path).write_text(content, encoding="utf-8")
