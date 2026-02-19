from __future__ import annotations

from typing import Any

VALID_CHANNELS = {"r", "g", "b"}


def resolve_delay_frames(args: Any, source_fps: float) -> int:
    if getattr(args, "delay_ms", None) is not None:
        if source_fps <= 0:
            raise ValueError("Cannot use --delay-ms when source FPS is unknown")
        frames = int(round(float(args.delay_ms) / 1000.0 * source_fps))
        return max(1, frames)

    delay = int(args.delay)
    if delay < 1:
        raise ValueError("--delay must be >= 1")
    return delay


def _normalize_channels(channels: str) -> str:
    normalized = "".join(dict.fromkeys(channels.lower().strip()))
    if not normalized:
        raise ValueError("Channel set cannot be empty")
    if any(ch not in VALID_CHANNELS for ch in normalized):
        raise ValueError("Channels must only contain letters r, g, b")
    return normalized


def _mixer(channels: str) -> str:
    return (
        "colorchannelmixer="
        f"rr={1 if 'r' in channels else 0}:"
        f"gg={1 if 'g' in channels else 0}:"
        f"bb={1 if 'b' in channels else 0}"
    )


def build_filter(
    args: Any,
    probe_data: dict[str, Any],
    *,
    delay_frames: int,
    final_label: str = "out",
) -> str:
    blend = float(args.blend)
    if not 0.0 <= blend <= 1.0:
        raise ValueError("--blend must be in range 0.0 to 1.0")

    direction = str(args.direction)
    if direction not in {"left", "right"}:
        raise ValueError("--direction must be left or right")

    if delay_frames > 10:
        print("Warning: very high delay may produce heavy ghosting artifacts")

    filters: list[str] = []

    if blend > 0:
        filters.append("[0:v]format=rgb24,split=3[cur][delay_src][blend_src]")
        filters.append(f"[delay_src]tpad=start={delay_frames}:start_mode=clone[delayed]")
        a = f"{1.0 - blend:.6f}".rstrip("0").rstrip(".")
        b = f"{blend:.6f}".rstrip("0").rstrip(".")
        filters.append(f"[delayed][blend_src]blend=all_expr='A*{a}+B*{b}'[delayed_mix]")
        delayed_label = "delayed_mix"
    else:
        filters.append("[0:v]format=rgb24,split=2[cur][delay_src]")
        filters.append(f"[delay_src]tpad=start={delay_frames}:start_mode=clone[delayed]")
        delayed_label = "delayed"

    current_label = "cur"

    if getattr(args, "combine_rgb", False):
        left_channels = _normalize_channels(args.left_channels)
        right_channels = _normalize_channels(args.right_channels)
        filters.append(f"[{current_label}]{_mixer(left_channels)}[cur_rgb]")
        filters.append(f"[{delayed_label}]{_mixer(right_channels)}[delayed_rgb]")
        current_label = "cur_rgb"
        delayed_label = "delayed_rgb"

    if direction == "right":
        left_label = current_label
        right_label = delayed_label
    else:
        left_label = delayed_label
        right_label = current_label

    layout = str(args.layout)
    half = bool(args.half)

    if half and layout == "sbs":
        filters.append(f"[{left_label}]scale=iw/2:ih[left_h]")
        filters.append(f"[{right_label}]scale=iw/2:ih[right_h]")
        left_label = "left_h"
        right_label = "right_h"
    elif half and layout == "tb":
        filters.append(f"[{left_label}]scale=iw:ih/2[left_h]")
        filters.append(f"[{right_label}]scale=iw:ih/2[right_h]")
        left_label = "left_h"
        right_label = "right_h"

    if layout == "sbs":
        filters.append(f"[{left_label}][{right_label}]hstack[{final_label}]")
    elif layout == "tb":
        filters.append(f"[{left_label}][{right_label}]vstack[{final_label}]")
    elif layout == "anaglyph":
        filters.append(f"[{left_label}][{right_label}]hstack[sbs_tmp]")
        filters.append(f"[sbs_tmp]stereo3d=sbsl:arcd[{final_label}]")
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    return ";".join(filters)
