from __future__ import annotations

from typing import Any

VALID_CHANNELS = {"r", "g", "b"}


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


def _offset_filter(input_label: str, output_label: str, offset: int) -> str:
    distance = abs(offset)
    if offset > 0:
        return f"[{input_label}]pad=iw+{distance}:ih:{distance}:0,crop=iw-{distance}:ih:0:0[{output_label}]"
    return f"[{input_label}]pad=iw+{distance}:ih:0:0,crop=iw-{distance}:ih:{distance}:0[{output_label}]"


def build_filter(args: Any, probe_data: dict[str, Any], *, final_label: str = "out") -> str:
    left_channels = _normalize_channels(args.left_channels)
    right_channels = _normalize_channels(args.right_channels)

    width = int(probe_data.get("width") or 0)
    shift = int(args.shift)
    if shift < 0:
        raise ValueError("--shift must be >= 0")
    if width > 0 and shift >= width:
        raise ValueError("--shift is too large for input width")

    convergence = int(args.convergence)
    if width > 0 and abs(convergence) >= width:
        raise ValueError("--convergence is too large for input width")

    filters: list[str] = ["[0:v]format=rgb24,split=2[left_src][right_src]"]
    filters.append(f"[left_src]{_mixer(left_channels)}[left_0]")
    filters.append(f"[right_src]{_mixer(right_channels)}[right_0]")

    left_current = "left_0"
    right_current = "right_0"

    if shift > 0:
        filters.append(f"[{left_current}]crop=iw-{shift}:ih:0:0,pad=iw+{shift}:ih:{shift}:0[left_1]")
        filters.append(f"[{right_current}]crop=iw-{shift}:ih:{shift}:0,pad=iw+{shift}:ih:0:0[right_1]")
        left_current = "left_1"
        right_current = "right_1"

    if convergence != 0:
        filters.append(_offset_filter(left_current, "left_2", convergence))
        filters.append(_offset_filter(right_current, "right_2", convergence))
        left_current = "left_2"
        right_current = "right_2"

    layout = str(args.layout)
    half = bool(args.half)

    if half and layout == "sbs":
        filters.append(f"[{left_current}]scale=iw/2:ih[left_h]")
        filters.append(f"[{right_current}]scale=iw/2:ih[right_h]")
        left_current = "left_h"
        right_current = "right_h"
    elif half and layout == "tb":
        filters.append(f"[{left_current}]scale=iw:ih/2[left_h]")
        filters.append(f"[{right_current}]scale=iw:ih/2[right_h]")
        left_current = "left_h"
        right_current = "right_h"

    if layout == "sbs":
        filters.append(f"[{left_current}][{right_current}]hstack[{final_label}]")
    elif layout == "tb":
        filters.append(f"[{left_current}][{right_current}]vstack[{final_label}]")
    elif layout == "anaglyph":
        filters.append(f"[{left_current}][{right_current}]hstack[sbs_tmp]")
        filters.append(f"[sbs_tmp]stereo3d=sbsl:arcd[{final_label}]")
    else:
        raise ValueError(f"Unsupported layout: {layout}")

    return ";".join(filters)
