# glitch3d

Algorithmic Python CLI for stereoscopic and 360-degree transforms, powered by FFmpeg + OpenCV.

## Features

- `rgb` mode: channel split stereo (`rg` vs `bg` defaults)
- `temporal` mode: delayed frame stereo with optional blend
- `equirect` mode: 2D to 360-degree equirectangular projection
- Export system with date folders, auto-versioning, preview/full render pair, `.nfo` sidecar

## Requirements

- Python 3.10+
- FFmpeg + ffprobe in PATH
- Python deps from `requirements.txt`

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python glitch3d.py rgb -i input.mp4
python glitch3d.py temporal -i input.mp4 --delay 2
python glitch3d.py equirect -i input.mp4 --fov 140 --fill tile
```

Run with `--help` on root command or any subcommand for all options.
