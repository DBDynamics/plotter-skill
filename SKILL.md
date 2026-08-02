---
name: plotter
description: Control a pen plotter (画图机) to draw Chinese/English text with correct stroke order, images as line art, or image+text compositions. Generates [X_mm, Y_mm, Z] trajectory files and plays them on the V3s plotter controller over the network. Use this whenever the user asks to draw, write, or plot text/images with the plotter.
---

# Plotter Skill (画图机)

Operate a pen plotter gantry. You generate a trajectory file, upload it to the
V3s controller, and trigger playback — all with simple commands.

## Architecture

```
[Your machine]                     [V3s controller 192.168.10.109]
scripts/  (trajectory generation)  device/  (playback, via scp deploy)
      │  scp + ssh                          │
      └────────── trajectory.npy ──────────►│ python play_trajectory.py
```

- **scripts/** — PC-side trajectory generation (Python 3.9+, see requirements.txt)
- **device/** — runs on the V3s controller (`root@192.168.10.109`, dir `/root`)
  depends on the pre-installed `libpro`/`libio` system libraries
- **data/** — fonts + stroke data; Chinese stroke data downloads on demand
- **outputs/** — generated trajectory files (gitignored)

## Setup (one-time)

```bash
# 1. Install PC dependencies
pip install -r requirements.txt

# 2. Deploy device scripts to the plotter (needs SSH access to root@192.168.10.109)
python scripts/deploy.py
```

Prerequisite: SSH passwordless login to the device (or set up keys). Device
address can be changed in `scripts/config.py` (DEVICE_IP / DEVICE_USER /
REMOTE_DIR; default remote working dir is `/root`). Deploy/upload use
`scp -O` (legacy protocol) because the V3s system has no sftp-server —
handled inside the scripts, no manual steps needed.

## Drawing

Everything goes through one command. Three content types:

### 1. Draw text (汉字 / English, correct stroke order)

```bash
python scripts/draw_and_play.py --type text --content "你好世界"
python scripts/draw_and_play.py --type text --content "床前明月光;疑是地上霜" -s 5
```

- Multi-line: separate lines with `;`
- Chinese uses Hanzi Writer stroke-order data (downloaded on demand, cached in `data/hanzi/`)
- English letters use the Caveat handwriting stroke skeleton
- Optional: `-s/--speed` (multiplier, 5 = 50 mm/s, default 5), `-f/--font-height` mm

### 2. Draw an image (line art)

```bash
python scripts/draw_and_play.py --type image --input sun.png
python scripts/draw_and_play.py --type image --input photo.jpg -m Canny边缘
```

- `-m/--mode`: `线条骨架` (default, for line drawings) or `Canny边缘` (for photos)
- `--fit`: `居中留白` (default) or `拉伸填满`
- Auto-scales to the 150×250 mm canvas

### 3. Compose image (top) + text (bottom)

```bash
python scripts/draw_and_play.py --type compose --image sun.png --text "阳光正好"
```

### Control flags

```bash
--no-upload    # only generate locally (prints output path)
--no-play      # generate + upload, do not play
--ip / --user / --dir   # override device config
-o name.npy    # output filename
```

The play command streams the whole trajectory to the gantry and blocks until
drawing finishes. Do NOT modify `device/` scripts on the PC and expect changes
to apply — they must be re-deployed with `scripts/deploy.py`.

## Coordinate system & limits

- Origin (0, 0) = canvas bottom-left; canvas is 150 mm (X) × 250 mm (Y)
- NPY file: `(N, 3)` float array of `[X_mm, Y_mm, Z]`
  - `Z = -2.0` pen up (near paper), `Z = -3.5` pen down (drawing)
- Software limits: X ∈ [-10, 185], Y ∈ [-10, 265], Z ∈ [-3.5, 0.5]
- Trajectories are generated inside the limits by default; the device refuses
  playback and prints a warning if a point is out of range.

## Useful extra commands

```bash
# Inspect a trajectory before playing (limits, segments, est. time)
python scripts/check_traj.py outputs/trajectory.npy

# Deploy device scripts after modifying them
python scripts/deploy.py

# Run playback manually on the device
ssh root@192.168.10.109 "cd /root && python3 play_trajectory.py trajectory.npy"
```

## Data & licensing

- Chinese stroke data: [hanzi-writer-data](https://github.com/chanind/hanzi-writer-data) (CC BY 4.0), downloaded from CDN on demand
- English stroke skeleton: [tegaki](https://github.com/KurtGokhan/tegaki) (MIT), bundled (`data/_tegaki/caveat.json`)
- Fonts: Caveat (OFL) and Dancing Script (OFL), bundled
- Skill code: MIT (see LICENSE)
