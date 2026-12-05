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
address comes from the **`PLOTTER_HOST` env var** (falls back to
`192.168.10.146` in `scripts/config.py`); other knobs are DEVICE_USER /
REMOTE_DIR (default remote working dir is `/root`). Because the V3s takes a
DHCP lease and has already moved IP once (.109 → .146), prefer
`export PLOTTER_HOST=<ip>` over editing code. Deploy/upload use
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

### 4. 竖排文字（碑文 / 题词，右→左分列）

```bash
python scripts/vtext_trajectory.py 文本.md -o outputs/vtext.npy \
    --char-h 8 --char-gap 0.40 --center-y --valign center --speed 5
```

- 输入文件 **一行 = 一列**，**第一行是最右列**，每列自上而下；标点自动转空格、不带入笔画
- `--char-h` 字高 mm ｜ `--char-gap` 字距（占字高比例，8 mm 字高时 0.40 ≈ 3.2 mm）
- `--valign top|center` + `--center-y`：**让每一列各自居中**，整块才在视觉中心
  （只设 `--margin-y` 做数学居中时，短列会齐顶、整体偏上）
- 不指定 `--char-h` 时自适应字高，公式已同时考虑「最长列放得下」「所有列放得下」和「字距」
- `--move-thresh` / `--move-vmax`：换列长距离的加减速，见下节

**排版铁律 —— 尊重原文分行，不要按意群自行重排。** 碑文/题词尤其如此：例
「中国军队所为」后面的「遂」必须留在同一列末尾，不能挪到下一列开头。
不确定时先问，或对照原始实物。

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

## 字形与速度参数

### ⚠️ 字形必须等比缩放

`trajectory_generator.py` 的 `_font_text_into_block()` 早期把每个字的**墨迹外框按 x/y 各自拉满方框**，
结果「日」「自」「目」这类天生窄长的字被横向撑成正方形（宽高比 0.62 / 0.55 → 1.00），
「人」「一」则被反向压扁 —— **这不是字体的问题，是映射方式的问题**。

现已新增 `fit` 参数：

| 取值 | 行为 | 用在哪 |
|------|------|--------|
| `contain`（文本默认）| 等比缩放 + 居中，保持字形原生宽高比 | 竖排/横排文字作品 |
| `stretch`（默认兼容值）| 各自拉伸填满方框 | 在图片原位重排文字（要贴合原占位）|

### 空移（抬笔移动）梯形加减速

```bash
--move-thresh 30     # 超过 30 mm 的移动才算「换行/换列」，才启用加减速
--move-vmax   3.0    # 巡航点距 3.0 mm/点 ≈ 300 mm/s（起止段自动 0.5 mm/点 = 50 mm/s）
```

- **只有长距离提速**：字与字之间、笔画之间保持写字速度（`--speed`），否则节奏会乱
- 门槛设太低（如 6 mm）会让字间移动也被拉快，观感很怪 —— 这是实际踩过的坑
- **速度真相**：设备按点流播放，约 **1 点 / 10 ms**，所以

  > 实际速度 ≈ 10 × `--speed` 参数 (mm/s)　（`5` = 50 mm/s，`3` = 30，`1` = 10）

## 故障排查

### SSH 报 `Host is down` / 连不上设备

先判断**是不是 DHCP 换 IP 了**（本项目遇到过 192.168.10.109 → 192.168.10.146）：

```bash
ping -c 3 192.168.10.109          # 100% 丢包 = 主机不在线，不是网络坏了
arp -a | grep 192.168.10          # 该 IP 显示 (incomplete) 也说明主机不在

# 扫网段里开着 22 端口的主机（用 nc 逐个探；线程池 socket 探测在这个网段会漏报）
seq 1 254 | xargs -P 60 -I{} sh -c 'nc -z -G 3 -w 3 192.168.10.{} 22 && echo 192.168.10.{}'

# 用 hostname=DBD + /root/libgantry.py 存在来确认是画图机
for ip in <候选>; do ssh -o BatchMode=yes root@$ip "hostname; test -f /root/libgantry.py && echo PLOTTER"; done

# 找到新 IP 后不用改代码，直接:
export PLOTTER_HOST=<新IP>
```

找到新 IP 后**看 uptime** 判断严重程度：

| uptime | 含义 | 处理 |
|--------|------|------|
| 很长（如 65 天）| 只是换了地址，机器没重启 | 直接用新 IP，原点仍然有效 ✓ |
| 刚重启 | 控制器重启会**清空编码器** | 必须重新 `python3 calibrate_origin.py` 校准原点 |

### 图片/线稿素材

素材（尤其 AI 生成的）常带空白边或水印，**转换前先裁到内容 bbox**（四周留 ~4% 余量），
否则等比缩放后内容偏置、不居中。用 `--skeleton-thresh` / `--min-len` 控制骨架提取的碎线数量。

### 用 CC0 素材自制线稿构图

```bash
# 1. 找素材（openclipart 在国内网络比 Wikimedia/Google 更通）
curl -s -A "Mozilla/5.0" "https://openclipart.org/search/?query=carrot"
curl -L "https://openclipart.org/download/338919/" -o rabbit.svg
# 2. 栅格化（本机没有 rsvg-convert/inkscape，用 qlmanage）
qlmanage -t -s 1600 -o /tmp/png rabbit.svg     # ⚠️ 只出方形缩略图，构图请用方形 viewBox
# 3. 组合后裁内容 bbox，再转轨迹
python scripts/draw_and_play.py --type image --input crop.png --no-play --no-upload
```

⚠️ **Inkscape 导出的 SVG 常把 `<path>` 包在 `<g transform="translate(...)">` 里**，
内联搬路径时必须**连这个 transform 一起搬**，否则素材会放大 ~1.7 倍并偏移（很难排查）。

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
