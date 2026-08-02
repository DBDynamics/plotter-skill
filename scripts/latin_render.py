#!/usr/bin/env python3
"""
Dancing Script 连笔英文 → 书写轨迹 NPY 文件

管线: HarfBuzz 整形 (显式启用 init/fina/liga/dlig/ccmp 连笔特性)
      → FreeType 逐字形渲染位图 → 骨架化 → 轮廓 → 毫米轨迹

基线约定 (与 hanzi_to_trajectory.py 对齐):
    - 英文基线 = 汉字字脚 = 机械 base_y (npy y 越大 = 纸上越靠上)
    - 1 em = 目标字高 char_height_mm; px→mm = char_height_mm / FONT_SIZE
    - 汉字的 descend 部分 (g/j/y/p/q 等) 会低于基线, 符合书写规范

用法:
    python latin_render.py "Hello World" -o latin.npy -f 15
"""

import argparse
import os

import cv2
import freetype
import numpy as np
import uharfbuzz as hb

from trajectory_generator import (
    PEN_UP_Z,
    _move_xy,
    _resample_contour,
    _z_ramp,
    export_npy,
)
from image_processor import extract_skeleton_contours

FONT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "fonts", "DancingScript.ttf"
)
FONT_SIZE = 600  # 渲染 em 像素高度, 高分辨率保证连笔细节
FEATS = {"init": True, "fina": True, "liga": True, "dlig": True, "ccmp": True}

# 书写参数 (与 hanzi_to_trajectory.py 保持一致)
PEN_DOWN_Z = PEN_UP_Z - 1.5        # -3.5 mm 落纸压力
RAMP_STEPS = 3                     # 抬/落笔过渡步数 (30ms)
STEP_DIST_MM = 0.1                 # 等距采样步长 (mm), speed 倍率放大

LEFT_MARGIN_PX = 20.0              # 位图左侧留白 (px), 转换时扣除

# ── 全局缓存 HarfBuzz face/font + FreeType face (避免每次重建) ──
with open(FONT_PATH, "rb") as f:
    _FACE_DATA = f.read()
_HB_FACE = hb.Face(_FACE_DATA)
_HB_FONT = hb.Font(_HB_FACE)
_FT_FACE = freetype.Face(FONT_PATH)


def render_shaped(text: str, font_size: int = FONT_SIZE) -> tuple:
    """
    HarfBuzz 整形 + FreeType 逐字形渲染 → 整词位图

    返回:
        img: (H, W) uint8 灰度位图, 黑色字形白底, Y-down (原点左上)
        baseline_row: 基线所在像素行号 (Y-down)
        left_margin: 位图左侧留白像素 (pen_x 起点)
    """
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(_HB_FONT, buf, features=FEATS)
    infos, positions = buf.glyph_infos, buf.glyph_positions

    upem = _HB_FACE.upem
    s = font_size / upem
    ft = _FT_FACE
    ft.set_pixel_sizes(0, font_size)
    asc = ft.size.ascender / 64
    desc = ft.size.descender / 64
    total_w = sum(p.x_advance for p in positions) * s
    W = int(total_w) + int(LEFT_MARGIN_PX) * 2
    H = int(asc - desc) + int(LEFT_MARGIN_PX) * 2
    baseline_row = int(asc) + int(LEFT_MARGIN_PX)
    img = np.full((H, W), 255, np.uint8)
    pen_x = LEFT_MARGIN_PX

    for g, p in zip(infos, positions):
        ft.load_glyph(g.codepoint, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
        bmp = ft.glyph.bitmap
        left = pen_x + ft.glyph.bitmap_left
        top = baseline_row - ft.glyph.bitmap_top - p.y_offset * s
        if bmp.width and bmp.rows:
            gimg = np.array(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.width)
            r0 = max(0, int(top)); r1 = min(H, int(top) + bmp.rows)
            c0 = max(0, int(left)); c1 = min(W, int(left) + bmp.width)
            if r1 > r0 and c1 > c0:
                sub = img[r0:r1, c0:c1]
                gsub = gimg[r0 - int(top):r1 - int(top), c0 - int(left):c1 - int(left)]
                dark = gsub < sub
                sub[dark] = gsub[dark]
        pen_x += p.x_advance * s
    return img, baseline_row, LEFT_MARGIN_PX


def measure_width_mm(text: str, char_height_mm: float) -> float:
    """HarfBuzz 整形后的毫米宽度 (含词间空格), 用于排版居中"""
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(_HB_FONT, buf, features=FEATS)
    s = FONT_SIZE / _HB_FACE.upem
    total_w_px = sum(p.x_advance for p in buf.glyph_positions) * s
    return total_w_px * char_height_mm / FONT_SIZE


def text_to_trajectory(
    text: str,
    char_height_mm: float,
    base_x: float,
    base_y: float,
    speed: float = 1.0,
) -> np.ndarray:
    """
    整段英文文本 → (N, 3) 毫米轨迹

    参数:
        text: 英文文本 (可含词间空格, 连笔跨字母生效)
        char_height_mm: 目标字高 (1 em = 此高度, 与汉字字高一致)
        base_x: 段左侧起点 X (mm)
        base_y: 基线 Y (mm), 与汉字字脚同一水平线
        speed: 速度倍率
    """
    if not text.strip():
        return np.empty((0, 3), dtype=np.float32)

    img, baseline_row, left_margin = render_shaped(text)
    H = img.shape[0]
    px_to_mm = char_height_mm / FONT_SIZE

    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    _, contours = extract_skeleton_contours(rgb, binary_thresh=120, min_len=10)
    if not contours:
        return np.empty((0, 3), dtype=np.float32)

    baseline_up = H - 1 - baseline_row  # 骨架轮廓坐标系 (Y-up) 中的基线行

    step = STEP_DIST_MM * speed
    pdz = PEN_DOWN_Z
    puz = PEN_UP_Z
    rst = RAMP_STEPS

    segments = []
    prev_end = None
    for c in contours:
        x_mm = base_x + (c[:, 0] - left_margin) * px_to_mm
        y_mm = base_y + (c[:, 1] - baseline_up) * px_to_mm
        pts_mm = np.column_stack([x_mm, y_mm])

        resampled = _resample_contour(pts_mm, step)
        if len(resampled) < 2:
            continue

        # Z 轴控制: 抬笔移动 → 落笔画线
        if prev_end is not None:
            segments.append(_z_ramp(prev_end, pdz, puz, rst))
            move = _move_xy(prev_end, resampled[0], step)
            if len(move) > 0:
                segments.append(move)
            segments.append(_z_ramp(resampled[0], puz, pdz, rst))
        else:
            segments.append(_z_ramp(resampled[0], puz, pdz, rst))

        draw = np.column_stack([
            resampled[:, 0],
            resampled[:, 1],
            np.full(len(resampled), pdz, dtype=np.float32),
        ])
        segments.append(draw)
        prev_end = resampled[-1]

    if prev_end is not None:
        segments.append(_z_ramp(prev_end, pdz, puz, rst))

    if not segments:
        return np.empty((0, 3), dtype=np.float32)

    traj = np.concatenate(segments, axis=0).astype(np.float32)

    # 去重
    if len(traj) > 1:
        same = np.all(np.abs(np.diff(traj, axis=0)) < 1e-4, axis=1)
        keep = np.ones(len(traj), dtype=bool)
        keep[1:] = ~same
        traj = traj[keep]

    return traj


# ══════════════════════════════════════════════════
#  CLI (独立测试用)
# ══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Dancing Script 连笔英文 → 轨迹 NPY")
    parser.add_argument("text", help="英文文本, 如 \"Hello World\"")
    parser.add_argument("-o", "--output", default="latin_trajectory.npy")
    parser.add_argument("-f", "--font-height", type=float, default=15.0,
                        help="字高 mm (默认 15)")
    parser.add_argument("-s", "--speed", type=float, default=1.0)
    args = parser.parse_args()

    traj = text_to_trajectory(args.text, args.font_height, 0.0, args.font_height, args.speed)
    export_npy(traj, args.output)
    print(f"✓ 已生成: {args.output}")
    print(f"  文本: {args.text}  字高: {args.font_height}mm")
    print(f"  轨迹帧数: {len(traj)}")


if __name__ == "__main__":
    main()
