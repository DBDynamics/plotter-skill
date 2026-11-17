#!/usr/bin/env python3
"""
作品合成: 图片(上) + 文字(下) → 单条书写轨迹 NPY

上部简笔画按区域等比缩放填满, 下部文字行数自动决定字高并底部居中。
图片与文字间留 10mm 空白。

用法:
    python compose.py -i pic/sun.png -t 走一走.md -o work.npy
    python compose.py -i pic/sun.png -t "你好;世界" -o work.npy -s 5
"""

import argparse
import os
import sys

import numpy as np

from config import CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM, MODE_OPTIONS
from image_processor import load_image, extract_contours, extract_skeleton_contours
from trajectory_generator import contours_to_trajectory, _move_xy
from hanzi_to_trajectory import text_to_trajectory

# ── 布局常量 ──
TOP_MARGIN_MM = 10        # 画布顶部留白 (手动定位模式用)
BOTTOM_MARGIN_MM = 25     # 文字底部留白 (手动定位模式默认, 下笔安全)
IMAGE_TEXT_GAP_MM = 10    # 图片与文字间距 (旧默认)
DEFAULT_TEXT_GAP_MM = 5   # 图文间距新默认 (总体居中模式)
MIN_LAYOUT_MARGIN_MM = 10 # 总体居中: 组合体与画布上下最小留白
MIN_IMAGE_H_MM = 40       # 图片区最小高度保护
MAX_CHAR_H_MM = 12        # 文字最大字高
BASE_STEP_DIST_MM = 0.1   # 采样基础步长 (mm), 与 hanzi/image 一致


def read_md(path: str) -> list[str]:
    """读取 md 文件, 返回非空非标题行"""
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f
                if ln.strip() and not ln.strip().startswith("#")]


def main():
    parser = argparse.ArgumentParser(
        description="作品合成: 图片(上) + 文字(下) → 轨迹 NPY",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  %(prog)s -i pic/sun.png -t 走一走.md -o work.npy -s 5\n",
    )
    parser.add_argument("-i", "--image", required=True, help="图片路径 (上部简笔画)")
    parser.add_argument("-t", "--text", required=True, help="文字或 md 文件路径 (下部文字)")
    parser.add_argument("-o", "--output", default="compose.npy", help="输出 NPY (默认 compose.npy)")
    parser.add_argument("-s", "--speed", type=float, default=5.0,
                        help="速度倍率 (默认5=50mm/s, 10=100mm/s)")
    parser.add_argument("-m", "--mode", default="线条骨架", choices=MODE_OPTIONS,
                        help=f"图片处理模式 (默认: {MODE_OPTIONS[1]})")
    parser.add_argument("--text-bottom", type=float, default=None,
                        help="手动定位: 文字底部 Y (mm, 越大文字在纸上越靠上), 默认总体居中")
    parser.add_argument("--text-top", action="store_true",
                        help="文字在上、图片在下 (默认: 图片在上、文字在下)")
    parser.add_argument("--text-gap", type=float, default=None,
                        help="图片与文字间距 (mm), 默认 5")
    parser.add_argument("--char-h", type=float, default=None,
                        help="手动指定字高 mm (默认自动: 按文字区可用高度, 上限12)")
    parser.add_argument("--max-img-h", type=float, default=None,
                        help="手动限制图片最大高度 mm (默认自动; 竖长图可设小值留文字空间)")
    parser.add_argument("--adaptive", action="store_true",
                        help="照片转单线: 线条骨架模式用自适应阈值 (适合照片/灰度图, 避免暗区噪声)")
    parser.add_argument("--order", default="semantic",
                        choices=["semantic", "weighted", "nearest"],
                        help="图片绘制顺序: semantic 语义元素(默认,先主体后标注,逐个画完整) | "
                             "weighted 尺寸加权就近 | nearest 最近邻")
    parser.add_argument("--replace-text", default=None,
                        help="图内文字替换: 按 上→下/左→右 顺序给出各文字块内容, 用 ; 分隔; "
                             "图中原有文字会被剔除, 改用字体按笔顺在相同位置书写")
    args = parser.parse_args()

    # ── 文字行数 ──
    if os.path.isfile(args.text):
        lines = read_md(args.text)
        print(f"文字: {os.path.basename(args.text)} ({len(lines)} 行)")
    else:
        lines = [ln.strip() for ln in args.text.replace("\n", ";").split(";") if ln.strip()]
    if not lines:
        print("错误: 没有可绘制的文字行", file=sys.stderr)
        sys.exit(1)

    # ── 布局: 文字行数 → 字高 ──
    n = len(lines)
    text_h_coeff = n * 1.5 - 0.5                       # 文字区高度系数 (行高=1.5×字高)
    gap = args.text_gap if args.text_gap is not None else DEFAULT_TEXT_GAP_MM
    avail_text = (CANVAS_HEIGHT_MM - 2 * MIN_LAYOUT_MARGIN_MM
                  - gap - MIN_IMAGE_H_MM)
    # 手动指定字高 (--char-h) 优先, 否则按可用高度自动(上限12mm)
    if args.char_h is not None:
        char_h = args.char_h
    else:
        char_h = min(MAX_CHAR_H_MM, avail_text / text_h_coeff)
    print(f"布局: 字高 {char_h:.1f}mm, 图文间距 {gap:.0f}mm")

    # ── 文字轨迹 (先以底部=0 测量实际笔画高度) ──
    text_traj = text_to_trajectory(
        ";".join(lines), origin_x=None, origin_y=0.0,
        font_height_mm=char_h, speed=args.speed)
    text_low = text_traj[:, 1].min()
    text_high = text_traj[:, 1].max()
    text_span = text_high - text_low

    # ── 图片尺寸 (等比缩放, 先按画布宽度) ──
    img = load_image(args.image)
    h_px, w_px = img.shape[:2]

    if args.text_bottom is not None:
        # 手动定位模式: 文字底部对齐指定 Y, 图片紧贴文字上方
        text_traj[:, 1] += (args.text_bottom - text_low)
        img_zone_bottom = text_traj[:, 1].max() + gap
        img_zone_h = (CANVAS_HEIGHT_MM - TOP_MARGIN_MM) - img_zone_bottom
        print(f"手动定位: 文字底部 y={args.text_bottom:.0f}")
    else:
        # 总体居中模式: 组合体垂直居中
        img_h = CANVAS_WIDTH_MM * h_px / w_px
        max_img_h = CANVAS_HEIGHT_MM - text_span - gap - 2 * MIN_LAYOUT_MARGIN_MM
        img_h = min(img_h, max_img_h)
        img_h = max(img_h, MIN_IMAGE_H_MM)
        # 手动限制图片高度 (竖长图场景, 给文字区留更宽松空间)
        if args.max_img_h is not None:
            img_h = min(img_h, args.max_img_h)
        total_h = img_h + gap + text_span
        margin = (CANVAS_HEIGHT_MM - total_h) / 2
        if args.text_top:
            # 文字在上、图片在下: 文字贴顶, 图片在文字下方
            text_traj[:, 1] += ((margin + total_h - text_span) + (text_span - text_high))
            img_zone_bottom = margin
            img_zone_h = img_h
            print(f"文字在上: 上下留白 {margin:.0f}mm, 图片高 {img_h:.0f}mm")
        else:
            # 图片在上、文字在下 (默认)
            text_traj[:, 1] += ((margin + text_span) - text_high)
            img_zone_bottom = margin + text_span + gap
            img_zone_h = img_h
            print(f"总体居中: 上下留白 {margin:.0f}mm, 图片高 {img_h:.0f}mm")

    text_high = text_traj[:, 1].max()
    print(f"  文字实际笔画 y[{text_traj[:,1].min():.1f},{text_high:.1f}]")
    print(f"  图片区 y[{img_zone_bottom:.0f},{img_zone_bottom+img_zone_h:.0f}]")

    # ── 图片轨迹 (上部区域) ──
    if args.mode == "线条骨架":
        _, contours = extract_skeleton_contours(img, adaptive=args.adaptive)
    else:
        _, contours = extract_contours(img)
    if not contours:
        print("警告: 图片未提取到轮廓", file=sys.stderr)
        sys.exit(1)
    print(f"图片: {os.path.basename(args.image)} ({w_px}x{h_px}px), "
          f"模式: {args.mode}, 轮廓 {len(contours)} 条")

    step_mm = BASE_STEP_DIST_MM * args.speed
    img_traj = contours_to_trajectory(
        contours, w_px, h_px, step_mm=step_mm, fit_mode="居中留白",
        area=(0, img_zone_bottom, CANVAS_WIDTH_MM, img_zone_h),
        order_mode=args.order,
        replace_texts=[p.strip() for p in args.replace_text.replace("；", ";").split(";") if p.strip()]
        if args.replace_text else None)

    # ── 拼接: 文字 → 空移 → 图片 (先写文字, 再画图片) ──
    move_seg = _move_xy(text_traj[-1, :2], img_traj[0, :2], step_mm)
    final = np.concatenate([text_traj, move_seg, img_traj]).astype(np.float32)

    np.save(args.output, final)
    total_time_s = len(final) * 10 / 1000
    print(f"✓ 已生成: {args.output}")
    print(f"  图片 {len(img_traj)} + 空移 {len(move_seg)} + 文字 {len(text_traj)} = {len(final)} 帧")
    print(f"  估算书写时间: {total_time_s:.0f} s ({args.speed:.0f}x = {args.speed*10:.0f} mm/s)")


if __name__ == "__main__":
    main()
