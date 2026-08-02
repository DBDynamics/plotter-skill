#!/usr/bin/env python3
"""
图片 → 书写轨迹 NPY 文件 (codeDrawer CLI 版)

基于 Canny 边缘检测 / 线条骨架化提取轮廓，生成 [X_mm, Y_mm, Z] 书写轨迹。
与 main.py (GUI) 的图片转轨迹流程等价，无需启动界面。

用法:
    python image_to_trajectory.py 图片.png -o output.npy
    python image_to_trajectory.py 图片.png -o out.npy -m 线条骨架 -f 拉伸填满
"""

import argparse
import os
import sys

from config import MODE_OPTIONS, FIT_OPTIONS
from image_processor import load_image, extract_contours, extract_skeleton_contours
from trajectory_generator import contours_to_trajectory, export_npy

# ── 速度参数 (与 hanzi 方案一致) ──
BASE_STEP_DIST_MM = 0.1   # 等距采样基础步长 (mm), speed 倍率放大
DEFAULT_SPEED = 5.0       # 默认速度倍率 → 0.5mm/10ms = 50mm/s (保持原默认速度)


def main():
    parser = argparse.ArgumentParser(
        description="图片 → 书写轨迹 NPY 文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  %(prog)s animal_cat.png -o cat.npy\n"
            "  %(prog)s sun.png -o sun.npy -m 线条骨架 -f 拉伸填满\n"
        ),
    )
    parser.add_argument("image", help="输入图片路径 (.png/.jpg/.jpeg/.bmp)")
    parser.add_argument("-o", "--output", default="trajectory.npy",
                        help="输出 NPY 文件路径 (默认: trajectory.npy)")
    parser.add_argument("-m", "--mode", default=MODE_OPTIONS[0], choices=MODE_OPTIONS,
                        help=f"处理模式 (默认: {MODE_OPTIONS[0]})")
    parser.add_argument("-f", "--fit", default=FIT_OPTIONS[0], choices=FIT_OPTIONS,
                        help=f"适配方式 (默认: {FIT_OPTIONS[0]})")
    parser.add_argument("-s", "--speed", type=float, default=DEFAULT_SPEED, metavar="N",
                        help=f"速度倍率 (默认{DEFAULT_SPEED:.0f} = 50mm/s, 10 = 100mm/s)。步长 = 0.1mm × speed")
    args = parser.parse_args()

    # 1. 加载图片
    img = load_image(args.image)
    h, w = img.shape[:2]
    print(f"图片: {os.path.basename(args.image)} ({w}x{h}px)")

    # 2. 提取轮廓
    if args.mode == "线条骨架":
        _, contours = extract_skeleton_contours(img)
    else:
        _, contours = extract_contours(img)
    print(f"处理模式: {args.mode}, 轮廓 {len(contours)} 条")

    if not contours:
        print("警告: 未提取到任何轮廓", file=sys.stderr)
        sys.exit(1)

    # 3. 生成轨迹
    step_mm = BASE_STEP_DIST_MM * args.speed
    traj = contours_to_trajectory(contours, w, h, step_mm=step_mm, fit_mode=args.fit)
    if len(traj) < 2:
        print("警告: 轨迹为空", file=sys.stderr)
        sys.exit(1)

    # 4. 导出
    export_npy(traj, args.output)

    total_time_s = len(traj) * 10 / 1000
    print(f"适配方式: {args.fit}, 速度倍率: {args.speed:.1f}x ({step_mm*100:.0f} mm/s)")
    print(f"轨迹帧数: {len(traj)}")
    print(f"估算书写时间: {total_time_s:.1f} s")
    print(f"✓ 已生成: {args.output}")
    print(f"\n在 codeDrawer 主界面点击「直接载入 NPY 并模拟」即可预览")


if __name__ == "__main__":
    main()
