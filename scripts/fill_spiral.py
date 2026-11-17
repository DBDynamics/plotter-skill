#!/usr/bin/env python3
"""螺旋填充: 从画布中心出发, 螺旋向外涂黑一个矩形区域.

用法:
    python fill_spiral.py -o fill.npy --width 75 --height 125 --spacing 0.5
    python fill_spiral.py -o fill.npy --cx 75 --cy 125 --width 75 --height 125

默认: 覆盖画布中心 1/4 面积 (75mm × 125mm), 线距 0.5mm。
轨迹全程落笔 (Z=-3.5), 蛇形/螺旋连续覆盖, 适合马克笔或粗头笔涂黑。

参数:
    --width   填充区域宽度 mm (默认 75 = 画布宽 150 的一半)
    --height  填充区域高度 mm (默认 125 = 画布高 250 的一半)
    --cx      区域中心 X (默认 75 = 画布中心)
    --cy      区域中心 Y (默认 125 = 画布中心)
    --spacing 线距 mm (默认 0.5, 越密越黑但更慢)
    --speed   速度倍率 (默认 5 = 50mm/s, 仅用于估算)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM
from trajectory_generator import export_npy

PEN_DOWN_Z = -3.5
BASE_STEP_DIST_MM = 0.1  # 与 hanzi/image 一致


def spiral_fill(cx, cy, w, h, spacing):
    """从中心 (cx,cy) 出发的矩形螺旋, 覆盖 [cx-w/2, cx+w/2]×[cy-h/2, cy+h/2].

    返回: (N,2) 路径点 (mm)
    """
    half_w, half_h = w / 2.0, h / 2.0
    # 螺旋方向: 右→上→左→下, 每次边长 += spacing (经典矩形螺旋)
    pts = [(cx, cy)]
    x, y = cx, cy
    step_len = spacing
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # 右 上 左 下
    di = 0
    # 边界约束
    min_x, max_x = cx - half_w, cx + half_w
    min_y, max_y = cy - half_h, cy + half_h

    guard = 0
    max_guard = int((w + h) / spacing) * 4 + 1000
    # 每次走到边界或边长结束, 转向; 边长随圈数递增
    while guard < max_guard:
        guard += 1
        dx, dy = dirs[di % 4]
        end_x = x + dx * step_len
        end_y = y + dy * step_len
        # 夹紧到区域边界 (防止越界)
        end_x = min(max(end_x, min_x), max_x)
        end_y = min(max(end_y, min_y), max_y)
        # 细分步进 (spacing 内等距, 保证流畅)
        dist = np.hypot(end_x - x, end_y - y)
        if dist < 1e-6:
            # 已到边界无法前进, 转向并增加边长
            di += 1
            if di % 2 == 0:
                step_len += spacing
            continue
        n = max(2, int(round(dist / (spacing * 0.5))))
        xs = np.linspace(x, end_x, n)
        ys = np.linspace(y, end_y, n)
        for i in range(1, n):
            pts.append((float(xs[i]), float(ys[i])))
        x, y = end_x, end_y
        # 到达区域四角之一则基本填满: 检测覆盖面积
        di += 1
        if di % 2 == 0:
            step_len += spacing
        # 面积覆盖检查: 当前点到达边界且螺旋无法再扩张
        if (abs(x - min_x) < 1e-6 or abs(x - max_x) < 1e-6) and \
           (abs(y - min_y) < 1e-6 or abs(y - max_y) < 1e-6):
            break
    return np.array(pts, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="从中心螺旋涂黑矩形区域")
    parser.add_argument("-o", "--output", default="fill.npy", help="输出 NPY")
    parser.add_argument("--width", type=float, default=CANVAS_WIDTH_MM / 2,
                        help=f"填充宽 mm (默认 {CANVAS_WIDTH_MM/2:.0f})")
    parser.add_argument("--height", type=float, default=CANVAS_HEIGHT_MM / 2,
                        help=f"填充高 mm (默认 {CANVAS_HEIGHT_MM/2:.0f})")
    parser.add_argument("--cx", type=float, default=CANVAS_WIDTH_MM / 2,
                        help=f"区域中心 X (默认 {CANVAS_WIDTH_MM/2:.0f})")
    parser.add_argument("--cy", type=float, default=CANVAS_HEIGHT_MM / 2,
                        help=f"区域中心 Y (默认 {CANVAS_HEIGHT_MM/2:.0f})")
    parser.add_argument("--spacing", type=float, default=0.5,
                        help="线距 mm (默认 0.5, 越密越黑)")
    parser.add_argument("--speed", type=float, default=5.0,
                        help="速度倍率 (默认 5 = 50mm/s, 仅估算)")
    args = parser.parse_args()

    # 边界检查
    if args.width <= 0 or args.height <= 0:
        print("错误: 宽高必须 > 0", file=sys.stderr)
        sys.exit(1)
    x0, x1 = args.cx - args.width / 2, args.cx + args.width / 2
    y0, y1 = args.cy - args.height / 2, args.cy + args.height / 2
    if x0 < 0 or x1 > CANVAS_WIDTH_MM or y0 < 0 or y1 > CANVAS_HEIGHT_MM:
        print(f"错误: 填充区域 X[{x0:.0f},{x1:.0f}] Y[{y0:.0f},{y1:.0f}] 超出画布 "
              f"X[0,{CANVAS_WIDTH_MM}] Y[0,{CANVAS_HEIGHT_MM}]", file=sys.stderr)
        sys.exit(1)

    print(f"填充区域: X[{x0:.1f},{x1:.1f}] Y[{y0:.1f},{y1:.1f}] 线距 {args.spacing}mm")
    path = spiral_fill(args.cx, args.cy, args.width, args.height, args.spacing)
    n = len(path)
    # 拼接: 首点抬笔下移 -> 全程落笔
    traj = np.column_stack([path[:, 0], path[:, 1],
                            np.full(n, PEN_DOWN_Z, dtype=np.float32)]).astype(np.float32)
    # 起点加一小段抬笔过渡 (Z 从 -2.0 -> -3.5), 与 play 兼容
    start = np.array([[traj[0, 0], traj[0, 1], -2.0],
                      [traj[0, 0], traj[0, 1], PEN_DOWN_Z]], dtype=np.float32)
    traj = np.concatenate([start, traj[1:]], axis=0)

    export_npy(traj, args.output)
    total_len = float(np.sum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))
    total_time_s = len(traj) * 10 / 1000
    print(f"✓ 已生成: {args.output}")
    print(f"  螺旋点 {n}, 路径 {total_len:.0f} mm, 估算 {total_time_s:.0f} s "
          f"({args.speed:.0f}x = {args.speed*10:.0f} mm/s)")
    print(f"  X[{traj[:,0].min():.1f},{traj[:,0].max():.1f}] "
          f"Y[{traj[:,1].min():.1f},{traj[:,1].max():.1f}]")


if __name__ == "__main__":
    main()
