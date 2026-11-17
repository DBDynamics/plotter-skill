#!/usr/bin/env python3
"""斜线填充: 平行斜线一行行排过去覆盖矩形区域 (影线风格).

用法:
    python fill_slant.py -o fill.npy --width 75 --height 125 --angle 45 --spacing 1.0
    python fill_slant.py -o fill.npy --angle 60 --spacing 0.8 --jitter 0.6

默认: 画布中心 1/4 面积 (75mm × 125mm), 45° 斜线, 线距 1.0mm。
线条带自然手写抖动 (中间平滑随机波动, 两端收敛), 更像人手影线。

参数:
    --width    填充区域宽度 mm (默认 75)
    --height   填充区域高度 mm (默认 125)
    --cx       区域中心 X (默认 75)
    --cy       区域中心 Y (默认 125)
    --angle    斜线角度° (默认 45, 0=水平 90=垂直)
    --spacing  相邻斜线垂直间距 mm (默认 1.0, 越密越黑)
    --jitter   手写抖动幅度 mm (默认 0.5, 0=直线)
    --speed    速度倍率 (默认 5 = 50mm/s, 仅估算)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM
from trajectory_generator import export_npy

PEN_DOWN_Z = -3.5


def _jitter_noise(n_pts, amplitude, seed):
    """沿路径的平滑随机抖动偏移量 (长度 n_pts, 两端收敛到 0).

    方法: 低密度控制点随机游走 → 线性插值到全路径,
    再乘两端 taper 窗 (起收笔稳定), 最后归一化到 ±amplitude。
    """
    if amplitude <= 0 or n_pts < 4:
        return np.zeros(n_pts)
    rng = np.random.default_rng(seed)
    # 控制点密度: 大约每 3mm 一个 (采样步长 ~0.25mm 时每12点一个)
    n_ctrl = max(3, n_pts // 12)
    # 平滑随机游走 (累积和 → 更自然的手抖低频)
    walk = np.cumsum(rng.normal(0, 1, n_ctrl))
    walk -= np.linspace(walk[0], walk[-1], n_ctrl)  # 去趋势, 首尾一致
    # 线性插值到全路径
    xp = np.linspace(0, 1, n_ctrl)
    x = np.linspace(0, 1, n_pts)
    noise = np.interp(x, xp, walk)
    # 两端 taper: 前/后 8% 从 0 平滑过渡到 1
    k = max(2, int(n_pts * 0.08))
    taper = np.ones(n_pts)
    taper[:k] = np.linspace(0, 1, k)
    taper[-k:] = np.linspace(1, 0, k)
    # 归一化到 ±amplitude
    std = float(np.std(noise)) + 1e-9
    return noise / std * amplitude * taper


def slant_lines(cx, cy, w, h, angle_deg, spacing, jitter_amp=0.5):
    """平行斜线扫描矩形区域, 蛇形连续, 带手写抖动.

    坐标系: y 向上为正(软件约定)。角度从 +x 轴逆时针。
    返回: (N,2) 路径点
    """
    theta = np.deg2rad(angle_deg)
    u = np.array([np.cos(theta), np.sin(theta)])   # 斜线方向
    v = np.array([-np.sin(theta), np.cos(theta)])  # 垂直(线距)方向

    x0, x1 = cx - w / 2, cx + w / 2
    y0, y1 = cy - h / 2, cy + h / 2
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

    t_proj = corners @ u
    s_proj = corners @ v
    s_min, s_max = s_proj.min(), s_proj.max()

    n_lines = max(2, int(round((s_max - s_min) / spacing)) + 1)
    s_vals = np.linspace(s_min, s_max, n_lines)

    def seg_interval(s):
        lo, hi = -np.inf, np.inf
        if abs(u[0]) > 1e-9:
            a = (x0 - s * v[0]) / u[0]
            b = (x1 - s * v[0]) / u[0]
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        if abs(u[1]) > 1e-9:
            a = (y0 - s * v[1]) / u[1]
            b = (y1 - s * v[1]) / u[1]
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        return lo, hi

    segments = []
    # 采样步长: 设备 10ms/帧, 固定 0.5mm/点 = 50mm/s (speed=5 基础)
    # 与 hanzi/image 轨迹一致: 帧率固定, 步长决定速度
    step = 0.5

    for i, s in enumerate(s_vals):
        lo, hi = seg_interval(s)
        if lo >= hi:
            continue
        # 蛇形: 偶数行正向, 奇数行反向
        if i % 2 == 1:
            lo, hi = hi, lo
        n = max(2, int(round(abs(hi - lo) / step)))
        ts = np.linspace(lo, hi, n)
        pts = s * v[None, :] + ts[:, None] * u[None, :]
        # 手写抖动: 沿垂直方向 v 加平滑随机偏移, 两端收敛
        if jitter_amp > 0:
            off = _jitter_noise(n, jitter_amp, seed=1000 + i)
            pts = pts + off[:, None] * v[None, :]
        segments.append(pts)

    if not segments:
        return np.empty((0, 2), dtype=np.float32)
    # 蛇形连接: 线段间用抬笔空移会导致每行独立起收笔, 更像人手逐行画
    # 这里直接首尾相接 (不抬笔) → 但为模拟人手逐行影线, 段间留空移更自然
    # 本实现: 段内连续落笔; 段间由调用方插入抬笔空移 (见 main)
    return segments


def main():
    parser = argparse.ArgumentParser(description="平行斜线涂黑矩形区域 (手写抖动)")
    parser.add_argument("-o", "--output", default="fill.npy", help="输出 NPY")
    parser.add_argument("--width", type=float, default=CANVAS_WIDTH_MM / 2,
                        help=f"填充宽 mm (默认 {CANVAS_WIDTH_MM/2:.0f})")
    parser.add_argument("--height", type=float, default=CANVAS_HEIGHT_MM / 2,
                        help=f"填充高 mm (默认 {CANVAS_HEIGHT_MM/2:.0f})")
    parser.add_argument("--cx", type=float, default=CANVAS_WIDTH_MM / 2,
                        help=f"区域中心 X (默认 {CANVAS_WIDTH_MM/2:.0f})")
    parser.add_argument("--cy", type=float, default=CANVAS_HEIGHT_MM / 2,
                        help=f"区域中心 Y (默认 {CANVAS_HEIGHT_MM/2:.0f})")
    parser.add_argument("--angle", type=float, default=45.0,
                        help="斜线角度° (默认 45, 0=水平 90=垂直)")
    parser.add_argument("--spacing", type=float, default=1.0,
                        help="斜线间距 mm (默认 1.0, 越密越黑)")
    parser.add_argument("--jitter", type=float, default=0.5,
                        help="手写抖动幅度 mm (默认 0.5, 0=直线)")
    parser.add_argument("--speed", type=float, default=5.0,
                        help="速度倍率 (默认 5 = 50mm/s, 仅估算)")
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0:
        print("错误: 宽高必须 > 0", file=sys.stderr)
        sys.exit(1)
    x0, x1 = args.cx - args.width / 2, args.cx + args.width / 2
    y0, y1 = args.cy - args.height / 2, args.cy + args.height / 2
    if x0 < 0 or x1 > CANVAS_WIDTH_MM or y0 < 0 or y1 > CANVAS_HEIGHT_MM:
        print(f"错误: 填充区域 X[{x0:.0f},{x1:.0f}] Y[{y0:.0f},{y1:.0f}] 超出画布", file=sys.stderr)
        sys.exit(1)

    print(f"填充区域: X[{x0:.1f},{x1:.1f}] Y[{y0:.1f},{y1:.1f}] "
          f"角度 {args.angle:.0f}° 线距 {args.spacing}mm 抖动 {args.jitter}mm")
    segs = slant_lines(args.cx, args.cy, args.width, args.height,
                       args.angle, args.spacing, args.jitter)

    # 组装: 每段独立起收笔 (抬笔空移到下一条起点), 模拟人手逐行影线
    parts = []
    prev_end = None
    for seg in segs:
        n = len(seg)
        if n < 2:
            continue
        # 段内: 起点下笔过渡 → 落笔画线
        start_z = np.array([[seg[0, 0], seg[0, 1], -2.0],
                            [seg[0, 0], seg[0, 1], PEN_DOWN_Z]], dtype=np.float32)
        draw = np.column_stack([seg[:, 0], seg[:, 1],
                                np.full(n, PEN_DOWN_Z, dtype=np.float32)]).astype(np.float32)
        if prev_end is not None:
            # 抬笔空移 (z=-2.0), 同样 0.5mm/点
            dx = seg[0, 0] - prev_end[0]
            dy = seg[0, 1] - prev_end[1]
            dist = float(np.hypot(dx, dy))
            if dist > 0.1:
                m = max(2, int(round(dist / 0.5)))
                xs = np.linspace(prev_end[0], seg[0, 0], m)
                ys = np.linspace(prev_end[1], seg[0, 1], m)
                mv = np.column_stack([xs, ys, np.full(m, -2.0)]).astype(np.float32)
                parts.append(mv)
        parts.append(start_z)
        parts.append(draw)
        prev_end = seg[-1]

    if not parts:
        print("错误: 无有效斜线段", file=sys.stderr)
        sys.exit(1)
    traj = np.concatenate(parts, axis=0).astype(np.float32)

    export_npy(traj, args.output)
    pen = traj[traj[:, 2] < -2.5]
    total_len = float(np.sum(np.hypot(np.diff(pen[:, 0]), np.diff(pen[:, 1]))))
    total_time_s = len(traj) * 10 / 1000
    print(f"✓ 已生成: {args.output}")
    print(f"  斜线段 {len(segs)}, 总帧 {len(traj)}, 落笔路径 {total_len:.0f} mm, "
          f"估算 {total_time_s:.0f} s")
    print(f"  X[{traj[:,0].min():.1f},{traj[:,0].max():.1f}] "
          f"Y[{traj[:,1].min():.1f},{traj[:,1].max():.1f}]")


if __name__ == "__main__":
    main()
