#!/usr/bin/env python3
"""图片 → 排线密度轨迹 (版画/素描风格).

将灰度图按亮度映射为排线密度:
  - 暗部 (低亮度): 斜线密集 → 墨黑
  - 亮部 (高亮度): 斜线稀疏/留白 → 纸白
最终呈现黑白对比的雕刻/排线效果。

做法:
  1. 灰度化 + 可选自动对比增强/阈值化
  2. 平行斜线 (默认 45°) 逐行扫描目标区域
  3. 沿线采样点处按局部亮度决定 落笔(暗)/抬笔(亮)
     用连续斜率窗口平滑 + 轻微手写抖动, 避免生硬锯齿

用法:
    python hatch_image.py 输入.jpg -o out.npy [--width 150] [--angle 45] ...
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM
from trajectory_generator import export_npy

PEN_UP_Z = -2.0
PEN_DOWN_Z = -3.5


def load_gray(path):
    from PIL import Image
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32)


def auto_contrast(gray, lo_pct=2, hi_pct=98):
    """线性拉伸对比度: 截取 lo~hi 百分位映射到 [0,255]"""
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    if hi - lo < 1:
        hi = lo + 1
    out = (gray - lo) / (hi - lo) * 255.0
    return np.clip(out, 0, 255)


def hatch_trajectory(gray_px, area_w_mm, area_h_mm,
                     angle=45.0, spacing=0.6, jitter=0.25,
                     dark_thresh=128.0, soft=24.0,
                     contrast=1.3, invert=False):
    """生成排线轨迹.

    参数 (灰度坐标: 图高 rows 对应 Y 画布上方? 本函数约定图像 (row, col):
        row=0 顶部 → 画布 Y 大 (上), 与软件一致: 预览 y 大=上方)
    gray_px: (H,W) float32 0~255
    返回: (N,3) 轨迹
    """
    Hpx, Wpx = gray_px.shape
    gray = auto_contrast(gray_px)
    # 对比度增强: 围绕中点拉伸
    gray = (gray - 128.0) * contrast + 128.0
    gray = np.clip(gray, 0, 255)
    if invert:
        gray = 255.0 - gray  # 需要反色时

    # 亮度 → 排线强度: 暗(亮度低) → 落笔
    # lum in [0,255], 阈值 dark_thresh, soft 过渡宽度
    theta = np.deg2rad(angle)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-np.sin(theta), np.cos(theta)])

    # 目标区域 (画布中心, 保持图片宽高比)
    corners = np.array([[0, 0], [area_w_mm, 0],
                        [area_w_mm, area_h_mm], [0, area_h_mm]])
    t_proj = corners @ u
    s_proj = corners @ v
    s_min, s_max = s_proj.min(), s_proj.max()
    n_lines = max(2, int(round((s_max - s_min) / spacing)) + 1)
    s_vals = np.linspace(s_min, s_max, n_lines)

    def clip_interval(s):
        lo, hi = -np.inf, np.inf
        if abs(u[0]) > 1e-9:
            a = (0 - s * v[0]) / u[0]
            b = (area_w_mm - s * v[0]) / u[0]
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        if abs(u[1]) > 1e-9:
            a = (0 - s * v[1]) / u[1]
            b = (area_h_mm - s * v[1]) / u[1]
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
        return lo, hi

    # 图像坐标映射: 画布 x∈[0,area_w] → col∈[0,Wpx), 画布 y∈[0,area_h](下→上)
    # 图像 row=0 是顶部, 画布 y 大=上 → row = (1 - y/area_h)*(Hpx-1)
    # 采样步长: 设备 10ms/帧, 固定 0.5mm/点 = 50mm/s (speed=5 基础)
    # 与 hanzi/image 轨迹一致: 帧率固定, 步长决定速度
    step = 0.5

    # ── 统一状态机: 每个落笔段前 必做 抬起→空移→落下 ──
    # 避免上一段刚画完(笔在远处落笔状态)直接跳画下一段, 造成空白区拖线
    parts = []
    pos = None          # 当前笔位置 (x,y)
    pen_down = False    # 当前是否落笔

    def pen_to_z(z, count):
        """z 过渡: 从当前 z 到目标 z 的 count 帧 (坐标不变)"""
        if pos is None:
            return None
        cur_z = PEN_DOWN_Z if pen_down else PEN_UP_Z
        if abs(cur_z - z) < 0.01:
            return None
        zs = np.linspace(cur_z, z, count)
        arr = np.column_stack([np.full(count, pos[0]), np.full(count, pos[1]), zs])
        return arr.astype(np.float32)

    def move_to(x, y, z):
        """抬笔空移到 (x,y), z 保持 (用于段间过渡)"""
        nonlocal pos
        if pos is None:
            return None
        dx, dy = x - pos[0], y - pos[1]
        dist = float(np.hypot(dx, dy))
        if dist < 0.05:
            return None
        m = max(2, int(round(dist / step)))
        xs = np.linspace(pos[0], x, m)
        ys = np.linspace(pos[1], y, m)
        arr = np.column_stack([xs, ys, np.full(m, z)]).astype(np.float32)
        pos = np.array([x, y])
        return arr

    def draw_segment(seg_x, seg_y):
        """绘制一个连续落笔段, 前面自动补 抬起/空移/落下"""
        nonlocal pos, pen_down
        if len(seg_x) < 2:
            return
        sx, sy = float(seg_x[0]), float(seg_y[0])
        # 1. 若当前落笔 → 抬起
        if pen_down:
            up = pen_to_z(PEN_UP_Z, 3)
            if up is not None:
                parts.append(up)
            pen_down = False
        # 2. 空移到段起点 (若还没到)
        if pos is not None and (abs(pos[0]-sx) > 0.05 or abs(pos[1]-sy) > 0.05):
            mv = move_to(sx, sy, PEN_UP_Z)
            if mv is not None:
                parts.append(mv)
        elif pos is None:
            pos = np.array([sx, sy])
        # 3. 落下
        dn = pen_to_z(PEN_DOWN_Z, 3)
        if dn is not None:
            parts.append(dn)
        pen_down = True
        # 4. 画线 (从段起点开始, 包含起点)
        draw = np.column_stack([seg_x, seg_y,
                                np.full(len(seg_x), PEN_DOWN_Z)]).astype(np.float32)
        parts.append(draw)
        pos = np.array([float(seg_x[-1]), float(seg_y[-1])])

    for i, s in enumerate(s_vals):
        lo, hi = clip_interval(s)
        if hi - lo < step:
            continue
        # 蛇形方向
        if i % 2 == 1:
            lo, hi = hi, lo
        n = max(2, int(round(abs(hi - lo) / step)))
        ts = np.linspace(lo, hi, n)
        xs0 = s * v[0] + ts * u[0]
        ys0 = s * v[1] + ts * u[1]

        # 采样图像亮度 (沿线每个点, 基于未抖动直线)
        cols = np.clip(xs0 / area_w_mm * (Wpx - 1), 0, Wpx - 1).astype(int)
        rows = np.clip((1.0 - ys0 / area_h_mm) * (Hpx - 1), 0, Hpx - 1).astype(int)
        lum = gray[rows, cols]

        # 落笔强度: dark when lum < dark_thresh
        strength = (dark_thresh - lum) / max(soft, 1.0)
        t = np.clip(strength, 0.0, 1.0)
        write = t  # 1=全落笔, 0=全抬笔

        # 手写抖动: 沿垂直方向 v 加平滑随机偏移 (只加给落笔候选, 亮度采样已用直线)
        jx = np.zeros(n)
        jy = np.zeros(n)
        if jitter > 0 and write.max() >= 0.5:
            rng = np.random.default_rng(1000 + i)
            k = max(3, n // 15)
            walk = np.cumsum(rng.normal(0, 1, k))
            walk -= np.linspace(walk[0], walk[-1], k)
            nz = np.interp(np.linspace(0, 1, n),
                           np.linspace(0, 1, k), walk)
            std = float(np.std(nz)) + 1e-9
            nz = nz / std * jitter
            # 两端收敛 (起收笔稳定)
            taper = np.ones(n)
            kk = max(2, n // 12)
            if kk * 2 < n:
                taper[:kk] = np.linspace(0, 1, kk)
                taper[-kk:] = np.linspace(1, 0, kk)
            nz *= taper
            jx = nz * v[0]   # 垂直方向: (-sinθ) 分量
            jy = nz * v[1]   # 垂直方向: ( cosθ) 分量

        # 分段: write > 0.5 → 落笔
        pen_state = write >= 0.5
        idxs = np.where(pen_state)[0]
        if len(idxs) == 0:
            # 整行亮部 → 无笔画, 仅确保笔抬起 (不移到行尾, 省空移帧)
            if pen_down:
                up = pen_to_z(PEN_UP_Z, 3)
                if up is not None:
                    parts.append(up)
                pen_down = False
            continue

        # 切分连续落笔子段
        segs = []
        seg_start = idxs[0]
        last = idxs[0]
        for j in idxs[1:]:
            if j - last > 1:
                segs.append((seg_start, last))
                seg_start = j
            last = j
        segs.append((seg_start, last))

        for (a0, a1) in segs:
            if a1 - a0 < 2:  # 忽略 1-2 点碎段, 避免空白噪点
                continue
            seg_x = xs0[a0:a1 + 1] + jx[a0:a1 + 1]
            seg_y = ys0[a0:a1 + 1] + jy[a0:a1 + 1]
            draw_segment(seg_x, seg_y)

        # 行结束后: 若笔落下则抬起 (不移到行尾, 下行画线段时自行空移)
        if pen_down:
            up = pen_to_z(PEN_UP_Z, 3)
            if up is not None:
                parts.append(up)
            pen_down = False

    if not parts:
        raise RuntimeError("无任何落笔段: 请检查亮度阈值")
    traj = np.concatenate(parts, axis=0).astype(np.float32)
    # 收笔抬笔
    last = traj[-1]
    up = np.array([[last[0], last[1], PEN_UP_Z]], dtype=np.float32)
    traj = np.concatenate([traj, up], axis=0)
    return traj


def main():
    parser = argparse.ArgumentParser(
        description="图片 → 排线密度黑白对比轨迹 (版画风格)")
    parser.add_argument("image", help="输入图片")
    parser.add_argument("-o", "--output", default="hatch.npy")
    parser.add_argument("--width", type=float, default=140.0,
                        help="绘制区域宽度 mm (默认140, 保持比例 ≤250 高)")
    parser.add_argument("--angle", type=float, default=45.0,
                        help="排线角度° (默认45)")
    parser.add_argument("--spacing", type=float, default=0.6,
                        help="排线间距 mm (默认0.6, 越小越密)")
    parser.add_argument("--jitter", type=float, default=0.25,
                        help="手写抖动 mm (默认0.25)")
    parser.add_argument("--dark", type=float, default=128.0,
                        help="亮度阈值 (默认128, 低于此值为暗部落笔)")
    parser.add_argument("--soft", type=float, default=30.0,
                        help="黑白过渡柔化宽度 (默认30)")
    parser.add_argument("--contrast", type=float, default=1.3,
                        help="对比度增强 (默认1.3)")
    parser.add_argument("--invert", action="store_true",
                        help="反相 (亮部排线/暗部留白)")
    args = parser.parse_args()

    gray = load_gray(args.image)
    Hpx, Wpx = gray.shape
    # 目标区域: 宽 args.width, 高按图片比例, 但 ≤250 且留 5mm 边距
    area_h = args.width * Hpx / Wpx
    max_h = CANVAS_HEIGHT_MM - 10
    if area_h > max_h:
        area_h = max_h
        area_w = max_h * Wpx / Hpx
    else:
        area_w = args.width
    # 画布中心偏移
    off_x = (CANVAS_WIDTH_MM - area_w) / 2
    off_y = (CANVAS_HEIGHT_MM - area_h) / 2

    print(f"图片: {os.path.basename(args.image)} ({Wpx}x{Hpx}px)")
    print(f"绘制区域: {area_w:.0f}x{area_h:.0f}mm @ X[{off_x:.0f},{off_x+area_w:.0f}] "
          f"Y[{off_y:.0f},{off_y+area_h:.0f}]")
    print(f"参数: 角度{args.angle:.0f}° 线距{args.spacing}mm 抖动{args.jitter}mm "
          f"阈值{args.dark:.0f} 柔化{args.soft:.0f} 对比{args.contrast}")

    traj_local = hatch_trajectory(
        gray, area_w, area_h,
        angle=args.angle, spacing=args.spacing, jitter=args.jitter,
        dark_thresh=args.dark, soft=args.soft, contrast=args.contrast,
        invert=args.invert)

    # 平移到画布中心
    traj = traj_local.copy()
    traj[:, 0] += off_x
    traj[:, 1] += off_y

    export_npy(traj, args.output)
    pen = traj[traj[:, 2] < -2.5]
    total_len = float(np.sum(np.hypot(np.diff(pen[:, 0]), np.diff(pen[:, 1]))))
    total_time_s = len(traj) * 10 / 1000
    print(f"✓ 已生成: {args.output}")
    print(f"  总帧 {len(traj)}, 落笔路径 {total_len:.0f}mm, 估算 {total_time_s:.0f}s "
          f"({total_time_s/60:.1f} 分钟)")
    print(f"  X[{traj[:,0].min():.1f},{traj[:,0].max():.1f}] "
          f"Y[{traj[:,1].min():.1f},{traj[:,1].max():.1f}]")


if __name__ == "__main__":
    main()
