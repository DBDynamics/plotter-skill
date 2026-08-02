"""
预判 NPY 轨迹文件的尺寸和限位适配情况
用法:
    python check_traj.py <file.npy>
"""
import numpy as np
import sys
import os

# 与 libgantry 保持一致
LIMIT_X = (-10, 185)
LIMIT_Y = (-10, 265)
LIMIT_Z = (-3.5, 0.5)

Z_THRESH = -1.5   # 下笔判断阈值

def main():
    if len(sys.argv) < 2:
        print("用法: python check_traj.py <file.npy>")
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"错误: 文件不存在 - {path}")
        sys.exit(1)

    raw = np.load(path).astype(np.float64)
    n = len(raw)

    print(f"文件: {os.path.basename(path)}")
    print(f"点数: {n}")
    print()

    # ── XYZ 范围 ──
    x_min, x_max = raw[:, 0].min(), raw[:, 0].max()
    y_min, y_max = raw[:, 1].min(), raw[:, 1].max()
    z_min, z_max = raw[:, 2].min(), raw[:, 2].max()

    span_x = x_max - x_min
    span_y = y_max - y_min
    span_z = z_max - z_min

    print(f"X: {x_min:.1f} ~ {x_max:.1f}  (跨度 {span_x:.1f} mm)")
    print(f"Y: {y_min:.1f} ~ {y_max:.1f}  (跨度 {span_y:.1f} mm)")
    print(f"Z: {z_min:.1f} ~ {z_max:.1f}  (跨度 {span_z:.1f} mm)")
    print()

    # ── 限位检查 ──
    x_ok = LIMIT_X[0] <= x_min and x_max <= LIMIT_X[1]
    y_ok = LIMIT_Y[0] <= y_min and y_max <= LIMIT_Y[1]
    z_ok = LIMIT_Z[0] <= z_min and z_max <= LIMIT_Z[1]

    def fmt(v, lo, hi):
        if v:
            return f"✅ {lo:.0f}~{hi:.0f}"
        else:
            over = max(0, x_max - LIMIT_X[1], LIMIT_X[0] - x_min,
                             y_max - LIMIT_Y[1], LIMIT_Y[0] - y_min,
                             z_max - LIMIT_Z[1], LIMIT_Z[0] - z_min)
            return f"❌ 超出限位 {over:.0f} mm"

    print(f"限位: X {LIMIT_X}  Y {LIMIT_Y}  Z {LIMIT_Z}")
    print(f"适配: X {fmt(x_ok, *LIMIT_X)}")
    print(f"      Y {fmt(y_ok, *LIMIT_Y)}")
    print(f"      Z {fmt(z_ok, *LIMIT_Z)}")
    print()

    # ── 下笔段统计 ──
    z_down = raw[:, 2] <= Z_THRESH
    segments = []
    i = 0
    while i < n:
        if z_down[i]:
            start = i
            while i < n and z_down[i]:
                i += 1
            if i - start >= 3:
                segments.append(raw[start:i])
        else:
            i += 1

    total_draw_pts = sum(len(s) for s in segments)
    total_draw_len = 0.0
    if segments:
        total_draw_len = sum(
            np.sum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1))
            for s in segments
        )

    print(f"下笔段数: {len(segments)}")
    print(f"下笔点数: {total_draw_pts} / {n}")
    print(f"绘制总路径: {total_draw_len:.0f} mm")
    print()

    # ── 耗时估算 ──
    # PDO 发送: 每点 ~10ms
    pdo_time_s = n * 0.010
    # 段间移动: 每段 ~0.05s(抬笔) + ~0.05s(movl)
    travel_time_s = len(segments) * 0.10 if segments else 0
    total_time_s = pdo_time_s + travel_time_s

    print(f"PDO 发送: {pdo_time_s:.1f} s")
    print(f"段间移动: {travel_time_s:.1f} s")
    print(f"预估总时间: {total_time_s:.1f} s")
    print()

    # ── 是否需要缩放 ──
    if not (x_ok and y_ok):
        avail_x = LIMIT_X[1] - LIMIT_X[0]
        avail_y = LIMIT_Y[1] - LIMIT_Y[0]
        sx = avail_x / span_x if span_x > 0 else 1
        sy = avail_y / span_y if span_y > 0 else 1
        suggested = min(sx, sy) * 0.95
        print(f"建议缩放系数: {suggested:.3f}")
        print(f"  使用: python play_trajectory.py {os.path.basename(path)} {suggested:.3f}")
    else:
        print("直接在限位内，无需缩放。")
        print(f"  使用: python play_trajectory.py {os.path.basename(path)}")


if __name__ == "__main__":
    main()
