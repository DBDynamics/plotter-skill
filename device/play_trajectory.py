"""
播放 trajectory.npy 轨迹文件（自动缩放适配限位）
"""
from libgantry import Gantry
import numpy as np
import os
import sys
import struct
import time
import argparse

# 软件限位（与 libgantry 保持一致）
LIMIT_X = (-10, 185)
LIMIT_Y = (-10, 265)

def find_drawing_segments(traj, z_thresh=-1.5):
    """提取下笔段（Z <= z_thresh 的连续点）"""
    z_down = traj[:, 2] <= z_thresh

    segments = []
    i = 0
    while i < len(traj):
        if z_down[i]:
            seg_start = i
            while i < len(traj) and z_down[i]:
                i += 1
            seg = traj[seg_start:i]
            if len(seg) >= 3:
                segments.append(seg)
        else:
            i += 1

    return segments

def pdo_stream(g, points):
    """通过PDO流式发送一组轨迹点"""
    if len(points) < 2:
        return

    g.m._sip_buf_ready_flag = 0
    try:
        for i in range(len(points)):
            px, py, pz = points[i]
            tp0 = px * g.k[0] + g.home_offset[0]
            tp1 = px * g.k[1] + g.home_offset[1]
            tp2 = py * g.k[2] + g.home_offset[2]
            tp3 = pz * g.k[3] + g.home_offset[3]

            g._last_position = [tp0, tp1, tp2, tp3]

            tx_buf = bytearray(256)
            struct.pack_into('i', tx_buf, 0, int(tp0))
            struct.pack_into('i', tx_buf, 4, int(tp1))
            struct.pack_into('i', tx_buf, 8, int(tp2))
            struct.pack_into('i', tx_buf, 12, int(tp3))

            ret = g.m._sendPDOMsg(tx_buf)
            if ret > 8:
                time.sleep(0.01)
    finally:
        g.m._sip_buf_ready_flag = 1
        # 零位移插补同步位置寄存器
        for mid in range(4):
            g.m.setKeyFrame(axis_num=mid, key_time=0,
                            key_position=g._last_position[mid])
            g.m.setKeyFrame(axis_num=mid, key_time=1,
                            key_position=g._last_position[mid])
        g.m.processInterpolation()
        g.m.waitSIP(0)
        g._last_xyz = [points[-1, 0], points[-1, 1], points[-1, 2]]

def main():
    parser = argparse.ArgumentParser(description="播放轨迹 NPY 文件")
    parser.add_argument("file", nargs="?", default=None,
                        help="轨迹 NPY 文件路径 (默认: trajectory.npy)")
    args = parser.parse_args()

    traj_file = args.file or os.path.join(os.path.dirname(__file__), "trajectory.npy")

    print(f"加载轨迹: {traj_file}")
    traj = np.load(traj_file).astype(np.float64)
    print(f"轨迹范围: X[{traj[:,0].min():.1f},{traj[:,0].max():.1f}] "
          f"Y[{traj[:,1].min():.1f},{traj[:,1].max():.1f}] "
          f"Z[{traj[:,2].min():.1f},{traj[:,2].max():.1f}]")

    # 检查限位
    for i in range(len(traj)):
        x, y, z = traj[i]
        if not (LIMIT_X[0] <= x <= LIMIT_X[1] and LIMIT_Y[0] <= y <= LIMIT_Y[1]):
            print(f"警告: 点 {i} ({x:.1f},{y:.1f}) 超出限位!")
            return

    # 提取下笔段
    segments = find_drawing_segments(traj)
    print(f"下笔段数: {len(segments)}")
    total_pts = sum(len(s) for s in segments)
    total_len = sum(np.sum(np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1)) for s in segments)
    print(f"下笔总点数: {total_pts}, 总路径: {total_len:.0f} mm")

    g = Gantry()
    try:
        g.enable()  # 自动使能电机 (幂等, 无需单独运行 enable.py)
        for idx, seg in enumerate(segments):
            sx, sy = seg[0, 0], seg[0, 1]
            ex, ey = seg[-1, 0], seg[-1, 1]
            print(f"\n--- 段 {idx+1}/{len(segments)}: {len(seg)} 点 ---")

            # 在原位快速抬笔（Z回到0，XY不动）
            g.pen_up(0.02)

            # 快速移动到下一段起点
            g.movl([sx, sy, 0], 0.05, v_max=400)

            # PDO流播放整段轨迹
            pdo_stream(g, seg)

            print(f"  完成: ({sx:.0f},{sy:.0f}) -> ({ex:.0f},{ey:.0f})")

        print("\n全部绘制完成，回到原点")
        g.movl([0, 0, 0], 0.2, v_max=400)

    finally:
        g.stop()
        print("资源已释放")

if __name__ == "__main__":
    main()
