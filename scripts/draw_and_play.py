#!/usr/bin/env python3
"""
一键画图: 生成轨迹 → 上传设备 → 播放

支持三种输入:
    text    : 汉字/英文文本 (按正确笔顺书写)
    image   : 图片 (轮廓提取)
    compose : 图片(上) + 文字(下) 合成

用法:
    python draw_and_play.py --type text --content "你好世界"
    python draw_and_play.py --type text --content "你好世界" -o hello.npy -s 5
    python draw_and_play.py --type image --input sun.png
    python draw_and_play.py --type compose --image sun.png --text "阳光正好" -s 5
    python draw_and_play.py --type text --content "你好" --no-play   # 仅生成+上传
    python draw_and_play.py --type text --content "你好" --no-upload # 仅生成本地

播放需设备已部署脚本 (python deploy.py) 且 SSH 免密可连。
"""

import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE_IP, DEVICE_USER, REMOTE_DIR

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "outputs")

# 软件限位 (与 device/libgantry.py 保持一致)
LIMIT_X = (-10, 185)
LIMIT_Y = (-10, 265)


def print_stats(traj: np.ndarray, name: str):
    n = len(traj)
    x_min, x_max = float(traj[:, 0].min()), float(traj[:, 0].max())
    y_min, y_max = float(traj[:, 1].min()), float(traj[:, 1].max())
    z_min, z_max = float(traj[:, 2].min()), float(traj[:, 2].max())
    est_s = n * 10 / 1000
    print(f"轨迹: {name}  {n} 帧")
    print(f"  X [{x_min:.1f}, {x_max:.1f}]  Y [{y_min:.1f}, {y_max:.1f}]  Z [{z_min:.1f}, {z_max:.1f}]")
    print(f"  估算绘制时间: {est_s:.0f} s")

    ok = (LIMIT_X[0] <= x_min and x_max <= LIMIT_X[1]
          and LIMIT_Y[0] <= y_min and y_max <= LIMIT_Y[1])
    if not ok:
        print("警告: 轨迹超出软件限位, 设备端将拒绝播放。请调整字体/画布参数。",
              file=sys.stderr)


def gen_trajectory(args) -> str:
    """生成轨迹 NPY, 返回本地绝对路径"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    name = args.output or "trajectory.npy"
    out = os.path.join(OUTPUT_DIR, name)

    if args.type == "text":
        from hanzi_to_trajectory import text_to_trajectory, export_npy
        if not args.content:
            print("错误: --type text 需要 --content", file=sys.stderr)
            sys.exit(1)
        traj = text_to_trajectory(
            args.content, font_height_mm=args.font_height, speed=args.speed)
        export_npy(traj, out)
    elif args.type == "image":
        from image_processor import load_image, extract_contours, extract_skeleton_contours
        from trajectory_generator import contours_to_trajectory, export_npy
        if not args.input:
            print("错误: --type image 需要 --input 图片路径", file=sys.stderr)
            sys.exit(1)
        img = load_image(args.input)
        h, w = img.shape[:2]
        if args.mode == "线条骨架":
            _, contours = extract_skeleton_contours(img)
        else:
            _, contours = extract_contours(img)
        if not contours:
            print("错误: 图片未提取到任何轮廓", file=sys.stderr)
            sys.exit(1)
        traj = contours_to_trajectory(contours, w, h,
                                      step_mm=0.1 * args.speed,
                                      fit_mode=args.fit)
        export_npy(traj, out)
    elif args.type == "compose":
        if not args.input or not args.content:
            print("错误: --type compose 需要 --image 和 --text", file=sys.stderr)
            sys.exit(1)
        r = subprocess.run(
            [sys.executable, os.path.join(SCRIPT_DIR, "compose.py"),
             "-i", args.input, "-t", args.content, "-o", out,
             "-s", str(args.speed), "-m", args.mode],
            check=False)
        if r.returncode != 0:
            sys.exit(r.returncode)
    else:
        print(f"错误: 未知类型 {args.type}", file=sys.stderr)
        sys.exit(1)

    traj = np.load(out).astype(np.float64)
    print_stats(traj, name)
    return out


def upload(path: str, host: str, remote_dir: str):
    subprocess.run(["scp", "-O", path, f"{host}:{remote_dir}/"], check=True)
    print(f"✓ 已上传 {os.path.basename(path)} -> {host}:{remote_dir}/")


def play(name: str, host: str, remote_dir: str):
    cmd = f"cd {remote_dir} && python3 play_trajectory.py {name}"
    print(f"▶ 播放: ssh {host} \"{cmd}\"")
    subprocess.run(["ssh", host, cmd], check=True)


def main():
    parser = argparse.ArgumentParser(
        description="一键画图: 生成轨迹 → 上传设备 → 播放",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  %(prog)s --type text --content \"你好世界\"\n"
            "  %(prog)s --type image --input sun.png --speed 5\n"
            "  %(prog)s --type compose --image sun.png --text \"阳光正好\"\n"
        ),
    )
    parser.add_argument("--type", required=True, choices=["text", "image", "compose"],
                        help="绘制类型")
    parser.add_argument("--content", "--text", dest="content",
                        help="文本内容 (text/compose)")
    parser.add_argument("--input", "--image", dest="input",
                        help="图片路径 (image/compose)")
    parser.add_argument("-o", "--output", default=None,
                        help="输出 NPY 文件名 (默认 trajectory.npy)")
    parser.add_argument("-s", "--speed", type=float, default=5.0,
                        help="速度倍率 (默认 5 = 50mm/s, 10 = 100mm/s)")
    parser.add_argument("-f", "--font-height", type=float, default=None,
                        help="字高 mm (text, 默认自动)")
    parser.add_argument("-m", "--mode", default="线条骨架",
                        choices=["Canny边缘", "线条骨架"],
                        help="图片处理模式 (默认 线条骨架)")
    parser.add_argument("--fit", default="居中留白",
                        choices=["居中留白", "拉伸填满"],
                        help="图片适配方式 (默认 居中留白)")
    parser.add_argument("--ip", default=DEVICE_IP, help=f"设备 IP (默认 {DEVICE_IP})")
    parser.add_argument("--user", default=DEVICE_USER, help=f"SSH 用户 (默认 {DEVICE_USER})")
    parser.add_argument("--dir", default=REMOTE_DIR, help=f"远端目录 (默认 {REMOTE_DIR})")
    parser.add_argument("--no-play", action="store_true", help="仅生成+上传, 不播放")
    parser.add_argument("--no-upload", action="store_true", help="仅本地生成, 不传设备")
    args = parser.parse_args()

    host = f"{args.user}@{args.ip}"

    # 1. 生成轨迹
    path = gen_trajectory(args)
    if args.no_upload:
        print(f"✓ 已生成本地轨迹: {path}")
        return

    # 2. 上传设备
    upload(path, host, args.dir)
    if args.no_play:
        print("完成 (未播放)")
        return

    # 3. 播放
    play(os.path.basename(path), host, args.dir)
    print("✓ 绘制指令已发送")


if __name__ == "__main__":
    main()
