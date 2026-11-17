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


def split_replace_text(s: str):
    """'文本1;文本2;...' → ['文本1', '文本2'] (None/空 → None)"""
    if not s:
        return None
    parts = [p.strip() for p in s.replace("；", ";").split(";")]
    parts = [p for p in parts if p]
    return parts or None


def load_text_blocks(path: str):
    """读取 --text-blocks 的 JSON: [{"text":..., "box":[x0,y0,x1,y1], "dir":"h"|"v"}, ...]"""
    if not path:
        return None
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for b in data:
        out.append(dict(text=b["text"], box=[float(v) for v in b["box"]],
                        dir=b.get("dir", "h"), angle=float(b.get("angle", 0.0))))
    return out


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


def hatch_args(args) -> list:
    """把 hatch 相关参数转成 hatch_image.py 的命令行参数列表"""
    out = []
    if args.width:
        out += ["--width", str(args.width)]
    if args.angle is not None:
        out += ["--angle", str(args.angle)]
    if args.spacing is not None:
        out += ["--spacing", str(args.spacing)]
    if args.jitter is not None:
        out += ["--jitter", str(args.jitter)]
    if args.dark is not None:
        out += ["--dark", str(args.dark)]
    if args.soft is not None:
        out += ["--soft", str(args.soft)]
    if args.contrast is not None:
        out += ["--contrast", str(args.contrast)]
    if args.invert:
        out += ["--invert"]
    return out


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
        from trajectory_generator import contours_to_trajectory, export_npy, whiteout_boxes
        if not args.input:
            print("错误: --type image 需要 --input 图片路径", file=sys.stderr)
            sys.exit(1)
        img = load_image(args.input)
        h, w = img.shape[:2]
        if args.mode == "线条骨架":
            _, contours = extract_skeleton_contours(
                img, binary_thresh=args.skeleton_thresh, min_len=args.min_len)
        else:
            _, contours = extract_contours(img)
        if not contours:
            print("错误: 图片未提取到任何轮廓", file=sys.stderr)
            sys.exit(1)
        blocks = load_text_blocks(args.text_blocks)
        traj = contours_to_trajectory(contours, w, h,
                                      step_mm=0.1 * args.speed,
                                      fit_mode=args.fit,
                                      order_mode=args.order,
                                      replace_texts=split_replace_text(args.replace_text),
                                      replace_blocks=blocks)
        export_npy(traj, out)
    elif args.type == "compose":
        if not args.input or not args.content:
            print("错误: --type compose 需要 --image 和 --text", file=sys.stderr)
            sys.exit(1)
        r = subprocess.run(
            [sys.executable, os.path.join(SCRIPT_DIR, "compose.py"),
             "-i", args.input, "-t", args.content, "-o", out,
             "-s", str(args.speed), "-m", args.mode]
            + (["--text-top"] if args.text_top else [])
            + (["--char-h", str(args.char_h)] if args.char_h else [])
            + (["--max-img-h", str(args.max_img_h)] if args.max_img_h else [])
            + (["--order", args.order] if args.order else [])
            + (["--replace-text", args.replace_text] if args.replace_text else [])
            + (["--adaptive"] if args.adaptive else []),
            check=False)
        if r.returncode != 0:
            sys.exit(r.returncode)
    elif args.type == "hatch":
        # 图片 → 排线密度黑白对比 (版画风格)
        if not args.input:
            print("错误: --type hatch 需要 --input 图片路径", file=sys.stderr)
            sys.exit(1)
        r = subprocess.run(
            [sys.executable, os.path.join(SCRIPT_DIR, "hatch_image.py"),
             args.input, "-o", out]
            + hatch_args(args),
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
            '  %(prog)s --type text --content "你好世界"\n'
            "  %(prog)s --type image --input sun.png --speed 5\n"
            '  %(prog)s --type compose --image sun.png --text "阳光正好"\n'
            "  %(prog)s --type hatch --input che.jpg --width 90 --spacing 0.5\n"
            "  %(prog)s --type hatch --input che.jpg --angle -45 --spacing 0.5  # 交叉排线第二层\n"
        ),
    )
    parser.add_argument("--type", required=True, choices=["text", "image", "compose", "hatch"],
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
    parser.add_argument("--char-h", type=float, default=None,
                        help="compose: 手动指定文字字高 mm (默认自动, 上限12mm)")
    parser.add_argument("--max-img-h", type=float, default=None,
                        help="compose: 手动限制图片最大高度 mm (竖长图时留文字空间)")
    parser.add_argument("--adaptive", action="store_true",
                        help="compose: 照片转单线 (线条骨架用自适应阈值, 避免暗区噪声)")
    parser.add_argument("-m", "--mode", default="线条骨架",
                        choices=["Canny边缘", "线条骨架"],
                        help="图片处理模式 (默认 线条骨架)")
    parser.add_argument("--text-top", action="store_true",
                        help="compose: 文字在上、图片在下 (默认: 图片在上、文字在下)")
    # ── hatch 排线参数 (仅 --type hatch 生效) ──
    parser.add_argument("--width", type=float, default=None,
                        help="hatch: 绘制区域宽 mm (默认140, 高按图片比例自适应)")
    parser.add_argument("--angle", type=float, default=None,
                        help="hatch: 排线角度° (默认45, 反向叠加用 -45)")
    parser.add_argument("--spacing", type=float, default=None,
                        help="hatch: 排线间距 mm (默认0.6, 越小越密)")
    parser.add_argument("--jitter", type=float, default=None,
                        help="hatch: 手写抖动 mm (默认0.25)")
    parser.add_argument("--dark", type=float, default=None,
                        help="hatch: 亮度阈值 (默认128, 低于此值为暗部落笔)")
    parser.add_argument("--soft", type=float, default=None,
                        help="hatch: 黑白过渡柔化宽度 (默认30)")
    parser.add_argument("--contrast", type=float, default=None,
                        help="hatch: 对比度增强 (默认1.3)")
    parser.add_argument("--invert", action="store_true",
                        help="hatch: 反相 (亮部排线/暗部留白)")
    parser.add_argument("--fit", default="居中留白",
                        choices=["居中留白", "拉伸填满"],
                        help="图片适配方式 (默认 居中留白)")
    parser.add_argument("--order", default="semantic",
                        choices=["semantic", "weighted", "nearest"],
                        help="绘制顺序: semantic 语义元素(默认,先主体后标注,逐个画完整) | "
                             "weighted 尺寸加权就近 | nearest 最近邻")
    parser.add_argument("--replace-text", default=None,
                        help="图内文字替换: 按 上→下/左→右 顺序给出各文字块内容, 用 ; 分隔; "
                             "图中原有文字会被剔除, 改用字体按笔顺在相同位置书写")
    parser.add_argument("--text-blocks", default=None,
                        help="精确指定文字块(JSON 文件): "
                             '[{"text":"夜十时许","box":[x0,y0,x1,y1],"dir":"v"}, ...]; '
                             "按 box 把原文字涂白后用手写体重写, 适合背景有纹理/竖排文字的图")
    parser.add_argument("--skeleton-thresh", type=int, default=120,
                        help="线条骨架二值化阈值 (默认 120); 调小(如 60)可滤掉浅色背景纹理")
    parser.add_argument("--min-len", type=int, default=10,
                        help="忽略短于此像素长度的轮廓 (默认 10); 调大可滤掉细碎纹理")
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
