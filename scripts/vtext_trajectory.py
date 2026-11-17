#!/usr/bin/env python3
"""竖排文字 → 绘制轨迹 (传统版式: 从左往右读的列序 = 从右往左排, 每列自上而下)

用法:
  python3 vtext_trajectory.py 文本.md -o out.npy [--char-h 12] [--speed 5]
文本文件: 每行一列 (第一行 = 最右列)。标点会被替换为空格(不绘制)。
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from trajectory_generator import (_font_text_into_block, _z_ramp, _move_xy,
                                  _move_xy_auto,
                                  PEN_DOWN_Z, PEN_UP_Z, RAMP_STEPS, export_npy)

PUNCT = "，。、；：！？「」【】（）〈〉《》·—～,.!?;:\"'()[]<>"


def vtext_trajectory(columns, char_h=None, canvas_w=150.0, canvas_h=250.0,
                     margin_x=18.0, margin_y=16.0, speed=5.0, col_gap=0.55,
                     valign="top", char_gap=0.20, center_y=False, move_vmax=3.0, move_thresh=30.0):
    """columns: 列列表(第0列 = 最右列)。返回 (N,3) 轨迹(mm)

    valign='top'    各列齐顶(传统碑式)
    valign='center' 各列在整块高度内各自上下居中(长短不齐时视觉更平衡)
    char_gap        同一列内相邻两字的间距 (占字高的比例, 默认 0.20 = 字高的 20%)
    center_y        整块在纸面上下自动居中 (自动算 margin_y, 无需手填)
    """
    n = len(columns)
    max_chars = max(len(c) for c in columns)
    if char_h is None:                       # 自适应字高: 同时满足"最长列放得下"和"所有列放得下"
        char_h = min((canvas_h - 2 * margin_y) / (max_chars + (max_chars - 1) * char_gap),
                     (canvas_w - 2 * margin_x) / (n * (1 + col_gap)))
    gap = char_h * char_gap
    adv = char_h + gap                       # 列内逐字推进量
    col_w = char_h * (1 + col_gap)
    block_w = col_w * (n - 1) + char_h
    block_h = max_chars * char_h + (max_chars - 1) * gap
    if center_y:                             # 整块上下居中
        margin_y = (canvas_h - block_h) / 2.0
    x_start = (canvas_w - block_w) / 2.0
    top = canvas_h - margin_y

    pieces = []
    for i, col in enumerate(columns):        # i=0 → 最右列
        x = x_start + (n - 1 - i) * col_w
        col_h = len(col) * char_h + (len(col) - 1) * gap
        y_top0 = top
        if valign == "center":
            y_top0 = top - (block_h - col_h) / 2.0
        for k, ch in enumerate(col):         # 每列自上而下
            y_top = y_top0 - k * adv
            y_bot = y_top - char_h
            p = _font_text_into_block(ch, (x, y_bot, x + char_h, y_top),
                                      lambda pts: pts, font_mm=char_h, speed=speed,
                                      fit="contain")
            if p is not None and len(p) > 1:
                pieces.append(p)
    if not pieces:
        return None
    segs, prev = [], None
    for p in pieces:
        if prev is not None:
            segs.append(_z_ramp(prev, PEN_DOWN_Z, PEN_UP_Z, RAMP_STEPS))
            mv = _move_xy_auto(prev, p[0, :2], 0.5, move_vmax, move_thresh)
            if len(mv) > 0:
                segs.append(mv)
        segs.append(p)
        prev = p[-1, :2]
    return np.concatenate(segs, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="文本文件 (每行一列, 第一行=最右列)")
    ap.add_argument("-o", "--out", default="outputs/vtext.npy")
    ap.add_argument("--char-h", type=float, default=None, help="字高 mm (默认自适应)")
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--margin-x", type=float, default=18.0)
    ap.add_argument("--margin-y", type=float, default=16.0)
    ap.add_argument("--char-gap", type=float, default=0.20,
                    help="列内字与字的间距, 占字高比例 (默认 0.20); 调大→字距更疏")
    ap.add_argument("--center-y", action="store_true",
                    help="整块在纸面上下自动居中 (忽略 --margin-y)")
    ap.add_argument("--move-vmax", type=float, default=3.0,
                    help="长距离空移(换行/换列)的巡航点距 mm/点; 3.0≈300mm/s (默认), "
                         "起止段自动加减速; 设 0 关闭(全程匀速 0.5mm/点=50mm/s)")
    ap.add_argument("--move-thresh", type=float, default=30.0,
                    help="超过此距离(mm)的空移才启用加减速 (默认 30mm); "
                         "字与字之间/笔画之间的短移动保持写字速度不变")
    ap.add_argument("--valign", choices=["top", "center"], default="top",
                    help="top=各列齐顶(传统); center=各列在块内上下居中(长短不齐时更平衡)")
    args = ap.parse_args()

    cols = []
    for line in open(args.src, encoding="utf-8"):
        s = "".join((" " if ch in PUNCT else ch) for ch in line.strip())
        s = "".join(s.split())          # 去掉标点产生的空格 (竖排不留空)
        if s:
            cols.append(s)
    traj = vtext_trajectory(cols, char_h=args.char_h, speed=args.speed,
                            margin_x=args.margin_x, margin_y=args.margin_y,
                            valign=args.valign, char_gap=args.char_gap,
                            center_y=args.center_y,
                            move_vmax=(args.move_vmax if args.move_vmax > 0 else None),
                            move_thresh=args.move_thresh)
    if traj is None:
        print("错误: 未生成轨迹", file=sys.stderr)
        sys.exit(1)
    export_npy(traj, args.out)
    px, py = traj[:, 0], traj[:, 1]
    print(f"列数 {len(cols)}  最长 {max(len(c) for c in cols)} 字")
    print(f"轨迹: {args.out}  {len(traj)} 帧")
    print(f"  X [{px.min():.1f}, {px.max():.1f}]  Y [{py.min():.1f}, {py.max():.1f}]")
    print(f"  估算绘制时间: {len(traj) * 0.01:.0f} s")


if __name__ == "__main__":
    main()
