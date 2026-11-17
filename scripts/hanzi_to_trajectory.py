#!/usr/bin/env python3
"""
汉字文本 → 书写轨迹 NPY 文件

基于 Hanzi Writer Data (Make Me a Hanzi) 的笔画顺序数据，
按正确笔顺生成 [X_mm, Y_mm, Z] 书写轨迹。

用法:
    python hanzi_to_trajectory.py 你好 -o output.npy
    python hanzi_to_trajectory.py 永字八法 --info     # 仅查笔画信息

数据源: https://github.com/chanind/hanzi-writer-data (CC BY 4.0)
"""

import argparse
import json
import os
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np

from trajectory_generator import (
    _resample_contour,
    _z_ramp,
    _move_xy,
    export_npy,
    PEN_UP_Z,
)
from config import CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM
import latin_render
import tegaki_render

# ── 常量 ──
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hanzi"
)
CDN_URL = "https://cdn.jsdelivr.net/npm/hanzi-writer-data@latest/{}.json"
CHAR_SIZE = 1024  # SVG 坐标空间 1024×1024
CHAR_HEIGHT_RATIO = 0.75  # 单字字高占画布比例
CHAR_SPACING_RATIO = 0.20  # 字间距为字宽的百分比

# ── 书写优化参数 (覆盖 trajectory_generator 的默认值) ──
HANZI_PEN_UP_Z = -2.0        # 抬笔高度 (mm), 保留少许压力减少过渡抖动
HANZI_PEN_DOWN_Z = -3.5      # 落笔高度 (mm), 落纸压力
HANZI_RAMP_STEPS = 3          # 抬/落笔过渡步数, 原 5 (50ms → 30ms)
HANZI_STEP_DIST_MM = 0.1      # 等距采样步长 (mm), 基础精度, speed 倍率放大
INTER_CHAR_STEP_MM = 0.1     # 字间空移步长 (mm), 基础精度, speed 倍率放大

# ══════════════════════════════════════════════════
#  数据加载
# ══════════════════════════════════════════════════

def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _is_hanzi(char: str) -> bool:
    """判断字符是否在 CJK 统一表意文字范围内"""
    return '\u4e00' <= char <= '\u9fff' or '\u3400' <= char <= '\u4dbf'


def _is_latin(char: str) -> bool:
    """判断字符是否为可绘制的 ASCII 拉丁字符 (字母/数字/常用标点)"""
    return 33 <= ord(char) <= 126


def _is_drawable(char: str) -> bool:
    """判断字符是否支持绘制 (汉字 或 拉丁字符)"""
    return _is_hanzi(char) or _is_latin(char)


# 拉丁字符数据文件统一用 u{ord}.json (Windows 大小写不敏感, 避免 A/a 互相覆盖)
def _char_file_name(char: str) -> str:
    return f"u{ord(char)}" if _is_latin(char) else char


def load_char_data(char: str) -> dict:
    """从本地缓存或 CDN 加载单个字符的笔画数据"""
    path = os.path.join(DATA_DIR, f"{_char_file_name(char)}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # 从 CDN 下载
    url = CDN_URL.format(urllib.request.quote(char))
    print(f"  ↓ 下载 {char} ...", end=" ", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError:
        # 回退: 跳过 SSL 验证 (Buildroot 缺少 CA 证书)
        ctx = ssl._create_unverified_context()
        try:
            with urllib.request.urlopen(url, timeout=10, context=ctx) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e2:
            print(f"失败: {e2}")
            raise RuntimeError(f"无法获取汉字 '{char}' 的数据")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("✓")
    return data


# ══════════════════════════════════════════════════
#  笔画 → 轨迹 (单字)
# ══════════════════════════════════════════════════

def _get_char_bbox(medians: list) -> tuple[float, float, float, float]:
    """获取汉字在 SVG 坐标系中的包围盒 (min_x, min_y, max_x, max_y)"""
    all_x, all_y = [], []
    for stroke in medians:
        for pt in stroke:
            all_x.append(pt[0])
            all_y.append(pt[1])
    return min(all_x), min(all_y), max(all_x), max(all_y)


def _catmull_rom_chain(pts: np.ndarray) -> np.ndarray:
    """
    Catmull-Rom 样条插值, 生成穿过所有控制点的平滑曲线。
    仅依赖于 numpy, 产生 C1 连续曲线。

    参数:
        pts: (N, 2) 控制点数组, N >= 2
    返回:
        (M, 2) 插值后的密集点序列
    """
    n = len(pts)
    if n < 3:
        return pts

    # 估算总弧长, 确定插值密度 (~0.5mm 间距)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(np.sum(seg_lens))
    target_count = max(n, int(np.round(total_len / 0.5)))

    # Catmull-Rom 需要 4 个控制点, 首尾用外推虚拟点补齐
    p0 = 2 * pts[0] - pts[1]        # 起点外推
    p3 = 2 * pts[-1] - pts[-2]      # 终点外推
    extended = np.vstack([p0.reshape(1, -1), pts, p3.reshape(1, -1)])

    result = []
    for i in range(n - 1):
        p0, p1, p2, p3 = extended[i], extended[i+1], extended[i+2], extended[i+3]
        # 当前段分配的采样点数 ≈ 占总长度比例
        seg_len = seg_lens[i]
        seg_pts = max(2, int(np.round(target_count * seg_len / total_len)))
        for j in range(seg_pts):
            t = j / seg_pts
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                2 * p1[0] + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                2 * p1[1] + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            result.append([x, y])

    result.append([pts[-1, 0], pts[-1, 1]])
    return np.array(result, dtype=np.float32)


def _generate_char_trajectory(
    char: str,
    scale: float,
    offset_x: float,
    offset_y: float,
    char_height_mm: float,
    svg_bbox: tuple,
    speed: float = 1.0,
    vertical_center: bool = True,
) -> np.ndarray:
    """生成单个字符的书写轨迹, 返回 (N, 3)"""
    data = load_char_data(char)
    medians = data.get("medians")
    if not medians:
        raise ValueError(f"字符 '{char}' 没有 medians 数据")

    min_x, min_y_svg, max_x, max_y_svg = svg_bbox
    # 使用优化后的常量
    pdz = HANZI_PEN_DOWN_Z
    puz = HANZI_PEN_UP_Z
    rst = HANZI_RAMP_STEPS
    step = HANZI_STEP_DIST_MM * speed

    segments = []
    prev_end = None

    for stroke_pts in medians:
        pts = np.array(stroke_pts, dtype=np.float32)
        if len(pts) < 2:
            continue

        # 1. Catmull-Rom 样条平滑 (生成流畅曲线)
        pts = _catmull_rom_chain(pts)

        # 2. 坐标变换 (plotter Y-down)
        # 机器端 Y 轴方向与软件约定相反 (npy y 大 = 纸上靠上),
        # 且拉丁与汉字数据 y 方向相反:
        #   英文: 数据 Y-down (标准 SVG), 机器翻转显示 → 生成端必须
        #         围绕 SVG 基线 y=1024 翻转, 基线保持不变
        #   汉字: 数据 Y-up (y 大=上), 天生与机器显示相反 → 生成端
        #         不翻转即可在纸上正立
        # 垂直定位:
        #   汉字统一按"字框底部"对齐基线: canvas_y = y_svg*scale + base_y
        #   (字框底部 y=0 → base_y, 字框顶部 y=1024 → base_y+字高)。
        #   修复: 旧实现用 y_shift=1024-min_y 把"笔画最低点"对齐基线,
        #   导致笔画偏下的字(如"一"横画 y[372,434])被压到字框最底部,
        #   字不居中。新实现所有字共享同一字框, 笔画在框内自然位置。
        if _is_latin(char):
            y_svg = 2 * 1024.0 - pts[:, 1]
            y_shift = (1024.0 - min_y_svg) if vertical_center else 0.0
        else:
            y_svg = pts[:, 1]
            y_shift = 1024.0 if vertical_center else 0.0
        canvas_x = (pts[:, 0] - min_x) * scale + offset_x
        canvas_y = (y_svg + y_shift) * scale + offset_y
        pts_mm = np.column_stack([canvas_x, canvas_y])

        # 3. 等距重采样 (保证电机匀速)
        resampled = _resample_contour(pts_mm, step)
        if len(resampled) < 2:
            continue

        # 夹紧到画布
        resampled = np.clip(resampled, 0, [CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM])

        # 4. Z 轴控制 + 画线
        if prev_end is not None:
            segments.append(_z_ramp(prev_end, pdz, puz, rst))
            move = _move_xy(prev_end, resampled[0], step)
            if len(move) > 0:
                segments.append(move)
            segments.append(_z_ramp(resampled[0], puz, pdz, rst))
        else:
            segments.append(_z_ramp(resampled[0], puz, pdz, rst))

        draw = np.column_stack([
            resampled[:, 0],
            resampled[:, 1],
            np.full(len(resampled), pdz, dtype=np.float32),
        ])
        segments.append(draw)
        prev_end = resampled[-1]

    if prev_end is not None:
        segments.append(_z_ramp(prev_end, pdz, puz, rst))

    if not segments:
        return np.empty((0, 3), dtype=np.float32)

    traj = np.concatenate(segments, axis=0).astype(np.float32)

    # 去重
    if len(traj) > 1:
        same = np.all(np.abs(np.diff(traj, axis=0)) < 1e-4, axis=1)
        keep = np.ones(len(traj), dtype=bool)
        keep[1:] = ~same
        traj = traj[keep]

    return traj


# ══════════════════════════════════════════════════
#  单行 → 轨迹
# ══════════════════════════════════════════════════

def _hanzi_move(from_pt: np.ndarray, to_pt: np.ndarray, speed: float = 1.0) -> np.ndarray:
    """匀速空移, Z=HANZI_PEN_UP_Z, 步长=INTER_CHAR_STEP_MM*speed, 返回 (m, 3)"""
    step = INTER_CHAR_STEP_MM * speed
    vec = np.array(to_pt, dtype=np.float64) - np.array(from_pt, dtype=np.float64)
    dist = float(np.linalg.norm(vec))
    if dist < 0.01:
        return np.empty((0, 3), dtype=np.float32)
    n = max(2, int(np.round(dist / step)))
    xs = np.linspace(from_pt[0], to_pt[0], n)
    ys = np.linspace(from_pt[1], to_pt[1], n)
    zs = np.full(n, HANZI_PEN_UP_Z, dtype=np.float32)
    return np.column_stack([xs, ys, zs]).astype(np.float32)


def _split_segments(text: str) -> list[tuple[str, str]]:
    """将文本按连续同类字符切段: ('hanzi', 中文段) / ('latin', 英文段含空格)

    不可绘制字符 (标点等) 直接跳过; 纯空格段忽略。
    """
    segs = []
    cur_kind = None
    cur = []

    def flush():
        nonlocal cur
        if cur and cur_kind not in (None, 'other'):
            seg = ''.join(cur)
            if cur_kind == 'latin' and not seg.strip():
                # 纯空格段: 中文之间的空格要保留 (标点→空格 的停顿间隔), 行首空格丢弃
                if segs:
                    segs.append((cur_kind, seg))
            else:
                segs.append((cur_kind, seg))
        cur = []

    for ch in text:
        if _is_hanzi(ch):
            kind = 'hanzi'
        elif _is_latin(ch) or ch == ' ':
            kind = 'latin'
        else:
            kind = 'other'
        if cur_kind is None:
            cur_kind = kind
        if kind != cur_kind:
            flush()
            cur_kind = kind
        cur.append(ch)
    flush()
    return segs


def _hanzi_segment_width(seg: str, scale: float, char_spacing_mm: float) -> float:
    """连续汉字段的毫米宽度 (字宽 + 字间距)"""
    w = 0.0
    for char in seg:
        data = load_char_data(char)
        medians = data.get("medians", [])
        if not medians:
            continue
        bbox = _get_char_bbox(medians)
        w += (bbox[2] - bbox[0]) * scale
    if len(seg) > 1:
        w += char_spacing_mm * (len(seg) - 1)
    return w


def _hanzi_segment_trajectory(
    seg: str,
    scale: float,
    start_x: float,
    base_y: float,
    char_spacing_mm: float,
    speed: float = 1.0,
) -> np.ndarray:
    """连续汉字段 → (N, 3) 轨迹 (段内逐字, 含字间空移)"""
    segments = []
    current_x = start_x
    prev_last_xy = None
    cell_offset_y = base_y - CHAR_SIZE * scale

    for char in seg:
        data = load_char_data(char)
        medians = data.get("medians", [])
        if not medians:
            continue
        bbox = _get_char_bbox(medians)
        min_x, _, max_x, _ = bbox

        traj = _generate_char_trajectory(
            char, scale, current_x, cell_offset_y, 0, bbox, speed,
            vertical_center=True,
        )
        if len(traj) < 2:
            current_x += (max_x - min_x) * scale + char_spacing_mm
            continue

        first_xy = traj[0, :2]
        last_xy = traj[-1, :2]

        if prev_last_xy is not None:
            move = _hanzi_move(prev_last_xy, first_xy, speed)
            if len(move) > 0:
                segments.append(move)

        segments.append(traj)
        prev_last_xy = last_xy
        current_x += (max_x - min_x) * scale + char_spacing_mm

    if not segments:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(segments, axis=0).astype(np.float32)


def _measure_line_width_mm(text: str, scale: float, char_spacing_mm: float) -> float:
    """按段计算整行文本的毫米宽度 (用于排版居中)"""
    total = 0.0
    first = True
    for kind, seg in _split_segments(text):
        if kind == 'latin':
            w = tegaki_render.measure_width_mm(seg, scale * CHAR_SIZE)
        elif kind == 'hanzi':
            w = _hanzi_segment_width(seg, scale, char_spacing_mm)
        else:
            continue
        if not first:
            total += char_spacing_mm  # 段间留白
        total += w
        first = False
    return total


def _line_to_trajectory(
    text: str,
    scale: float,
    base_x: float,
    base_y: float,
    char_spacing_mm: float,
    speed: float = 1.0,
) -> np.ndarray:
    """
    单行文本(可中英混排) → [X_mm, Y_mm, Z] 轨迹

    中文段走 hanzi-writer 笔画数据, 英文段走 Caveat 笔顺骨架 (tegaki_render);
    英文基线 = 汉字字脚 = base_y, 两段位于同一水平线。

    参数:
        scale: SVG → mm 统一缩放比
        base_x: 行内第一个字左边界的 X 坐标
        base_y: 行底部对齐的 Y 坐标 (汉字字脚/英文基线在此 Y 值上)
        char_spacing_mm: 字间距 (段间也使用)
        speed: 速度倍率（越大步长越大，点数越少，速度越快，含字间空移）
    """
    if not text:
        return np.empty((0, 3), dtype=np.float32)

    char_height_mm = scale * CHAR_SIZE
    segments = []
    prev_last_xy = None
    current_x = base_x

    for kind, seg in _split_segments(text):
        if kind == 'latin':
            traj = tegaki_render.text_to_trajectory(seg, char_height_mm, current_x, base_y, speed)
            seg_width_mm = tegaki_render.measure_width_mm(seg, char_height_mm)
        elif kind == 'hanzi':
            traj = _hanzi_segment_trajectory(seg, scale, current_x, base_y, char_spacing_mm, speed)
            seg_width_mm = _hanzi_segment_width(seg, scale, char_spacing_mm)
        else:
            continue

        if len(traj) >= 2:
            first_xy = traj[0, :2]
            last_xy = traj[-1, :2]
            if prev_last_xy is not None:
                move = _hanzi_move(prev_last_xy, first_xy, speed)
                if len(move) > 0:
                    segments.append(move)
            segments.append(traj)
            prev_last_xy = last_xy

        current_x += seg_width_mm + char_spacing_mm

    if not segments:
        return np.empty((0, 3), dtype=np.float32)

    result = np.concatenate(segments, axis=0).astype(np.float32)
    result[:, 2] = np.clip(result[:, 2], HANZI_PEN_DOWN_Z, HANZI_PEN_UP_Z)
    return result


# ══════════════════════════════════════════════════
#  多行 → 完整轨迹
# ══════════════════════════════════════════════════

# 多行排版默认参数
MULTILINE_CHAR_HEIGHT_MM = 15  # 小号字高 (mm)
MULTILINE_LINE_SPACING = 1.5  # 行高 = 字高 × 此系数


def _lines_to_trajectory(lines: list[str], origin_x=None, origin_y=None,
                         font_height_mm=None, speed=1.0) -> np.ndarray:
    """
    多行汉字 → [X_mm, Y_mm, Z] 轨迹数组

    参数:
        origin_x: 指定第一行首个字的左边界 X (mm)，None 则自动居中
        origin_y: 指定最后一行底部 Y (mm)，None 则自动居中
        font_height_mm: 指定字高 (mm)，None 则使用默认值 15mm
        speed: 速度倍率，越大越快（含字间空移）
    """
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return np.empty((0, 3), dtype=np.float32)

    total_chars = sum(len(ln) for ln in lines)
    print(f"共 {len(lines)} 行, {total_chars} 个字")

    # 1. 加载所有出现过的汉字, 计算 SVG 包围盒 (英文段由 latin_render 处理)
    all_chars = sorted(set(c for c in "".join(lines) if _is_hanzi(c)))
    bbox_map = {}
    for char in all_chars:
        data = load_char_data(char)
        medians = data.get("medians", [])
        if not medians:
            raise ValueError(f"字符 '{char}' 无笔画数据")
        bbox_map[char] = _get_char_bbox(medians)

    # 2. 计算缩放比: 全1024空间为参考 (所有字符在1024×1024空间中设计)
    char_height_mm = font_height_mm if font_height_mm is not None else MULTILINE_CHAR_HEIGHT_MM
    scale = char_height_mm / 1024

    # 3. 逐行计算宽度与字间距 (中文间距取行内汉字平均宽, 纯英文行用默认)
    line_widths = []
    line_spacings = []
    for ln in lines:
        hanzi_chars = [c for c in ln if _is_hanzi(c)]
        nc = len(hanzi_chars)
        avg_w = sum((bbox_map[c][2] - bbox_map[c][0]) * scale for c in hanzi_chars) / nc if nc else 0
        spacing = avg_w * CHAR_SPACING_RATIO
        if spacing <= 0:
            spacing = char_height_mm * 0.15
        line_spacings.append(spacing)
        line_widths.append(_measure_line_width_mm(ln, scale, spacing))

    max_line_width = max(line_widths)

    # 4. 垂直布局
    line_height_mm = char_height_mm * MULTILINE_LINE_SPACING
    total_text_height = len(lines) * line_height_mm - (line_height_mm - char_height_mm)

    if origin_y is not None:
        start_y = origin_y
    else:
        start_y = (CANVAS_HEIGHT_MM - total_text_height) / 2

    # 5. 逐行生成
    all_segments = []
    prev_line_last_xy = None
    for row_idx, ln in enumerate(lines):
        spacing = line_spacings[row_idx]
        if origin_x is not None:
            start_x = origin_x
        else:
            start_x = (CANVAS_WIDTH_MM - line_widths[row_idx]) / 2
        base_y = start_y + (len(lines) - 1 - row_idx) * line_height_mm

        traj = _line_to_trajectory(ln, scale, start_x, base_y, spacing, speed)

        if len(traj) > 1:
            first_xy = traj[0, :2]
            last_xy = traj[-1, :2]

            if prev_line_last_xy is not None:
                move = _hanzi_move(prev_line_last_xy, first_xy, speed)
                if len(move) > 0:
                    all_segments.append(move)

            all_segments.append(traj)
            prev_line_last_xy = last_xy

    if not all_segments:
        return np.empty((0, 3), dtype=np.float32)

    return np.concatenate(all_segments, axis=0).astype(np.float32)


def text_to_trajectory(text: str, origin_x=None, origin_y=None,
                       font_height_mm=None, speed=1.0) -> np.ndarray:
    """
    汉字文本 → [X_mm, Y_mm, Z] 轨迹数组

    自动检测多行 (以 ; 分隔), 自动居中排版, 按正确笔顺书写。

    参数:
        origin_x: 指定第一行首个字的左边界 X (mm)，None 则自动居中
        origin_y: 指定最后一行底部 Y (mm)，None 则自动居中
        font_height_mm: 指定字高 (mm)，None 则使用默认值
        speed: 速度倍率（越大步长越大，点数越少，速度越快）
    """
    if not text:
        return np.empty((0, 3), dtype=np.float32)

    # 按 ; 或换行符分行
    lines = []
    for part in text.replace("\n", ";").split(";"):
        part = part.strip()
        if part:
            lines.append(part)

    if not lines:
        return np.empty((0, 3), dtype=np.float32)

    if len(lines) > 1:
        print(f"检测到 {len(lines)} 行, 使用多行排版")
        return _lines_to_trajectory(lines, origin_x, origin_y, font_height_mm, speed)

    # 单行: 使用大号字 (保持向后兼容)
    text = lines[0]
    print(f"正在处理: {text}")

    # 1. 加载所有汉字的数据, 计算包围盒 (英文段由 latin_render 处理)
    hanzi_chars = [c for c in text if _is_hanzi(c)]
    bboxes = []
    for char in hanzi_chars:
        data = load_char_data(char)
        medians = data.get("medians", [])
        if not medians:
            raise ValueError(f"字符 '{char}' 无笔画数据")
        bbox = _get_char_bbox(medians)
        bboxes.append(bbox)

    # 2. 计算布局 (全1024空间参考)
    char_height_mm = font_height_mm if font_height_mm is not None else CANVAS_HEIGHT_MM * CHAR_HEIGHT_RATIO
    if origin_y is not None:
        char_bottom_y = origin_y
    else:
        char_bottom_y = (CANVAS_HEIGHT_MM - char_height_mm) / 2
    scale = char_height_mm / 1024

    char_widths_mm = [(b[2] - b[0]) * scale for b in bboxes]
    avg_width_mm = sum(char_widths_mm) / len(char_widths_mm) if char_widths_mm else 0
    spacing_mm = avg_width_mm * CHAR_SPACING_RATIO
    if spacing_mm <= 0:
        spacing_mm = char_height_mm * 0.15
    total_width = _measure_line_width_mm(text, scale, spacing_mm)
    if origin_x is not None:
        start_x = origin_x
    else:
        start_x = (CANVAS_WIDTH_MM - total_width) / 2

    return _line_to_trajectory(text, scale, start_x, char_bottom_y, spacing_mm, speed)


# ══════════════════════════════════════════════════
#  信息查询
# ══════════════════════════════════════════════════

def show_info(text: str):
    """显示每个汉字的笔画信息"""
    _ensure_data_dir()
    # 多行文本统一去重
    chars = sorted(set(text.replace(";", "").replace("\n", "")))
    for char in chars:
        if not ('\u4e00' <= char <= '\u9fff' or '\u3400' <= char <= '\u4dbf'):
            continue
        try:
            data = load_char_data(char)
        except RuntimeError as e:
            print(f"  {char}: {e}")
            continue
        medians = data.get("medians", [])
        strokes = data.get("strokes", [])
        r = data.get("radStrokes")
        print(f"\n「{char}」— {len(medians)} 笔画")
        for i, (m, s) in enumerate(zip(medians, strokes)):
            pts = np.array(m, dtype=np.float32)
            seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            total_len = float(np.sum(seg_lens))
            print(f"  笔画 {i+1}: {len(m)} 个骨架点, SVG 长度 ≈ {total_len:.0f}")
        if r:
            rad_str = ", ".join(str(x + 1) for x in r)
            print(f"  部首笔画: {rad_str}")


# ══════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="汉字文本 → 书写轨迹 NPY 文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  %(prog)s 你好\n"
            "  %(prog)s 永字八法 -o yong.npy\n"
            "  %(prog)s 你好世界 --info\n"
            "  %(prog)s \"床前明月光;疑是地上霜;举头望明月;低头思故乡\" -o poem.npy\n"
        ),
    )
    parser.add_argument("text", help=(
        "汉字文本或文本文件路径(.md/.txt)。多行时用 ; 或换行符分隔, "
        "如 \"白日依山尽;黄河入海流\" 或 走一走.md"
    ))
    parser.add_argument("-o", "--output", default="hanzi_trajectory.npy",
                        help="输出 NPY 文件路径 (默认: hanzi_trajectory.npy)")
    parser.add_argument("--info", action="store_true",
                        help="显示汉字笔画信息, 不生成轨迹")
    parser.add_argument("-p", "--pos", nargs=2, type=float, metavar=("X", "Y"),
                        help="书写起始位置 (X Y, mm)，不指定则自动居中")
    parser.add_argument("-f", "--font-height", type=float, metavar="MM",
                        help="指定字高 (mm)，默认单行187.5mm，多行15mm")
    parser.add_argument("-s", "--speed", type=float, default=1.0, metavar="N",
                        help="速度倍率 (默认1.0, 越大越快，如2.0=2倍速度, 含字间空移)")
    args = parser.parse_args()

    # 支持传入 .md/.txt 文件路径 (每行一句, 跳过空行和 # 标题行)
    text = args.text
    if os.path.exists(text) and os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as f:
            file_lines = [ln.strip() for ln in f
                          if ln.strip() and not ln.strip().startswith("#")]
        print(f"从文件读取: {text} ({len(file_lines)} 行)")
        text = ";".join(file_lines)

    # 检查无法绘制的字符 (; 换行 空格 合法, 汉字/拉丁字符支持)
    for char in text:
        if not (_is_hanzi(char) or _is_latin(char) or char in '; \n'):
            print(f"警告: 无法绘制的字符 '{char}' 将被跳过", file=sys.stderr)

    _ensure_data_dir()

    if args.info:
        show_info(text)
        return

    origin_x, origin_y = args.pos if args.pos else (None, None)
    if origin_x is not None:
        print(f"书写位置: X={origin_x:.0f} Y={origin_y:.0f}（不缩放）")
    if args.font_height is not None:
        print(f"字高: {args.font_height:.0f} mm")
    if args.speed != 1.0:
        print(f"速度倍率: {args.speed:.1f}x")
    traj = text_to_trajectory(text, origin_x, origin_y, args.font_height, args.speed)
    export_npy(traj, args.output)

    total_time_s = len(traj) * 10 / 1000
    lines_summary = text.replace(";", " | ")
    print(f"\n✓ 已生成: {args.output}")
    print(f"  文本: {lines_summary}")
    print(f"  轨迹帧数: {len(traj)}")
    print(f"  估算书写时间: {total_time_s:.1f} s")
    print(f"\n在 codeDrawer 主界面点击「直接载入 NPY 并模拟」即可预览")


if __name__ == "__main__":
    main()
