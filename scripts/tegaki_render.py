#!/usr/bin/env python3
"""
Tegaki Caveat 笔顺英文 → 书写轨迹 NPY 文件

数据源: tegaki (github.com/KurtGokhan/tegaki, MIT) 内置 Caveat 字体的
笔顺骨架数据 (glyphData.json):
  - 坐标 em 空间 (upem=1000): y=0 为基线, 负 y 向上 (ascender), 正 y 向下 (descender)
  - 每字符: w = advance 宽度 (em), s = 笔画列表
  - 每笔: p = [[x, y, width], ...] 单线骨架点列, 点序即书写方向
  - r: -1 表示"后画"笔画 (i 的点 / t 的横), 词级调度排到主体笔画之后

基线约定 (与 hanzi_to_trajectory.py / latin_render.py 对齐):
  - 英文基线 y=0 = 汉字字脚 = 机械 base_y (npy y 越大 = 纸上越靠上)
  - 1 em = 目标字高 char_height_mm; em→mm = char_height_mm / 1000
  - 字母的 descend 部分 (g/j/y/p/q 等) 会低于基线, 符合书写规范

用法:
    python tegaki_render.py "Hello World" -o latin.npy -f 15
"""

import argparse
import json
import os

import numpy as np

from trajectory_generator import (
    PEN_UP_Z,
    _move_xy,
    _resample_contour,
    _z_ramp,
    export_npy,
)

# ── 数据源 ──
TEGAKI_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "_tegaki"
)
DATA_FILE = os.path.join(TEGAKI_DIR, "caveat.json")
UPEM = 1000          # Caveat unitsPerEm
SPACE_W_EM = 242     # TTF 空格 advance width (em 单位)
MISSING_W_EM = 500   # 未收录字符的默认宽度 (em), 避免排版重叠

# 书写参数 (与 hanzi_to_trajectory.py 保持一致)
PEN_DOWN_Z = PEN_UP_Z - 1.5   # -3.5 mm 落纸压力
RAMP_STEPS = 3                # 抬/落笔过渡步数 (30ms)
STEP_DIST_MM = 0.1            # 等距采样步长 (mm), speed 倍率放大

# ── 全局缓存 ──
with open(DATA_FILE, "r", encoding="utf-8") as _f:
    _GLYPHS = json.load(_f)


# ── 已知数据缺陷修正 (tegaki 自动管线产物, 个别字母笔顺/方向有误) ──
def _apply_fixes():
    fixes = []
    # s/S: 点列方向反了 (从下往上写), 反转成从上往下的正常方向
    for ch in ("s", "S"):
        g = _GLYPHS.get(ch)
        if g and g["s"]:
            g["s"][0]["p"] = g["s"][0]["p"][::-1]
            fixes.append(ch)
    # k/K: 原 3 笔中笔0方向反 (主干+右上臂, 应自上而下写), 笔2为单点死点;
    #      保留笔0(反转) + 笔1(顶部卷+右下臂), 使字形完整
    for ch in ("k", "K"):
        g = _GLYPHS.get(ch)
        if g and len(g["s"]) >= 2:
            g["s"][0]["p"] = g["s"][0]["p"][::-1]   # 笔0 反转: 主干从右上往左下
            if len(g["s"]) > 2:
                g["s"] = g["s"][:2]                 # 删除多余的单点死笔
            fixes.append(ch)
    if fixes:
        print(f"  [tegaki_render] 数据修正: {', '.join(fixes)}")


_apply_fixes()


def _glyph_width_em(ch: str) -> float:
    """字符 advance 宽度 (em); 空格/未收录字符用默认值"""
    if ch == " ":
        return SPACE_W_EM
    g = _GLYPHS.get(ch)
    return g["w"] if g else MISSING_W_EM


def measure_width_mm(text: str, char_height_mm: float) -> float:
    """整段文本的毫米宽度 (逐字符 advance 累加), 用于排版居中"""
    em_to_mm = char_height_mm / UPEM
    return sum(_glyph_width_em(ch) for ch in text) * em_to_mm


def _stroke_groups(glyph: dict) -> tuple[list, list]:
    """拆分主体笔画与后画笔画 (r:-1)"""
    body, marks = [], []
    for st in glyph.get("s", []):
        (marks if st.get("r", 0) < 0 else body).append(st)
    return body, marks


def text_to_trajectory(
    text: str,
    char_height_mm: float,
    base_x: float,
    base_y: float,
    speed: float = 1.0,
) -> np.ndarray:
    """
    整段英文文本 → (N, 3) 毫米轨迹 (逐字符按笔顺一笔一笔写)

    参数:
        text: 英文文本 (可含空格与常用标点)
        char_height_mm: 目标字高 (1 em = 此高度, 与汉字字高一致)
        base_x: 段左侧起点 X (mm)
        base_y: 基线 Y (mm), 与汉字字脚同一水平线
        speed: 速度倍率
    """
    if not text:
        return np.empty((0, 3), dtype=np.float32)

    em_to_mm = char_height_mm / UPEM
    step = STEP_DIST_MM * speed
    pdz = PEN_DOWN_Z
    puz = PEN_UP_Z
    rst = RAMP_STEPS

    # 收集全部笔画: (x_off_em, pts_em)。主体按字符顺序, 后画笔画统一延后
    body_strokes = []
    mark_strokes = []
    cursor_em = 0.0
    for ch in text:
        if ch == " ":
            cursor_em += SPACE_W_EM
            continue
        g = _GLYPHS.get(ch)
        if g is None:
            print(f"  ⚠ Caveat 无 '{ch}' 笔顺数据, 跳过 (宽度按默认 {MISSING_W_EM}em)")
            cursor_em += MISSING_W_EM
            continue
        body, marks = _stroke_groups(g)
        for st in body:
            body_strokes.append((cursor_em, st["p"]))
        for st in marks:
            mark_strokes.append((cursor_em, st["p"]))
        cursor_em += g["w"]

    def emit(segments, prev_end, x_off_em, pts_em):
        """画一笔, 返回 (segments, 该笔末点 xy)"""
        pts = np.array([[p[0], p[1]] for p in pts_em], dtype=np.float64)
        if len(pts) < 2:
            return segments, prev_end
        x_mm = base_x + (x_off_em + pts[:, 0]) * em_to_mm
        y_mm = base_y - pts[:, 1] * em_to_mm
        pts_mm = np.column_stack([x_mm, y_mm])
        resampled = _resample_contour(pts_mm, step)
        if len(resampled) < 2:
            return segments, prev_end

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
        return segments, resampled[-1]

    segments = []
    prev_end = None
    for x_off_em, pts in body_strokes:
        segments, prev_end = emit(segments, prev_end, x_off_em, pts)
    for x_off_em, pts in mark_strokes:
        segments, prev_end = emit(segments, prev_end, x_off_em, pts)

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
#  CLI (独立测试用)
# ══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Caveat 笔顺英文 → 轨迹 NPY",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("text", help="英文文本, 如 \"Hello World\"")
    parser.add_argument("-o", "--output", default="latin_trajectory.npy")
    parser.add_argument("-f", "--font-height", type=float, default=15.0,
                        help="字高 mm (默认 15)")
    parser.add_argument("-s", "--speed", type=float, default=1.0)
    args = parser.parse_args()

    traj = text_to_trajectory(args.text, args.font_height, 0.0, args.font_height, args.speed)
    export_npy(traj, args.output)
    print(f"✓ 已生成: {args.output}")
    print(f"  文本: {args.text}  字高: {args.font_height}mm")
    print(f"  轨迹帧数: {len(traj)}")


if __name__ == "__main__":
    main()
