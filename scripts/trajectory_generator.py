"""轨迹生成器：轮廓 → [X, Y, Z] 离散轨迹 + NPY 导出/载入"""

import numpy as np
from config import CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM, STEP_DIST_MM, SMOOTH_SIGMA_MM, MERGE_DIST_MM

# ── Z 轴参数 (与 hanzi 方案一致) ──
PEN_UP_Z = -2.0       # 抬笔高度 (mm), 保留少许压力减少过渡抖动
PEN_DOWN_Z = -3.5     # 落笔高度 (mm)
RAMP_STEPS = 3        # 抬/落笔过渡步数 (30ms)


def _z_ramp(pos: np.ndarray, start_z: float, end_z: float, n: int) -> np.ndarray:
    """在固定位置 pos 上, Z 从 start_z 线性过渡到 end_z, 返回 (n, 3)"""
    z_vals = np.linspace(start_z, end_z, n)
    return np.column_stack([
        np.full(n, pos[0], dtype=np.float32),
        np.full(n, pos[1], dtype=np.float32),
        z_vals,
    ])


def _move_xy(from_pt: np.ndarray, to_pt: np.ndarray, step: float) -> np.ndarray:
    """XY 平面从 from_pt 移动到 to_pt, 步长 step, Z=抬笔高度, 返回 (m, 3)"""
    vec = to_pt - from_pt
    dist = float(np.linalg.norm(vec))
    if dist < 1e-3:
        return np.empty((0, 3), dtype=np.float32)
    n = max(1, int(np.round(dist / step)))
    xs = np.linspace(from_pt[0], to_pt[0], n + 1)[1:]   # 不含起点
    ys = np.linspace(from_pt[1], to_pt[1], n + 1)[1:]
    return np.column_stack([xs, ys, np.full(n, PEN_UP_Z, dtype=np.float32)])


def _resample_contour(pts: np.ndarray, step: float) -> np.ndarray:
    """对单个轮廓进行等距重采样, 返回 (M, 2)"""
    if len(pts) < 2:
        return pts

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_len = np.concatenate([[0], np.cumsum(seg_lens)])
    total_len = float(cum_len[-1])

    if total_len < step:
        return np.array([pts[0], pts[-1]], dtype=np.float32)

    num_steps = max(2, int(np.round(total_len / step)))
    sample_positions = np.linspace(0, total_len, num_steps)

    result = np.zeros((num_steps, 2), dtype=np.float32)
    for i in range(2):
        result[:, i] = np.interp(sample_positions, cum_len, pts[:, i])
    return result


def _smooth_contour(pts: np.ndarray, sigma_mm: float, step_mm: float) -> np.ndarray:
    """
    高斯平滑: 对 XY 坐标分别做高斯卷积
    磨平 Canny 像素级锯齿, 不产生 DP 那样的尖角
    使用反射填充 (reflect-pad) 保护端点位置不变
    """
    if len(pts) < 4:
        return pts

    sigma_steps = sigma_mm / step_mm
    radius = max(1, int(np.ceil(3 * sigma_steps)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma_steps) ** 2)
    kernel /= kernel.sum()

    # 反射填充边界, 防止端点偏移
    r = min(radius, len(pts) - 1)
    padded = np.vstack([pts[:r][::-1], pts, pts[-r:][::-1]])

    smoothed = np.zeros_like(pts, dtype=np.float32)
    for i in range(2):
        conv = np.convolve(padded[:, i], kernel, mode='same')
        smoothed[:, i] = conv[r:r + len(pts)]
    return smoothed


def _nearest_neighbor_order(contours: list[np.ndarray]) -> list[int]:
    """最近邻贪心排序轮廓访问顺序, 返回索引列表"""
    if not contours:
        return []
    n = len(contours)
    starts = np.array([c[0] for c in contours])
    ends = np.array([c[-1] for c in contours])

    visited = [False] * n
    order = [0]
    visited[0] = True
    current_tail = ends[0]

    for _ in range(1, n):
        remaining = [i for i in range(n) if not visited[i]]
        if not remaining:
            break
        dists = np.linalg.norm(starts[remaining] - current_tail, axis=1)
        nearest = remaining[int(np.argmin(dists))]
        visited[nearest] = True
        order.append(nearest)
        current_tail = ends[nearest]

    return order


def contours_to_trajectory(
    contours: list[np.ndarray],
    img_w: int,
    img_h: int,
    step_mm: float = STEP_DIST_MM,
    fit_mode: str = "居中留白",
    merge_dist_mm: float = MERGE_DIST_MM,
    area: tuple = None,
) -> np.ndarray:
    """
    轮廓列表 → [X_mm, Y_mm, Z] 轨迹数组 (dtype=float32)

    Z 值:  -2.0 = 抬笔 (笔尖贴纸面)   -3.5 = 落笔 (压入纸面)
    抬/落笔过渡时间: 30ms (3 步)

    参数:
        contours: 轮廓列表, 每个 (N, 2), 坐标原点在左下角
        img_w, img_h: 原始图片像素宽高
        step_mm: 等时间采样步长 (mm)
        fit_mode: "居中留白" 或 "拉伸填满"
        merge_dist_mm: 轮廓间距小于此值时不抬笔直接连线 (mm)
        area: 目标区域 (x, y, w, h) mm, 默认整张画布。用于多元素组合排版
    """
    if not contours:
        return np.empty((0, 3), dtype=np.float32)

    if area is None:
        ax, ay, aw, ah = 0.0, 0.0, CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM
    else:
        ax, ay, aw, ah = area

    # 像素 → mm 缩放 (适配到指定区域)
    if fit_mode == "拉伸填满":
        scale_x = aw / img_w
        scale_y = ah / img_h
    else:
        scale = min(aw / img_w, ah / img_h)
        scale_x = scale_y = scale

    offset_x = ax + (aw - img_w * scale_x) / 2
    offset_y = ay + (ah - img_h * scale_y) / 2

    def to_mm(pts: np.ndarray) -> np.ndarray:
        pts_mm = pts.astype(np.float32, copy=True)
        pts_mm[:, 0] = pts[:, 0] * scale_x + offset_x
        pts_mm[:, 1] = pts[:, 1] * scale_y + offset_y
        return pts_mm

    contours_mm = [to_mm(c) for c in contours]
    order = _nearest_neighbor_order(contours_mm)

    segments: list[np.ndarray] = []
    prev_end = None

    for idx in order:
        c_mm = contours_mm[idx]
        if len(c_mm) < 2:
            continue

        resampled = _resample_contour(c_mm, step_mm)
        if len(resampled) < 2:
            continue

        # 高斯平滑: 磨平像素级锯齿, 减少短线段抖动
        resampled = _smooth_contour(resampled, SMOOTH_SIGMA_MM, step_mm)

        resampled = np.clip(resampled, 0, [CANVAS_WIDTH_MM, CANVAS_HEIGHT_MM])

        if prev_end is not None:
            gap = float(np.linalg.norm(resampled[0] - prev_end))
            if gap < merge_dist_mm:
                # ── 合并: 直接连线（落笔高度）─ 不抬笔 ──
                connect = _move_xy(prev_end, resampled[0], step_mm)
                if len(connect) > 0:
                    connect[:, 2] = PEN_DOWN_Z
                    segments.append(connect)
            else:
                # ── ① 抬笔: 在 prev_end 处, Z: -3.5 → 0 ──
                segments.append(_z_ramp(prev_end, PEN_DOWN_Z, PEN_UP_Z, RAMP_STEPS))
                # ── ② 空移: XY 走到 seg_start, Z 保持 0 ──
                move = _move_xy(prev_end, resampled[0], step_mm)
                if len(move) > 0:
                    segments.append(move)
                # ── ③ 落笔: 在 seg_start 处, Z: 0 → -3.5 ──
                segments.append(_z_ramp(resampled[0], PEN_UP_Z, PEN_DOWN_Z, RAMP_STEPS))
        else:
            # 第一个轮廓: 在起点落笔
            segments.append(_z_ramp(resampled[0], PEN_UP_Z, PEN_DOWN_Z, RAMP_STEPS))

        # ── ④ 画线: Z = -3.5 ──
        draw = np.column_stack([
            resampled[:, 0],
            resampled[:, 1],
            np.full(len(resampled), PEN_DOWN_Z, dtype=np.float32),
        ])
        segments.append(draw)

        prev_end = resampled[-1]

    # 最后一个轮廓画完 → 抬笔
    if prev_end is not None:
        segments.append(_z_ramp(prev_end, PEN_DOWN_Z, PEN_UP_Z, RAMP_STEPS))

    if not segments:
        return np.empty((0, 3), dtype=np.float32)

    trajectory = np.concatenate(segments, axis=0).astype(np.float32)

    # 去除连续重复点 (XY+Z 全相同)
    if len(trajectory) > 1:
        same = np.all(np.abs(np.diff(trajectory, axis=0)) < 1e-4, axis=1)
        keep = np.ones(len(trajectory), dtype=bool)
        keep[1:] = ~same
        trajectory = trajectory[keep]

    return trajectory


def export_npy(trajectory: np.ndarray, path: str):
    """导出轨迹为 NPY 文件"""
    np.save(path, trajectory)


def load_npy(path: str) -> np.ndarray:
    """从 NPY 文件加载轨迹"""
    data = np.load(path)
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"NPY 数据形状应为 (N, 3)，实际为 {data.shape}")
    return data.astype(np.float32)
