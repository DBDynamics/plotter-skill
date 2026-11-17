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


def _move_xy_accel(from_pt: np.ndarray, to_pt: np.ndarray, step_min: float = 0.5,
                   vmax_step: float = 3.0, accel_ratio: float = 0.30,
                   ramp_mm: float = 30.0) -> np.ndarray:
    """**带加减速规划**的空移 (梯形速度剖面): 起止段点密(慢) → 中段点疏(快)。

    机器每 ~10ms 消费一个轨迹点, 所以"点距 = 速度 × 10ms":
        0.5mm/点 ≈  50mm/s (step_min, 巡航下限, 与 `_move_xy` 一致)
        1.2mm/点 ≈ 120mm/s
        3.0mm/点 ≈ **300mm/s (vmax_step 默认, 用户确认的空移最高速度)**

    长距离移动(换行/换列)因此比全程匀速快得多, 且两端仍有细密点保证平顺起停。
    加减速段长度 = min(D·accel_ratio, max(ramp_mm, 12·vmax)) —— 速度越高自动拉长,
    避免高速起停突兀; 短距离移动退化为近似匀速。
    """
    p0 = np.asarray(from_pt, dtype=np.float64).reshape(2)
    p1 = np.asarray(to_pt, dtype=np.float64).reshape(2)
    vec = p1 - p0
    dist = float(np.hypot(vec[0], vec[1]))
    if dist < 1e-3:
        return np.empty((0, 3), dtype=np.float32)
    u = vec / dist
    smin = max(float(step_min), 1e-4)
    smax = max(float(vmax_step), smin)
    a = min(dist * float(accel_ratio), max(float(ramp_mm), 12.0 * smax))   # 加减速段长度(mm)

    marks = []
    s = 0.0
    while s < dist - 1e-9:
        if a > 1e-9:
            if s < a:
                t = s / a
            elif (dist - s) < a:
                t = (dist - s) / a
            else:
                t = 1.0
        else:
            t = 1.0
        ds = smin + (smax - smin) * min(max(t, 0.0), 1.0)
        s = min(s + ds, dist)
        marks.append(s)
    pts = np.array(marks, dtype=np.float64)
    xs = p0[0] + pts * u[0]
    ys = p0[1] + pts * u[1]
    return np.column_stack([xs, ys, np.full(len(pts), PEN_UP_Z, dtype=np.float32)])


def _move_xy_auto(from_pt, to_pt, step_min: float = 0.5, vmax_step=None,
                  thresh_mm: float = 30.0):
    """**只有"换行/换列"级的长距离**才用加减速规划, 其余一律走匀速。

    thresh_mm 默认 30mm: 字与字之间/笔画之间的短移动(实测 ≤13mm)保持 `step_min`
    (即写字速度), 仅列与列之间的长跳(实测 82~124mm)才升到 vmax_step 巡航。
    """
    if vmax_step is None:
        return _move_xy(from_pt, to_pt, step_min)
    p0 = np.asarray(from_pt, dtype=np.float64).reshape(2)
    p1 = np.asarray(to_pt, dtype=np.float64).reshape(2)
    d = float(np.hypot(*(p1 - p0)))
    if d <= max(float(thresh_mm), 2.0 * float(step_min)):
        return _move_xy(from_pt, to_pt, step_min)
    return _move_xy_accel(from_pt, to_pt, step_min=step_min, vmax_step=vmax_step)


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


def _contour_len(c: np.ndarray) -> float:
    """轮廓弧长 (墨量)"""
    if len(c) < 2:
        return 0.0
    return float(np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1])).sum())


def _order_nearest(contours: list[np.ndarray]) -> list[int]:
    """最近邻贪心排序 (原始策略: 离哪近画哪)"""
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


def _order_weighted(contours: list[np.ndarray], alpha: float = 1.0) -> list[int]:
    """尺寸加权最邻近: 每步选 min(距离 / (本轮廓墨量/最大墨量)^alpha)

    —— 大轮廓"更值得绕路"先画 (先大形后细节), 小细节只有顺路才画。
    """
    if not contours:
        return []
    n = len(contours)
    L = np.array([max(_contour_len(c), 1e-6) for c in contours])
    w = (L / L.max()) ** alpha
    starts = [c[0] for c in contours]
    ends = [c[-1] for c in contours]
    visited = [False] * n
    order = [0]
    visited[0] = True
    tail = ends[0]
    for _ in range(1, n):
        rem = [i for i in range(n) if not visited[i]]
        if not rem:
            break
        d = np.array([np.linalg.norm(starts[i] - tail) for i in rem])
        score = d / np.maximum(w[rem], 1e-6)
        k = rem[int(np.argmin(score))]
        visited[k] = True
        order.append(k)
        tail = ends[k]
    return order


def _cluster_elements(contours: list[np.ndarray], eps: float) -> list[list[int]]:
    """把轮廓按空间邻近 (最近点距 < eps) 聚成"元素" (并查集)"""
    n = len(contours)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    try:
        from scipy.spatial import cKDTree
        allp = np.vstack(contours)
        owner = np.concatenate([[i] * len(c) for i, c in enumerate(contours)])
        tree = cKDTree(allp)
        for a, b in tree.query_pairs(eps):
            if owner[a] != owner[b]:
                union(int(owner[a]), int(owner[b]))
    except Exception:
        # 退路: 包围盒膨胀 eps 后相交即合并
        bb = np.array([[c[:, 0].min() - eps, c[:, 1].min() - eps,
                        c[:, 0].max() + eps, c[:, 1].max() + eps] for c in contours])
        for i in range(n):
            for j in range(i + 1, n):
                if bb[i, 0] <= bb[j, 2] and bb[j, 0] <= bb[i, 2] and \
                   bb[i, 1] <= bb[j, 3] and bb[j, 1] <= bb[i, 3]:
                    union(i, j)

    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _element_info(contours: list[np.ndarray], eps_ratio: float = 0.025):
    """空间聚类成"元素"并统计特征。返回 (elements, diag)"""
    allp = np.vstack(contours)
    diag = float(np.hypot(allp[:, 0].max() - allp[:, 0].min(),
                          allp[:, 1].max() - allp[:, 1].min()))
    L = np.array([_contour_len(c) for c in contours])
    out = []
    for mem in _cluster_elements(contours, max(eps_ratio * diag, 1e-6)):
        pts = np.vstack([contours[i] for i in mem])
        out.append(dict(mem=list(mem), ink=float(L[mem].sum()),
                        x0=float(pts[:, 0].min()), x1=float(pts[:, 0].max()),
                        y0=float(pts[:, 1].min()), y1=float(pts[:, 1].max()),
                        cx=float((pts[:, 0].min() + pts[:, 0].max()) / 2),
                        cy=float((pts[:, 1].min() + pts[:, 1].max()) / 2)))
    return out, diag


def _min_point_dist(a: np.ndarray, b: np.ndarray) -> float:
    """两组点的最近距离 (各降采样到 ~60 点加速)"""
    a = a[::max(1, len(a) // 60)]
    b = b[::max(1, len(b) // 60)]
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def _merge_text_blocks(small: list[dict], allp: np.ndarray,
                       min_h_ratio: float = 0.03, gap_ratio: float = 1.5) -> list[dict]:
    """把小元素按"同一行"归并成文字块; 过滤掉过小的噪声块"""
    if not small:
        return []
    els = [dict(mem=list(e["mem"]), ink=e["ink"], x0=e["x0"], x1=e["x1"],
                y0=e["y0"], y1=e["y1"]) for e in small]
    els.sort(key=lambda e: (-e["y1"], e["x0"]))
    blocks: list[dict] = []
    for e in els:
        for b in blocks:
            yov = min(b["y1"], e["y1"]) - max(b["y0"], e["y0"])
            hmin = min(b["y1"] - b["y0"], e["y1"] - e["y0"])
            gap = max(b["x0"], e["x0"]) - min(b["x1"], e["x1"])
            if yov > 0.5 * hmin and gap < gap_ratio * hmin:
                b["mem"] += e["mem"]
                b["x0"] = min(b["x0"], e["x0"]); b["x1"] = max(b["x1"], e["x1"])
                b["y0"] = min(b["y0"], e["y0"]); b["y1"] = max(b["y1"], e["y1"])
                b["ink"] += e["ink"]
                break
        else:
            blocks.append(dict(mem=list(e["mem"]), ink=e["ink"], x0=e["x0"], x1=e["x1"],
                               y0=e["y0"], y1=e["y1"]))
    min_h = min_h_ratio * float(allp[:, 1].max() - allp[:, 1].min())
    blocks = [b for b in blocks if (b["y1"] - b["y0"]) >= min_h and len(b["mem"]) >= 2]
    blocks.sort(key=lambda b: (-b["y1"], b["x0"]))
    return blocks


def _order_semantic(contours: list[np.ndarray], eps_ratio: float = 0.025,
                    major_ratio: float = 0.35) -> list[int]:
    """语义元素排序: 先"理解"画面由哪些元素构成, 再逐个元素完整绘制。

    1) 空间聚类成元素 (≈ 角色/标题/标签等语义单元);
    2) 主体元素 (墨量 >= major_ratio × 最大元素) 按 左→右 先画 —— 观众先看懂主体;
    3) 真正成行的文字块 (标题/标注) 按 上→下, 左→右 最后写;
    4) 主体周围零散的小笔画 (如飘在一边的五官/眼镜) 归入最近的**主体**,
       跟着主体一起画 —— 否则会出现"某个角色漏一笔、最后才补上";
    5) 元素内部按墨量降序 —— 先画大形轮廓, 再补五官细节。
    """
    if not contours:
        return []
    n = len(contours)
    if n <= 1:
        return list(range(n))

    allp = np.vstack(contours)
    einfo, _ = _element_info(contours, eps_ratio)
    L = np.array([_contour_len(c) for c in contours])
    einfo.sort(key=lambda e: -e["ink"])
    thr = major_ratio * einfo[0]["ink"]
    major = [e for e in einfo if e["ink"] >= thr]
    small = [e for e in einfo if e["ink"] < thr]
    if not major:                       # 没有明显主体 → 退回大形优先
        return sorted(range(n), key=lambda i: -L[i])

    # 真正的文字块 (成行 + 尺寸够大) → 最后写
    text_blocks = _merge_text_blocks(small, allp)
    text_mem = set()
    for b in text_blocks:
        text_mem.update(b["mem"])

    # 其余零散小笔画 → 归入最近的主体
    for e in small:
        if any(i in text_mem for i in e["mem"]):
            continue
        ep = np.vstack([contours[i] for i in e["mem"]])
        best, best_d = None, None
        for m in major:
            mp = np.vstack([contours[i] for i in m["mem"]])
            d = _min_point_dist(ep, mp)
            if best_d is None or d < best_d:
                best, best_d = m, d
        if best is not None:
            best["mem"] += e["mem"]

    major.sort(key=lambda e: e["cx"])                 # 主体: 左→右
    text_blocks.sort(key=lambda b: (-b["y1"], b["x0"]))   # 文字: 上→下, 左→右

    order: list[int] = []
    for e in major:
        order += sorted(e["mem"], key=lambda i: -L[i])       # 主体内: 大形→细节
    for b in text_blocks:
        order += sorted(b["mem"], key=lambda i: -L[i])       # 文字内: 大形→细节
    seen = set(order)
    order += [i for i in range(n) if i not in seen]          # 兜底: 不丢笔画
    return order


def order_contours(contours: list[np.ndarray], mode: str = "semantic",
                   alpha: float = 1.0, eps_ratio: float = 0.025,
                   major_ratio: float = 0.35) -> list[int]:
    """轮廓排序总入口。

    mode: 'nearest' 离哪近画哪 | 'weighted' 尺寸加权就近 | 'semantic' 语义元素(默认)
    """
    if mode == "nearest":
        return _order_nearest(contours)
    if mode == "weighted":
        return _order_weighted(contours, alpha)
    if mode == "semantic":
        try:
            return _order_semantic(contours, eps_ratio, major_ratio)
        except Exception as exc:            # 任何异常退回稳妥策略
            print(f"  [order] semantic 失败({exc}), 回退 weighted")
            return _order_weighted(contours, alpha)
    return _order_nearest(contours)


def detect_text_blocks(contours: list[np.ndarray], eps_ratio: float = 0.025,
                       major_ratio: float = 0.35, min_h_ratio: float = 0.03,
                       gap_ratio: float = 1.5) -> list[dict]:
    """检测图中的"文字块"—— 供把图内文字替换成字体文字使用。

    思路: 空间聚类成元素 → 墨量远小于主体的元素判为文字 → 按行归并成块。
    返回 [{'mem': [轮廓索引...], 'bbox': (x0, y0, x1, y1)}], 按 上→下, 左→右 排序。
    """
    if not contours:
        return []
    allp = np.vstack(contours)
    einfo, _ = _element_info(contours, eps_ratio)
    einfo.sort(key=lambda e: -e["ink"])
    thr = major_ratio * einfo[0]["ink"]
    small = [e for e in einfo if e["ink"] < thr]
    blocks = _merge_text_blocks(small, allp, min_h_ratio, gap_ratio)
    return [dict(mem=b["mem"], bbox=(b["x0"], b["y0"], b["x1"], b["y1"])) for b in blocks]


def _font_text_into_block(text: str, bbox_px: tuple, to_mm, font_mm: float = 10.0,
                          speed: float = 5.0, angle: float = 0.0, fit: str = "stretch"):
    """用字体(按笔顺)渲染 text, 映射到图像像素 bbox, 再映射到画布 mm。

    font_mm 应传该文字块在画布上的**实际字高(mm)** —— 直接按目标尺寸渲染,
    否则"大字号渲染后缩小"会把点距一起压缩, 导致点数(绘制时间)暴涨。
    speed 应与整幅绘制的速度倍率一致(默认 5 = 步长 0.5mm)。
    angle 为绕 bbox 中心的旋转角(度, 顺时针为正), 用于图面本身倾斜的情况。
    fit='stretch' 把字形墨迹外框拉伸填满 bbox (用于贴合原图已有文字的占位);
    fit='contain' **等比缩放**并居中 —— 保持字的天然宽高比(「日」「自」这类窄长字
                  不会被拉宽, 「一」「人」这类扁宽字不会被拉高), 用于正常书写排版。
    """
    from hanzi_to_trajectory import text_to_trajectory
    x0, y0, x1, y1 = bbox_px
    t = text_to_trajectory(text, font_height_mm=font_mm, speed=speed)
    if t is None or len(t) == 0:
        return None
    pen = t[t[:, 2] < -2.5]
    if len(pen) < 2:
        return None
    fx0, fx1 = float(pen[:, 0].min()), float(pen[:, 0].max())
    fy0, fy1 = float(pen[:, 1].min()), float(pen[:, 1].max())
    if fit == "contain":                      # 等比缩放, 字形居中
        s = min((x1 - x0) / max(fx1 - fx0, 1e-6), (y1 - y0) / max(fy1 - fy0, 1e-6))
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        gx, gy = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
        px = cx + (t[:, 0] - gx) * s
        py = cy + (t[:, 1] - gy) * s
    else:                                     # 各自拉伸填满 bbox
        px = x0 + (t[:, 0] - fx0) * ((x1 - x0) / max(fx1 - fx0, 1e-6))
        py = y0 + (t[:, 1] - fy0) * ((y1 - y0) / max(fy1 - fy0, 1e-6))
    if abs(angle) > 1e-6:
        cxp, cyp = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        th = np.radians(angle)
        dx, dy = px - cxp, py - cyp
        px, py = cxp + dx * np.cos(th) - dy * np.sin(th), cyp + dx * np.sin(th) + dy * np.cos(th)
    xy = to_mm(np.column_stack([px, py]).astype(np.float32))
    return np.column_stack([xy, t[:, 2]]).astype(np.float32)


def whiteout_boxes(img: np.ndarray, specs: list) -> np.ndarray:
    """把若干矩形区域涂白 (用于抹掉图中原有文字, 之后再用手写字体重写)。

    specs 元素可为 (x0,y0,x1,y1) 或 {"box":[x0,y0,x1,y1], "angle":度} (绕中心旋转, 顺时针为正)。
    """
    import math
    from PIL import Image as _Image, ImageDraw as _ImageDraw
    pil = _Image.fromarray(img).convert("L")
    d = _ImageDraw.Draw(pil)
    for s in specs:
        if isinstance(s, dict):
            x0, y0, x1, y1 = s["box"]
            ang = float(s.get("angle", 0.0))
        else:
            x0, y0, x1, y1 = s
            ang = 0.0
        if abs(ang) < 1e-6:
            d.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)
        else:
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            th = math.radians(ang)
            pts = []
            for (px, py) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
                dx, dy = px - cx, py - cy
                pts.append((cx + dx * math.cos(th) - dy * math.sin(th),
                            cy + dx * math.sin(th) + dy * math.cos(th)))
            d.polygon(pts, fill=255)
    return np.array(pil)


def _vertical_pieces(text: str, box: tuple, to_mm, scale_y: float, speed: float,
                     angle: float, fit: str = "contain") -> list:
    """把 text 逐字自上而下排进 box, 返回各字轨迹片段 (等比缩放, 保持字形宽高比)"""
    x0, y0, x1, y1 = box
    n = len(text)
    slot = (y1 - y0) / n
    out = []
    for k, ch in enumerate(text):
        top = y1 - k * slot
        bot = top - slot
        pad = slot * 0.10
        t = _font_text_into_block(ch, (x0, bot + pad, x1, top - pad), to_mm,
                                  font_mm=max((slot - 2 * pad) * scale_y, 1.0),
                                  speed=speed, angle=angle, fit=fit)
        if t is not None and len(t) > 1:
            out.append(t)
    return out


def _render_text_block(text: str, box_px: tuple, to_mm, scale_y: float, speed: float,
                       direction: str = "h", angle: float = 0.0, move_vmax: float = 3.0,
                       move_thresh: float = 30.0):
    """把一段文字渲染进 box_px, 返回 (N,3) 轨迹。

    direction='v' 为**竖排**; 文本中用 '|' 分隔多列(如碑文), 各列在框内均分宽度、
    按字宽=列宽保持方形并垂直居中。
    direction='h' 为横排(整行一个 bbox)。angle 见 _font_text_into_block。
    """
    x0, y0, x1, y1 = box_px
    pieces = []
    if direction == "v":
        if "|" in text:
            cols = [c for c in text.split("|") if c]
            n = len(cols)
            if n:
                cw = (x1 - x0) / n
                mid = (y0 + y1) / 2.0
                for i, ct in enumerate(cols):
                    cxx = x0 + i * cw
                    colh = min((y1 - y0), len(ct) * cw * 1.02)
                    pieces += _vertical_pieces(ct, (cxx, mid - colh / 2.0,
                                                    cxx + cw, mid + colh / 2.0),
                                               to_mm, scale_y, speed, angle)
        elif len(text) > 1:
            pieces += _vertical_pieces(text, box_px, to_mm, scale_y, speed, angle)
        else:
            t = _font_text_into_block(text, box_px, to_mm,
                                      font_mm=max((y1 - y0) * scale_y, 1.0),
                                      speed=speed, angle=angle)
            if t is not None and len(t) > 1:
                pieces.append(t)
    else:
        t = _font_text_into_block(text, box_px, to_mm,
                                  font_mm=max((y1 - y0) * scale_y, 1.0), speed=speed,
                                  angle=angle)
        if t is not None and len(t) > 1:
            pieces.append(t)
    if not pieces:
        return None
    if len(pieces) == 1:
        return pieces[0]
    segs, prev = [], None
    for t in pieces:
        if prev is not None:
            segs.append(_z_ramp(prev, PEN_DOWN_Z, PEN_UP_Z, RAMP_STEPS))
            mv = _move_xy_auto(prev, t[0, :2], 0.5, move_vmax, move_thresh)
            if len(mv) > 0:
                segs.append(mv)
        segs.append(t)
        prev = t[-1, :2]
    return np.concatenate(segs, axis=0).astype(np.float32)


def contours_to_trajectory(
    contours: list[np.ndarray],
    img_w: int,
    img_h: int,
    step_mm: float = STEP_DIST_MM,
    fit_mode: str = "居中留白",
    merge_dist_mm: float = MERGE_DIST_MM,
    area: tuple = None,
    order_mode: str = "semantic",
    order_alpha: float = 1.0,
    replace_texts: list = None,
    replace_blocks: list = None,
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

    # ── 图内文字替换: 检测文字块 → 剔除其轮廓, 稍后用字体按笔顺重写 ──
    render_jobs: list = []          # [(bbox_px, text, dir)]
    if replace_blocks:
        # 用给定 box 重写文字; 并剔除"中心落在 box 内"的原笔画
        for b in replace_blocks:
            render_jobs.append((tuple(b["box"]), b["text"], b.get("dir", "h"),
                                float(b.get("angle", 0.0))))
        boxes = [b["box"] for b in replace_blocks]
        drop = set()
        for i, c in enumerate(contours):
            for (bx0, by0, bx1, by1) in boxes:
                inside = ((c[:, 0] >= bx0) & (c[:, 0] <= bx1) &
                          (c[:, 1] >= by0) & (c[:, 1] <= by1))
                if inside.any():
                    drop.add(i)
                    break
        contours = [c for i, c in enumerate(contours) if i not in drop]
        print(f"  [replace-blocks] {len(render_jobs)} 个文字块, "
              f"剔除区内原笔画 {len(drop)} 条, 保留图案 {len(contours)} 条")
    elif replace_texts:
        all_blocks = detect_text_blocks(contours)
        n_use = min(len(replace_texts), len(all_blocks))
        if len(all_blocks) != len(replace_texts):
            print(f"  [replace-text] 检测到 {len(all_blocks)} 个文字块, "
                  f"提供 {len(replace_texts)} 段文字 → 按序匹配前 {n_use} 个")
        drop = set()
        for b in all_blocks[:n_use]:
            drop.update(b["mem"])
        contours = [c for i, c in enumerate(contours) if i not in drop]
        print(f"  [replace-text] 剔除图中文字 {len(drop)} 条笔画, 保留图案 {len(contours)} 条")
        render_jobs = [(b["bbox"], s, "h", 0.0) for b, s in zip(all_blocks[:n_use], replace_texts)]

    contours_mm = [to_mm(c) for c in contours]
    order = order_contours(contours_mm, mode=order_mode, alpha=order_alpha)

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

    # ── 图内文字 → 用字体按笔顺书写 (映射到原文字块的相同位置/大小) ──
    hz_speed = step_mm / 0.1          # hanzi 基础步长 0.1mm, 折算成速度倍率
    for bbox, s, d, ang in render_jobs:
        tt = _render_text_block(s, bbox, to_mm, scale_y, hz_speed, d, ang)
        if tt is None or len(tt) < 2:
            continue
        if prev_end is not None:
            segments.append(_z_ramp(prev_end, PEN_DOWN_Z, PEN_UP_Z, RAMP_STEPS))
            move = _move_xy(prev_end, tt[0, :2], step_mm)
            if len(move) > 0:
                segments.append(move)
        segments.append(tt)
        prev_end = tt[-1, :2]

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
