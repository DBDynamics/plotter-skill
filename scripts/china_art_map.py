"""中国地图艺术化装饰合成 → 轨迹 NPY
地图省界线(SVG解析)居中, 周围加手绘风太阳/云/花/星/草装饰, 输出轨迹.
"""
import numpy as np
import cv2
from PIL import Image
from skimage.morphology import skeletonize

# ── 画布 ──
CANVAS_W, CANVAS_H = 150.0, 250.0   # mm
Z_UP, Z_DOWN = -2.0, -3.5
STEP = 0.5  # mm/点

# ── 1. 加载 SVG 解析的省份边界折线 ──
def load_map_lines(npy_path):
    polys = np.load(npy_path, allow_pickle=True)
    out = [p.astype(np.float64) for p in polys if len(p) >= 4]
    # SVG 坐标范围 (画布 1000x850, y 大=下; 绘图坐标 y 大=上 → 翻转)
    for p in out:
        p[:, 1] = 850.0 - p[:, 1]
    return out

# ── 2. 折线 → 0.5mm 采样 ──
def resample_pts(pts, step=STEP):
    """按折线长度均匀采样为 step mm 间隔的点列(含首尾)"""
    seg_len = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(axis=1))
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    total = cum[-1]
    if total < 0.3:
        return pts[:1]
    n = max(2, int(round(total / step)))
    ts = np.linspace(0, 1, n)
    # 插值到折线上
    xs = np.interp(ts * total, cum, pts[:, 0])
    ys = np.interp(ts * total, cum, pts[:, 1])
    return np.stack([xs, ys], axis=1)

def poly_to_traj_pts(poly, step=STEP):
    """多边形骨架线 → 点列(每个点一次, 不闭合除非原线闭合)"""
    return resample_pts(poly, step)

# ── 3. 圆/弧/花瓣等装饰生成 (参数化, 返回点列) ──
def circle_pts(cx, cy, r, step=STEP, closed=True):
    circ = 2 * np.pi * r
    n = max(8, int(round(circ / step)))
    th = np.linspace(0, 2 * np.pi, n if not closed else n + 1)[:-1] if closed else np.linspace(0, 2*np.pi, n)
    return np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], axis=1)

def sun_pts(cx, cy, r_core, n_rays=8, ray_len=8.0, step=STEP):
    """太阳: 圆 + 放射光芒(每道从圆边到ray_len外)"""
    segs = [circle_pts(cx, cy, r_core, step, closed=True)]
    for i in range(n_rays):
        ang = 2 * np.pi * i / n_rays
        x0, y0 = cx + r_core * np.cos(ang), cy + r_core * np.sin(ang)
        x1, y1 = cx + (r_core + ray_len) * np.cos(ang), cy + (r_core + ray_len) * np.sin(ang)
        segs.append(np.array([[x0, y0], [x1, y1]], dtype=np.float32))
    return segs

def cloud_pts(cx, cy, w, h, step=STEP):
    """云朵: 3 个重叠圆的上半轮廓 + 底部平线, 手绘云形"""
    segs = []
    # 参数: 三个圆半径
    r_big = w * 0.30
    r_mid = w * 0.24
    r_sml = w * 0.18
    # 左圆 → 中圆 → 右圆 画连续外轮廓 (从左侧底→过顶→右侧底)
    # 简化: 用三个半圆弧叠加在云底部平线上
    pts = []
    # 主弧线: 从云左下到右下 经过两个圆顶
    x_l = cx - w*0.36
    x_r = cx + w*0.36
    n = max(10, int(w*3.0/step))
    # 用正弦近似云朵上缘
    ts = np.linspace(0, 1, n)
    xs = x_l + (x_r-x_l)*ts
    # 云顶起伏: 两个主峰 + 一个小峰
    ys = (cy + h*0.2
          - h*0.55*np.exp(-((xs-(cx-w*0.16))/ (w*0.18))**2)
          - h*0.62*np.exp(-((xs-(cx+w*0.14))/(w*0.20))**2)
          - h*0.38*np.exp(-((xs-(cx-w*0.30))/(w*0.12))**2))
    top = np.stack([xs, ys], axis=1)
    segs.append(top)
    # 底部平线
    segs.append(np.array([[x_l, cy-h*0.15], [x_r, cy-h*0.15]], dtype=np.float32))
    return segs

def flower_pts(cx, cy, r, n_petals=6, step=STEP):
    """花: 中心圆 + n 片花瓣(每片=整圆挤压成椭圆?) 简单: n个小圆绕中心"""
    segs = [circle_pts(cx, cy, r*0.28, step, closed=True)]
    for i in range(n_petals):
        ang = 2 * np.pi * i / n_petals + np.pi/6
        pcx = cx + 1.4 * r * np.cos(ang)
        pcy = cy + 1.4 * r * np.sin(ang)
        segs.append(circle_pts(pcx, pcy, r*0.55, step, closed=True))
    # 茎
    segs.append(np.array([[cx, cy - r*1.0], [cx, cy - r*3.2]], dtype=np.float32))
    return segs

def grass_pts(cx, cy_base, n=5, h=8.0, w=5.0, step=STEP):
    """草丛: n 根弧线从底部向上"""
    segs = []
    for i in range(n):
        gx = cx + (i - n/2) * w / n
        segs.append(np.array([[gx, cy_base], [gx + w*0.15, cy_base + h*0.7], [gx + w*0.05, cy_base + h]], dtype=np.float32))
    return segs

# ── 4. 主流程: 合成 + 保存轨迹 ──
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='/tmp/china_prov_polys_full.npy')
    ap.add_argument('-o', '--output', default='outputs/china_art.npy')
    ap.add_argument('--no-deco', action='store_true')
    args = ap.parse_args()

    polys = load_map_lines(args.map)
    print(f'地图边界线: {len(polys)} 条')

    # SVG 内容范围 (翻转后 y 大=上)
    allx = np.concatenate([p[:,0] for p in polys])
    ally = np.concatenate([p[:,1] for p in polys])
    mw, mh = allx.max()-allx.min(), ally.max()-ally.min()
    print(f'  地图内容: {mw:.0f}x{mh:.0f} (SVG坐标)')

    # 地图目标高度占画布 ~34% → 留大量空间给装饰
    map_h_mm = 85.0
    # 主体范围: 去除极西/极南极小突出避免中心偏移 (仍保留线条本身)
    x_main = allx[(allx >= 30) & (allx <= 950)]
    y_main = ally[(ally >= 20) & (ally <= 800)]
    xc, yc = (x_main.min()+x_main.max())/2, (y_main.min()+y_main.max())/2
    mh_main = y_main.max() - y_main.min()
    mw_main = x_main.max() - x_main.min()
    map_scale = map_h_mm / mh_main
    map_w_mm = mw_main * map_scale
    cx = CANVAS_W / 2        # 地图水平中心 → 画布中心
    cy0 = 118.0              # 地图中心 Y (mm, 画布坐标Y大=上)

    parts = []  # 每元素为 (xys) 折线

    def emit(segs):
        for s in segs:
            if len(s) < 1:
                continue
            parts.append(s.astype(np.float32))

    # 地图线 (中心对齐)
    map_segs = []
    for poly in polys:
        if len(poly) < 2:
            continue
        p = poly.copy()
        p[:, 0] = cx + (p[:, 0] - xc) * map_scale
        p[:, 1] = cy0 + (p[:, 1] - yc) * map_scale
        map_segs.append(p)
    emit(map_segs)
    print(f'  地图范围: X[{min(p[:,0].min() for p in map_segs):.0f},{max(p[:,0].max() for p in map_segs):.0f}] '
          f'Y[{min(p[:,1].min() for p in map_segs):.0f},{max(p[:,1].max() for p in map_segs):.0f}]')

    if not args.no_deco:
        # ── 装饰元素 (围绕地图, 地图占 X[20,130] Y[72,166]) ──
        # 太阳: 左上天空 (地图上方偏左)
        emit(sun_pts(22, 230, 10, n_rays=10, ray_len=7))
        # 云: 右上天空
        emit(cloud_pts(126, 232, 26, 9))
        # 云2: 左上小云(太阳下方偏左天空)
        emit(cloud_pts(46, 210, 16, 6))
        # 云3: 中间偏上云
        emit(cloud_pts(88, 196, 14, 5))
        # 飞鸟 (地图上方点缀)
        def bird_pts(cx, cy, w, step=STEP):
            n = max(6, int(w*2/step))
            ts = np.linspace(-1, 1, n)
            x = cx + ts*w/2
            y = cy - 1.2*(1-ts**2)*w/4
            # 双弧: 前半上升后半下降模拟翅膀
            return np.stack([x, y], axis=1)
        emit([bird_pts(52, 178, 7)])
        emit([bird_pts(66, 185, 6)])
        emit([bird_pts(80, 177, 5)])
        # 花: 左下角
        emit(flower_pts(20, 42, 6))
        emit(flower_pts(38, 30, 4.5))
        # 花: 右下角
        emit(flower_pts(128, 40, 6))
        # 花2: 右下第二朵
        emit(flower_pts(112, 24, 4))
        # 草丛底部
        emit(grass_pts(14, 8, n=6))
        emit(grass_pts(44, 8, n=5))
        emit(grass_pts(102, 8, n=5))
        emit(grass_pts(132, 8, n=6))
        # 星星点缀天空
        def star_pts(cx, cy, r, step=STEP):
            pts = []
            for i in range(10):
                ang = -np.pi/2 + i * np.pi/5
                rr = r if i % 2 == 0 else r*0.45
                pts.append([cx + rr*np.cos(ang), cy + rr*np.sin(ang)])
            pts.append(pts[0])
            return np.array(pts, dtype=np.float32)
        emit([star_pts(58, 224, 2.6)])
        emit([star_pts(74, 236, 2)])
        emit([star_pts(96, 225, 2.2)])
        emit([star_pts(142, 218, 1.8)])
        emit([star_pts(34, 240, 1.8)])
        emit([star_pts(110, 240, 1.6)])
        print('装饰: 太阳/云×3/飞鸟×3/花×4/草/星×6 已加')

    # ── 输出轨迹 (抬笔移动 + 落笔画) ──
    # 原则: 任何水平移动前必须已抬笔(原地抬到位), 任何落笔前必须先原地到位
    traj_parts = []
    pos = None
    pen_down = False
    for p in parts:
        if len(p) < 2:
            continue
        # 1) 若笔在纸上 → 原地抬笔 (3帧 Z 过渡, XY 不动)
        if pen_down and pos is not None:
            traj_parts.append(np.array([[pos[0], pos[1], Z_DOWN],
                                        [pos[0], pos[1], Z_DOWN],
                                        [pos[0], pos[1], Z_UP]], dtype=np.float32))
            pen_down = False
        # 2) 抬笔水平空移到本段起点 (严格 0.5mm/点)
        start_xy = np.array([p[0,0], p[0,1]])
        ref = pos if pos is not None else np.array([0.0, 0.0])
        d = np.hypot(start_xy[0]-ref[0], start_xy[1]-ref[1])
        if d > 0.05:
            m = max(2, int(round(d/STEP)))
            mx = np.linspace(ref[0], start_xy[0], m)
            my = np.linspace(ref[1], start_xy[1], m)
            traj_parts.append(np.column_stack([mx, my, np.full(m, Z_UP)]).astype(np.float32))
        # 3) 原地落笔 (3帧 Z 过渡, XY 不动)
        traj_parts.append(np.array([[start_xy[0], start_xy[1], Z_UP],
                                    [start_xy[0], start_xy[1], Z_UP],
                                    [start_xy[0], start_xy[1], Z_DOWN]], dtype=np.float32))
        # 4) 画线 (重采样到 0.5mm)
        sp = resample_pts(p, STEP)
        traj_parts.append(np.column_stack([sp[:,0], sp[:,1], np.full(len(sp), Z_DOWN)]).astype(np.float32))
        pos = sp[-1][:2]
        pen_down = True

    traj = np.concatenate(traj_parts, axis=0).astype(np.float32)
    # 收笔抬笔 (原地抬到最高)
    last = traj[-1]
    traj = np.concatenate([traj,
        np.array([[last[0], last[1], Z_DOWN],
                  [last[0], last[1], Z_UP],
                  [last[0], last[1], Z_UP]], dtype=np.float32)], axis=0)
    np.save(args.output, traj)
    n_down = int((traj[:,2] < -2.5).sum())
    print(f'✓ 已生成: {args.output}  总帧 {len(traj)}  落笔点 {n_down}  预计 {len(traj)*10/1000:.0f}s')

if __name__ == '__main__':
    main()
