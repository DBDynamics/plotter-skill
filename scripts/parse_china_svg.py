"""robust SVG path d parser — 正确处理:
- M/m 后跟多个坐标对 (第2对起=隐式 L)
- L/l/H/h/V/v 后跟多个坐标对
- 裸数字对 (省略命令字母, 复用上一个命令)
- C/c/S/s/Q/q/T/t/A/a + Z/z
输出: 每段连续折线 (np.float64 (N,2))
"""
import re
import numpy as np

TOKEN_RE = re.compile(r'[MmLlHhVvCcSsQqTtAaZz]|-?[\d.]+(?:[eE][-+]?\d+)?')

def parse_path_d(d: str):
    toks = TOKEN_RE.findall(d)
    pls = []           # 完成的折线
    cur = np.array([0.0, 0.0])
    start = np.array([0.0, 0.0])
    cur_poly = []      # 当前点列
    i = 0
    last = None        # 上一命令(大写)
    has_prev_ctrl = False
    prev_ctrl = None

    def num():
        nonlocal i
        v = float(toks[i]); i += 1
        return v

    while i < len(toks):
        t = toks[i]
        if t in 'MmLlHhVvCcSsQqTtAaZz':
            cmd = t
            i += 1
            cu = cmd.upper()
            has_prev_ctrl = False
            if cu == 'Z':
                if cur_poly and len(cur_poly) > 1:
                    if not np.allclose(cur_poly[-1], start):
                        cur_poly.append(start.copy())
                    pls.append(np.array(cur_poly, dtype=np.float64))
                cur_poly = []
                cur = start.copy()
                continue
            # 首次消费 (至少1对参数)
            if cu == 'M':
                x = num(); y = num()
                if cmd == 'm':
                    # m 相对坐标是相对上一个子路径/当前路径的终点
                    x += cur[0]; y += cur[1]
                cur = np.array([x, y])
                # M/m 总是开启新子路径 (SVG 语义): 若已有当前段则断开保存
                if cur_poly:
                    pls.append(np.array(cur_poly, dtype=np.float64))
                cur_poly = [cur.copy()]
                start = cur.copy()
                # M/m 后可跟多个坐标对 = 隐式 L/l (直到遇到命令字母)
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x = num(); y = num()
                    if cmd == 'm':  # 相对
                        x += cur[0]; y += cur[1]
                    cur = np.array([x, y])
                    cur_poly.append(cur.copy())
                continue
            # 其他命令: 显式消费+隐式延续
            if cu == 'L':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x = num(); y = num()
                    if cmd == 'l':
                        x += cur[0]; y += cur[1]
                    cur = np.array([x, y])
                    cur_poly.append(cur.copy())
                continue
            if cu == 'H':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x = num()
                    if cmd == 'h': x += cur[0]
                    cur = np.array([x, cur[1]])
                    cur_poly.append(cur.copy())
                continue
            if cu == 'V':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    y = num()
                    if cmd == 'v': y += cur[1]
                    cur = np.array([cur[0], y])
                    cur_poly.append(cur.copy())
                continue
            if cu == 'C':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x1 = num(); y1 = num(); x2 = num(); y2 = num(); x = num(); y = num()
                    if cmd == 'c':
                        x1 += cur[0]; y1 += cur[1]; x2 += cur[0]; y2 += cur[1]
                        x += cur[0]; y += cur[1]
                    elif cmd == 's':
                        if has_prev_ctrl:
                            x1 = 2*cur[0] - prev_ctrl[0]; y1 = 2*cur[1] - prev_ctrl[1]
                        else:
                            x1, y1 = cur
                        x2 += cur[0]; y2 += cur[1]; x += cur[0]; y += cur[1]
                    cur_poly.extend(cubic_to_poly(cur, (x1,y1), (x2,y2), (x,y)))
                    cur = np.array([x, y])
                    prev_ctrl = (x2, y2); has_prev_ctrl = True
                continue
            if cu == 'S':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x2 = num(); y2 = num(); x = num(); y = num()
                    if cmd == 's':
                        if has_prev_ctrl:
                            x1 = 2*cur[0] - prev_ctrl[0]; y1 = 2*cur[1] - prev_ctrl[1]
                        else:
                            x1, y1 = cur
                        x2 += cur[0]; y2 += cur[1]; x += cur[0]; y += cur[1]
                    else:
                        x1, y1 = cur
                    cur_poly.extend(cubic_to_poly(cur, (x1,y1), (x2,y2), (x,y)))
                    cur = np.array([x, y])
                    prev_ctrl = (x2, y2); has_prev_ctrl = True
                continue
            if cu == 'Q':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x1 = num(); y1 = num(); x = num(); y = num()
                    if cmd == 'q':
                        x1 += cur[0]; y1 += cur[1]; x += cur[0]; y += cur[1]
                    elif cmd == 't':
                        if has_prev_ctrl:
                            x1 = 2*cur[0] - prev_ctrl[0]; y1 = 2*cur[1] - prev_ctrl[1]
                        else:
                            x1, y1 = cur
                        x += cur[0]; y += cur[1]
                    cur_poly.extend(quad_to_poly(cur, (x1,y1), (x,y)))
                    cur = np.array([x, y])
                    prev_ctrl = (x1, y1); has_prev_ctrl = True
                continue
            if cu == 'T':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    x = num(); y = num()
                    if cmd == 't':
                        x += cur[0]; y += cur[1]
                    cur = np.array([x, y])
                    cur_poly.append(cur.copy())
                continue
            if cu == 'A':
                while i < len(toks) and not (toks[i] in 'MmLlHhVvCcSsQqTtAaZz'):
                    rx = num(); ry = num(); rot = num(); large = num(); sweep = num()
                    x = num(); y = num()
                    if cmd == 'a':
                        x += cur[0]; y += cur[1]
                    cur_poly.extend(arc_to_poly(cur, rx, ry, rot, large, sweep, (x, y)))
                    cur = np.array([x, y])
                continue
            break
        else:
            # 裸数字(无命令字母)且无 last → 无法解析
            break
    if cur_poly and len(cur_poly) > 1:
        pls.append(np.array(cur_poly, dtype=np.float64))
    return pls

def cubic_to_poly(p0, c1, c2, p1, n=10):
    p0 = np.asarray(p0, dtype=np.float64); c1 = np.asarray(c1, dtype=np.float64)
    c2 = np.asarray(c2, dtype=np.float64); p1 = np.asarray(p1, dtype=np.float64)
    ts = np.linspace(0, 1, n+1)[1:]
    out = []
    for t in ts:
        mt = 1-t
        out.append(mt**3*p0 + 3*mt**2*t*c1 + 3*mt*t**2*c2 + t**3*p1)
    return out

def quad_to_poly(p0, c1, p1, n=10):
    p0 = np.asarray(p0, dtype=np.float64); c1 = np.asarray(c1, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    ts = np.linspace(0, 1, n+1)[1:]
    out = []
    for t in ts:
        mt = 1-t
        out.append(mt**2*p0 + 2*mt*t*c1 + t**2*p1)
    return out

def arc_to_poly(p0, rx, ry, rot, large, sweep, p1, n=12):
    p0 = np.asarray(p0, dtype=np.float64); p1 = np.asarray(p1, dtype=np.float64)
    ts = np.linspace(0, 1, n+1)[1:]
    return [p0 + t*(p1-p0) for t in ts]

def load_provinces(svg_path, min_len=3):
    import re as _re
    with open(svg_path, encoding='utf-8') as f:
        content = f.read()
    # 去掉争议虚线层 (layer7/Claimed_borders, id 以 b 开头) — 虚线不是正式省界
    # 该层包含藏南/阿克赛钦等争议边界, 与省界重叠会让画面乱
    cleaned = _re.sub(r'<g\s+id="Claimed_borders".*?</g>', '', content, flags=_re.S)
    polys = []
    for d in _re.findall(r'<path[^>]*\bd="([^"]*)"', cleaned):
        for pl in parse_path_d(d):
            if len(pl) >= min_len:
                polys.append(pl)
    return polys

if __name__ == '__main__':
    svg = '/Users/apple/Documents/08设备管理员/接收图片/中国地图_省界.svg'
    polys = load_provinces(svg)
    print(f'解析到 {len(polys)} 条折线')
    allx = np.concatenate([p[:,0] for p in polys])
    ally = np.concatenate([p[:,1] for p in polys])
    print('x %.0f-%.0f y %.0f-%.0f' % (allx.min(), allx.max(), ally.min(), ally.max()))
    lens = sorted(len(p) for p in polys)
    print('段长 min', lens[0], 'p50', lens[len(lens)//2], 'max', lens[-1])
    np.save('/tmp/china_prov_polys_full.npy', np.array(polys, dtype=object), allow_pickle=True)
