"""图片处理器：Canny边缘检测 / 线条骨架化 + 轮廓提取"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from config import CANNY_THRESHOLD1, CANNY_THRESHOLD2, GAUSSIAN_KERNEL


def load_image(path: str) -> np.ndarray:
    """加载图片为 RGB 数组 (支持中文路径)

    cv2.imread 在 Windows 上无法读取非 ASCII 路径,
    改用 np.fromfile + imdecode 绕过该限制。
    """
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法加载图片: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def extract_contours(
    img_rgb: np.ndarray,
    threshold1: int = CANNY_THRESHOLD1,
    threshold2: int = CANNY_THRESHOLD2,
    kernel_size: int = GAUSSIAN_KERNEL,
    min_area: int = 10,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Canny 边缘检测 + 轮廓提取

    适用于照片/自然图片。检测亮度梯度变化处作为边缘,
    每条线会产生两侧两条平行轮廓(正常行为).

    返回:
        edge_img: Canny 边缘图 (H, W)
        contours: 轮廓列表, 每个 (N, 2) float32, Y 已翻转(原点左下角)
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    edges = cv2.Canny(blurred, threshold1, threshold2)

    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    h, w = img_rgb.shape[:2]
    good = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        pts = c.squeeze(1).astype(np.float32)  # (N, 2)
        pts[:, 1] = h - 1 - pts[:, 1]  # Y 翻转
        good.append(pts)

    return edges, good


def extract_skeleton_contours(
    img_rgb: np.ndarray,
    binary_thresh: int = 120,
    min_len: int = 10,
    adaptive: bool = False,
    block_size: int = 31,
    c_offset: int = 5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    二值化 + 骨架化 + 轮廓提取

    适用于线条图/线稿(黑笔白底)。将线条骨架化为单像素宽度的中心线,
    再提取轮廓，不会产生双线.

    adaptive=True 时用高斯自适应阈值 (ADAPTIVE_THRESH_GAUSSIAN_C):
    适合照片/灰度渐变图转单线稿 — 局部暗区不会被整片当前景,
    只保留真实结构线, 避免色块区域骨架化产生的噪声分叉。

    返回:
        skeleton_img: 骨架化结果图 (H, W)
        contours: 轮廓列表, 每个 (N, 2) float32, Y 已翻转(原点左下角)
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    if adaptive:
        # 自适应阈值: 局部均值比较, 适合光照/亮度不均的照片
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block_size, c_offset)
    else:
        # 反相二值化: 黑色线条 → 白色前景
        _, binary = cv2.threshold(gray, binary_thresh, 255, cv2.THRESH_BINARY_INV)

    # 骨架化: 压缩到单像素宽度的中心线
    skeleton = (skeletonize(binary > 0) * 255).astype(np.uint8)

    cnts, _ = cv2.findContours(skeleton, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    good = []
    for c in cnts:
        pts = c.squeeze(1).astype(np.float32)
        if len(pts.shape) != 2:
            continue
        # 按长度过滤, 只剔除像素级噪点。
        # 骨架线条是开放轮廓, cv2.contourArea 近似为 0,
        # 用面积过滤会误删真实线条(如太阳里的眼睛/嘴巴)
        if len(pts) < min_len:
            continue
        # 跳过包围整张图的边界轮廓
        if pts[:, 0].max() < 5 or pts[:, 1].max() < 5:
            continue
        pts[:, 1] = h - 1 - pts[:, 1]  # Y 翻转
        good.append(pts)

    return skeleton, good
