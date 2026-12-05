"""全局配置常量"""

import os

# 画布尺寸 (mm) — 输出轨迹最大范围
CANVAS_WIDTH_MM = 150
CANVAS_HEIGHT_MM = 250

# 默认走笔速度 (mm/s)
DEFAULT_SPEED_MM_PER_S = 50

# 采样间隔 (ms)
SAMPLE_INTERVAL_MS = 10

# 每步距离 (mm) = 速度 × 时间
STEP_DIST_MM = DEFAULT_SPEED_MM_PER_S * (SAMPLE_INTERVAL_MS / 1000)  # = 0.5 mm

# 路径平滑 sigma (mm) — 用于高斯滤波
# 磨平 Canny 像素级锯齿, 减少短线段抖动
# 0.6mm ≈ 1.2 个步距, 适度平滑不损失细节
SMOOTH_SIGMA_MM = 0.6

# Canny 边缘检测默认阈值
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 150

# 高斯模糊核大小
GAUSSIAN_KERNEL = 5

# 适配方式
FIT_CENTER = "居中留白"
FIT_STRETCH = "拉伸填满"
FIT_OPTIONS = [FIT_CENTER, FIT_STRETCH]

# 处理模式
MODE_EDGE = "Canny边缘"
MODE_SKELETON = "线条骨架"
MODE_OPTIONS = [MODE_EDGE, MODE_SKELETON]

# 轮廓合并距离 (mm) — 轮廓间距小于此值时直接连线不抬笔
# 抬落笔已优化(1段连续流+保留压力), 可调小以保留近距离独立线条(如太阳的眼睛/嘴巴)
MERGE_DIST_MM = 0.5

# 窗口尺寸
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 800

# ── 画图机设备配置 (V3s 控制器) ──
# 轨迹通过 scp 上传、ssh 在设备上播放; 设备端脚本需先部署 (python deploy.py)
# 画图机 V3s 走 DHCP，换过 IP (.109 → .146)。优先读环境变量 PLOTTER_HOST,
# 避免再出现「换 IP 就得改代码」; 未设时回退到最近一次实证过的地址。
DEVICE_IP = os.getenv("PLOTTER_HOST", "192.168.10.146")
DEVICE_USER = "root"
REMOTE_DIR = "/root"   # 设备端工作目录: 脚本/轨迹均部署到 /root
