# plotter-skill

画图机控制 Skill — 任何 AI agent 克隆后即可通过一条命令让画图机（龙门架绘图平台）画图。

## 它能做什么

| 类型 | 说明 | 示例 |
|------|------|------|
| 文本 | 汉字按正确笔顺书写（Hanzi Writer 笔画数据），英文用 Caveat 手写笔顺骨架 | `--type text --content "你好世界"` |
| 图片 | 轮廓提取转线稿（线条骨架 / Canny 边缘） | `--type image --input sun.png` |
| 合成 | 上部图片 + 下部文字 | `--type compose --image sun.png --text "阳光正好"` |

## 架构

```
[PC] scripts/ 生成轨迹 NPY ──scp──► [V3s 控制器 192.168.10.109] /root/
                                      python play_trajectory.py   ◄──ssh──
```

- `scripts/`：PC 端轨迹生成（Python 3.9+）
- `device/`：设备端脚本（依赖设备上预装的 `libpro`/`libio` 系统库），需 `deploy.py` 推送到设备
- `data/`：字体与笔画数据；汉字笔画数据运行时按需下载并缓存到 `data/hanzi/`
- `outputs/`：生成的轨迹文件（已 gitignore）

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 部署设备端脚本（需 SSH 免密可连 root@192.168.10.109）
python scripts/deploy.py

# 3. 一条命令画图
python scripts/draw_and_play.py --type text --content "你好世界"
python scripts/draw_and_play.py --type image --input data/sun.png
python scripts/draw_and_play.py --type compose --image data/sun.png --text "阳光正好" -s 5
```

> 部署与上传使用 `scp -O`（legacy 协议）：设备端 V3s 精简系统未安装
> sftp-server，默认 SFTP 协议会连接失败。该处理已内置在脚本中，无需手动干预。

## 实测示例

已在真机（V3s 控制器 192.168.10.109）验证通过：

```bash
# 汉字按笔顺书写, 字高自动铺满画布 (~82s)
python scripts/draw_and_play.py --type text --content "测试成功" -o test_success.npy

# 指定 10mm 小字, 居中绘制 (~6s)
python scripts/draw_and_play.py --type text --content "测试成功" -o test_10mm.npy -f 10 -s 5
```

实测要点：
- 设备端工作目录为 `/root`（脚本与轨迹均部署于此），`libpro.py`/`libio.py` 系统库也位于该目录，播放脚本可直接导入
- `-f 10` 时轨迹范围 X[57.3,92.7] Y[120,128.1]，四字约 35×8mm，位于画布中央
- 播放完成后设备自动回到原点

常用参数（`draw_and_play.py`）：

| 参数 | 说明 |
|------|------|
| `-s, --speed N` | 速度倍率，默认 5 = 50mm/s，10 = 100mm/s |
| `-f, --font-height MM` | 字高（text 类型，默认自动） |
| `-m, --mode` | 图片处理模式：`线条骨架`（默认）/ `Canny边缘` |
| `--fit` | 图片适配：`居中留白`（默认）/ `拉伸填满` |
| `--no-upload` | 仅本地生成，不上传 |
| `--no-play` | 生成+上传，不播放 |
| `--ip / --user / --dir` | 覆盖设备配置（默认 192.168.10.109 / root / /root） |

## 坐标约定

- 原点 (0, 0) = 画布左下角；画布 150mm(X) × 250mm(Y)
- NPY 轨迹为 `(N, 3)` 数组 `[X_mm, Y_mm, Z]`；Z=-2.0 抬笔，Z=-3.5 落笔
- 软件限位：X∈[-10,185]，Y∈[-10,265]；超限设备端拒绝播放

## 预检轨迹

```bash
python scripts/check_traj.py outputs/trajectory.npy
```

## 数据与版权

- 汉字笔画数据：[hanzi-writer-data](https://github.com/chanind/hanzi-writer-data)（CC BY 4.0），运行时从 CDN 按需下载
- 英文笔顺骨架：[tegaki](https://github.com/KurtGokhan/tegaki)（MIT），已内置 `data/_tegaki/caveat.json`
- 字体：Caveat / Dancing Script（OFL），已内置
- 本仓库代码：MIT（见 LICENSE）

## 硬件参考

- 控制器：Allwinner V3s（电机控制）+ CH32V007K8U（底层外设，RS485/SPI/编码器）
- 电机：X 轴双电机 1280 脉冲/mm，Y/Z 各一，位置同步插补（PDO 流式放送）
