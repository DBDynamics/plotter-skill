#!/usr/bin/env python3
"""
部署设备端脚本到画图机 (V3s 控制器)

将 device/ 目录下的脚本 (libgantry/play_trajectory/go_home/...) 通过 scp
推送到设备 <REMOTE_DIR> 目录。设备上的 libpro/libio 为系统库, 无需部署。

用法:
    python deploy.py                # 部署到 root@192.168.10.109:/root/plotter
    python deploy.py --ip 1.2.3.4   # 指定 IP
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DEVICE_IP, DEVICE_USER, REMOTE_DIR

DEVICE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "device"
)


def main():
    parser = argparse.ArgumentParser(description="部署设备端脚本到画图机 (V3s)")
    parser.add_argument("--ip", default=DEVICE_IP, help=f"设备 IP (默认 {DEVICE_IP})")
    parser.add_argument("--user", default=DEVICE_USER, help=f"SSH 用户 (默认 {DEVICE_USER})")
    parser.add_argument("--dir", default=REMOTE_DIR, help=f"远端目录 (默认 {REMOTE_DIR})")
    args = parser.parse_args()

    host = f"{args.user}@{args.ip}"
    scripts = sorted(f for f in os.listdir(DEVICE_DIR) if f.endswith(".py"))

    print(f"部署到 {host}:{args.dir}")
    try:
        subprocess.run(["ssh", host, f"mkdir -p {args.dir}"], check=True)
    except FileNotFoundError:
        print("错误: 未找到 ssh 命令, 请安装 OpenSSH 客户端", file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError:
        print(f"错误: 无法连接设备 {host}, 请检查网络/SSH 免密配置", file=sys.stderr)
        sys.exit(1)

    for f in scripts:
        src = os.path.join(DEVICE_DIR, f)
        print(f"  ↑ {f}")
        subprocess.run(
            ["scp", src, f"{host}:{args.dir}/"], check=True
        )
    print(f"✓ 已部署 {len(scripts)} 个脚本到 {host}:{args.dir}")


if __name__ == "__main__":
    main()
