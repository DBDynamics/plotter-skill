"""
零点标定程序
读取4个电机的当前位置，保存为 origin_offset.npy
"""
from libgantry import Gantry
import numpy as np
import time

def main():
    g = Gantry()
    try:
        print("=" * 50)
        print("零点编码器标定")
        print("=" * 50)
        print()
        print("请确保龙门架已处于物理零点位置")
        input("按 Enter 读取当前位置...")

        # 读取4个电机的实际位置
        time.sleep(0.2)
        positions = []
        for mid in range(4):
            pos = g.m.getActualPosition(mid)
            positions.append(pos)
            print(f"  电机{mid} 实际位置: {pos}")

        # 保存为 npy 文件
        filename = "origin_offset.npy"
        np.save(filename, np.array(positions))
        print(f"\n原点偏移数据已保存: {filename}")
        print(f"数据内容: {positions}")

    finally:
        g.stop()
        print("资源已释放")

if __name__ == "__main__":
    main()
