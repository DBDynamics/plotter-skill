"""
使能程序：对所有4个电机上电使能
"""
from libpro import Bee
import time

def main():
    m = Bee()

    try:
        for mid in range(4):
            m.setPowerOnPro(id=mid, soft_limit=0, open_loop=0, with_break=0, limit_off=1)
            print(f"电机{mid} 已使能 (limit_off=1)")
            time.sleep(0.1)

        print("所有电机使能完成")

        # 设置同步插补位置模式
        for mid in range(4):
            m.setSyncInterpolationPositionMode(mid)
        print("运行模式设置完成")
    finally:
        m.stop()
        print("stop 释放资源")

if __name__ == "__main__":
    main()
