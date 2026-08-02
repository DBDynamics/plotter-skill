"""
失能程序：释放所有电机（断电）
"""
from libpro import Bee
import time

def main():
    m = Bee()

    try:
        for mid in range(4):
            m.setPowerOff(mid)
            print(f"电机{mid} 已失能")
            time.sleep(0.1)

        print("所有电机已释放")
    finally:
        m.stop()
        print("stop 释放资源")

if __name__ == "__main__":
    main()
