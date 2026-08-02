"""
回到零点 (0, 0, 0)
"""
from libgantry import Gantry

def main():
    g = Gantry()
    try:
        print("回到 (0, 0, 0)...")
        g.movl([0, 0, 0], 3)
        print("已回到零点")
    finally:
        g.stop()
        print("资源已释放")

if __name__ == "__main__":
    main()
