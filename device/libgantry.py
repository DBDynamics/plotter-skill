from libpro import Bee
from libio import GPIO
import time
import mmap
import os
import math
import numpy as np
import struct

class Gantry:
    # Init Process
    def __init__(self):
        self.m = Bee()
        self.io = GPIO()

        self.k = []
        # 0号1号电机负责X轴，方向相反（脉冲映射系数符号相反）
        # 2GT同步带 20齿同步轮 电机一转51200脉冲 → 1280 脉冲/mm
        self.k.append(1280.0)    # 电机0 X正向
        self.k.append(-1280.0)   # 电机1 X反向
        self.k.append(1280.0)    # 电机2 Y轴
        self.k.append(1280.0)    # 电机3 Z轴

        # 从标定文件加载原点偏移，不存在时默认全零
        offset_file = os.path.join(os.path.dirname(__file__), "origin_offset.npy")
        if os.path.exists(offset_file):
            self.home_offset = np.load(offset_file).tolist()
            print("home_offset loaded:", self.home_offset)
        else:
            self.home_offset = [0.0, 0.0, 0.0, 0.0]

        self._last_position = [0, 0, 0, 0]  # 各电机脉冲位置
        self._last_xyz = [0.0, 0.0, 0.0]    # 笛卡尔坐标 [x, y, z]

        # 软件限位 (mm)
        self.limit_x_n = -10    # X负向限位
        self.limit_x_p = 185    # X正向限位
        self.limit_y_n = -10    # Y负向限位
        self.limit_y_p = 265    # Y正向限位
        self.limit_z_n = -3.5   # Z负向限位
        self.limit_z_p = 0.5    # Z正向限位

    def _check_limit(self, x, y, z, eps=0.1):
        """检查目标坐标是否在软件限位内，超限则抛出异常
        eps: 浮点容差 (mm)，避免 PDO 转换的微量偏差误报
        """
        if not (self.limit_x_n - eps <= x <= self.limit_x_p + eps):
            raise ValueError(f"X目标 {x:.1f} 超出限位 [{self.limit_x_n}, {self.limit_x_p}]")
        if not (self.limit_y_n - eps <= y <= self.limit_y_p + eps):
            raise ValueError(f"Y目标 {y:.1f} 超出限位 [{self.limit_y_n}, {self.limit_y_p}]")
        if not (self.limit_z_n - eps <= z <= self.limit_z_p + eps):
            raise ValueError(f"Z目标 {z:.1f} 超出限位 [{self.limit_z_n}, {self.limit_z_p}]")

    # 抬笔下笔位置 (Z轴)
    PEN_UP = 0.0
    PEN_DOWN = -3.5

    def pen_up(self, t_s=0.5):
        """抬笔 — Z轴移动到 0"""
        xyz = self.getXYZ()
        self.movj([xyz[0], xyz[1], self.PEN_UP], t_s)

    def pen_down(self, t_s=0.5):
        """下笔 — Z轴移动到 -3.5"""
        xyz = self.getXYZ()
        self.movj([xyz[0], xyz[1], self.PEN_DOWN], t_s)

    def enable(self):
        """使能所有电机 + 设置同步插补位置模式 (幂等, 可重复调用)"""
        for mid in range(4):
            self.m.setPowerOnPro(id=mid, soft_limit=0, open_loop=0,
                                 with_break=0, limit_off=1)
            time.sleep(0.1)
        print("所有电机已使能")

        for mid in range(4):
            self.m.setSyncInterpolationPositionMode(mid)
        print("运行模式设置完成")

    def stop(self):
        self.m.stop()

    def homeAll(self):
        print("start homing ...")
        # 设置回零参数
        for mid in range(0, 4):
            self.m.setHomingDirection(mid, 1)
            self.m.setHomingLevel(mid, 0)
            self.m.setHomingTriggerLevel(mid, 150)
            self.m.setTargetVelocity(mid, 200)

        time.sleep(0.1)
        for mid in range(0, 4):
            self.m.setHomingMode(mid)
        time.sleep(0.5)
        for mid in range(0, 4):
            self.m.waitHomingDone(mid)
            time.sleep(0.1)
        print("home done")

        self._last_position[0] = self.m.getActualPosition(0)
        time.sleep(0.5)
        for mid in range(0, 4):
            self.m.setSyncInterpolationPositionMode(mid)

        time.sleep(0.5)
        self.getXYZ()
        # 回零后移动到安全位置
        safe_pos = [100, 0, 50]
        self.movj(safe_pos, 3)

    def syncPos(self):
        time.sleep(0.5)
        for mid in range(0, 4):
            self._last_position[mid] = self.m.getActualPosition(mid)
        time.sleep(0.5)

    def getXYZ(self):
        """获取当前笛卡尔坐标 [x, y, z] (mm)"""
        for mid in range(0, 4):
            self._last_position[mid] = self.m.getActualPosition(mid)

        # X轴: 取电机0和电机1换算结果的平均值（两者方向相反，换算后应一致）
        x0 = (self._last_position[0] - self.home_offset[0]) / self.k[0]
        x1 = (self._last_position[1] - self.home_offset[1]) / self.k[1]
        x = (x0 + x1) / 2.0
        y = (self._last_position[2] - self.home_offset[2]) / self.k[2]
        z = (self._last_position[3] - self.home_offset[3]) / self.k[3]
        self._last_xyz = [x, y, z]
        print('xyz:', x, y, z)
        return self._last_xyz

    def movj(self, target_xyz, t_s):
        """关节空间运动——目标 [x, y, z] (mm)，直接映射到4个电机"""
        target_x, target_y, target_z = target_xyz
        self._check_limit(target_x, target_y, target_z)
        time_cost = int(t_s * 100)

        # 计算各电机目标脉冲位置
        tp0 = target_x * self.k[0] + self.home_offset[0]
        tp1 = target_x * self.k[1] + self.home_offset[1]
        tp2 = target_y * self.k[2] + self.home_offset[2]
        tp3 = target_z * self.k[3] + self.home_offset[3]

        targets = [tp0, tp1, tp2, tp3]

        for axis in range(0, 4):
            self.m.setKeyFrame(axis_num=axis, key_time=0, key_position=self._last_position[axis])
            self.m.setKeyFrame(axis_num=axis, key_time=1, key_position=self._last_position[axis])
            self.m.setKeyFrame(axis_num=axis, key_time=time_cost - 1, key_position=targets[axis])
            self.m.setKeyFrame(axis_num=axis, key_time=time_cost, key_position=targets[axis])
            self._last_position[axis] = targets[axis]

        self.m.processInterpolation()
        self.m.waitSIP(0)

        self._last_xyz = [target_x, target_y, target_z]

    def movl(self, target_xyz, t_s, v_max=None):
        """笛卡尔空间直线插补

        v_max: 最高线速度 (mm/s), 不传则不限制
        """
        current_xyz = self.getXYZ()
        self._check_limit(target_xyz[0], target_xyz[1], target_xyz[2])

        dx = target_xyz[0] - current_xyz[0]
        dy = target_xyz[1] - current_xyz[1]
        dz = target_xyz[2] - current_xyz[2]
        dist = math.sqrt(dx**2 + dy**2 + dz**2)

        if dist < 0.5:
            return

        # 速度上限限制
        if v_max and dist > 0:
            t_s = max(t_s, dist / v_max)

        # 步数: 保证每步 ≤ 2mm, 同时满足时间分辨率 (100Hz)
        steps = max(int(t_s * 100), int(dist / 2.0), 20)

        self.m._sip_buf_ready_flag = 0
        try:
            for i in range(0, steps + 1):
                t = i / steps
                s = t * t * (3 - 2 * t)  # smoothstep: 零速起停
                px = current_xyz[0] + dx * s
                py = current_xyz[1] + dy * s
                pz = current_xyz[2] + dz * s

                tp0 = px * self.k[0] + self.home_offset[0]
                tp1 = px * self.k[1] + self.home_offset[1]
                tp2 = py * self.k[2] + self.home_offset[2]
                tp3 = pz * self.k[3] + self.home_offset[3]

                self._last_position[0] = tp0
                self._last_position[1] = tp1
                self._last_position[2] = tp2
                self._last_position[3] = tp3

                tx_buf = bytearray(256)
                struct.pack_into('i', tx_buf, 0, int(tp0))
                struct.pack_into('i', tx_buf, 4, int(tp1))
                struct.pack_into('i', tx_buf, 8, int(tp2))
                struct.pack_into('i', tx_buf, 12, int(tp3))

                ret = self.m._sendPDOMsg(tx_buf)
                if ret > 8:
                    time.sleep(0.01)
        finally:
            self.m._sip_buf_ready_flag = 1
            # 通过零位移插补周期同步位置寄存器
            for mid in range(0, 4):
                self.m.setKeyFrame(axis_num=mid, key_time=0, key_position=self._last_position[mid])
                self.m.setKeyFrame(axis_num=mid, key_time=1, key_position=self._last_position[mid])
            self.m.processInterpolation()
            self.m.waitSIP(0)
            self._last_xyz = [target_xyz[0], target_xyz[1], target_xyz[2]]

    def movc(self, center_xy, target_xy, t_s, v_max=None):
        """圆弧插补 (XY平面, Z不变)

        从当前位置绕 center_xy 画圆弧到 target_xy。
        target_xy == 起点 时画整圆。
        v_max: 最高线速度 (mm/s), 不传则不限制
        """
        sx, sy = self._last_xyz[0], self._last_xyz[1]
        cx, cy = center_xy
        ex, ey = target_xy
        z = self._last_xyz[2]

        r = math.hypot(sx - cx, sy - cy)
        if r < 0.001:
            return

        theta_s = math.atan2(sy - cy, sx - cx)

        # 判断整圆
        full_circle = abs(ex - sx) < 0.001 and abs(ey - sy) < 0.001
        if full_circle:
            theta_e = theta_s + 2 * math.pi
            end_x, end_y = sx, sy
        else:
            theta_e = math.atan2(ey - cy, ex - cx)
            end_x, end_y = ex, ey

        # 取短弧 (整圆不调整)
        delta = theta_e - theta_s
        if not full_circle:
            if delta > math.pi:
                delta -= 2 * math.pi
            elif delta < -math.pi:
                delta += 2 * math.pi

        # 弧长
        arc_len = r * abs(delta)

        # 速度上限限制
        if v_max and arc_len > 0:
            t_s = max(t_s, arc_len / v_max)

        # 步数: 保证每步 ≤ 2mm, 同时满足时间分辨率 (100Hz)
        steps = max(int(t_s * 100), int(arc_len / 2.0), 20)

        self.m._sip_buf_ready_flag = 0
        try:
            for i in range(steps + 1):
                t = i / steps
                s = t * t * (3 - 2 * t)  # smoothstep: 零速起停
                theta = theta_s + delta * s
                px = cx + r * math.cos(theta)
                py = cy + r * math.sin(theta)

                tp0 = px * self.k[0] + self.home_offset[0]
                tp1 = px * self.k[1] + self.home_offset[1]
                tp2 = py * self.k[2] + self.home_offset[2]
                tp3 = z * self.k[3] + self.home_offset[3]

                self._last_position = [tp0, tp1, tp2, tp3]

                tx_buf = bytearray(256)
                struct.pack_into('i', tx_buf, 0, int(tp0))
                struct.pack_into('i', tx_buf, 4, int(tp1))
                struct.pack_into('i', tx_buf, 8, int(tp2))
                struct.pack_into('i', tx_buf, 12, int(tp3))

                ret = self.m._sendPDOMsg(tx_buf)
                if ret > 8:
                    time.sleep(0.01)
        finally:
            self.m._sip_buf_ready_flag = 1
            for mid in range(4):
                self.m.setKeyFrame(axis_num=mid, key_time=0, key_position=self._last_position[mid])
                self.m.setKeyFrame(axis_num=mid, key_time=1, key_position=self._last_position[mid])
            self.m.processInterpolation()
            self.m.waitSIP(0)
            self._last_xyz = [end_x, end_y, z]

    def mov_file(self, file_name, offset):
        """从 .npy 文件逐点放送轨迹"""
        [x, y, z] = np.load(file_name)
        x += offset[0]
        y += offset[1]
        z += offset[2]

        # 检查所有点是否在限位内
        for i in range(len(x)):
            self._check_limit(x[i], y[i], z[i])

        for i in range(len(x)):
            tp0 = x[i] * self.k[0] + self.home_offset[0]
            tp1 = x[i] * self.k[1] + self.home_offset[1]
            tp2 = y[i] * self.k[2] + self.home_offset[2]
            tp3 = z[i] * self.k[3] + self.home_offset[3]

            self._last_position[0] = tp0
            self._last_position[1] = tp1
            self._last_position[2] = tp2
            self._last_position[3] = tp3

            tx_buf = bytearray(256)
            struct.pack_into('i', tx_buf, 0, int(tp0))
            struct.pack_into('i', tx_buf, 4, int(tp1))
            struct.pack_into('i', tx_buf, 8, int(tp2))
            struct.pack_into('i', tx_buf, 12, int(tp3))

            self.m._sip_buf_ready_flag = 0
            ret = self.m._sendPDOMsg(tx_buf)
            if ret > 8:
                time.sleep(0.01)

        self.m._sip_buf_ready_flag = 1
