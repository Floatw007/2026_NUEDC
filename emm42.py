# -*- coding: utf-8 -*-
# =====================================================================
#  emm42.py  —  张大头 Emm42_V5.0 闭环电机 控制库 (庐山派 K230 / CanMV)
#  通讯: 串口直连(TTL), 自由协议, 校验字节固定 0x6B
#
#  用法:
#     from emm42 import Emm42, open_uart, sync_trigger
#     mx = Emm42(open_uart(2), gear_ratio=6.0)  # 电机x(水平) 接 ②号座, 15→90齿 减速比6:1
#     my = Emm42(open_uart(3), gear_ratio=3.2)  # 电机y(垂直) 接 ③号座, 10→32齿 减速比16:5
#     mx.enable()
#     mx.move_by(90)                # 输出端相对转 +90° (电机实际转 90°×6=540°)
#     mx.wait_reached()
#     print(mx.read_angle())        # 读输出端当前角度 (电机角度÷齿轮比)
# =====================================================================

import time, utime
from machine import UART, FPIOA

# 方向常量
CW  = 0x00     # 顺时针(正), 实际转向取决于接线
CCW = 0x01     # 逆时针(负)

# 回零模式
HOME_NEAREST = 0x00   # 单圈就近
HOME_DIR     = 0x01   # 单圈方向
HOME_COLLIDE = 0x02   # 多圈无限位碰撞
HOME_LIMIT   = 0x03   # 多圈有限位开关

# 两个接线端子(GH1.25带锁座)的串口/引脚映射
#   port 2 -> ②号座 (UART2): T=GPIO11(发), R=GPIO12(收)
#   port 3 -> ③号座 (UART3): T=GPIO50(发), R=GPIO51(收)
_UART_MAP = {
    2: (UART.UART2, 11, 12, FPIOA.UART2_TXD, FPIOA.UART2_RXD),
    3: (UART.UART3, 50, 51, FPIOA.UART3_TXD, FPIOA.UART3_RXD),
}


def open_uart(port, baudrate=115200):
    """按端子号打开串口。port=2 -> ②号座, port=3 -> ③号座。"""
    if port not in _UART_MAP:
        raise ValueError("port 只支持 2 或 3")
    uid, tx, rx, txf, rxf = _UART_MAP[port]
    fpioa = FPIOA()
    fpioa.set_function(tx, txf)
    fpioa.set_function(rx, rxf)
    return UART(uid, baudrate=baudrate, bits=UART.EIGHTBITS,
                parity=UART.PARITY_NONE, stop=UART.STOPBITS_ONE)


def sync_trigger(*uarts):
    """多机同步触发: 对每个串口广播一次触发命令。
       配合各电机命令里的 sync=True 使用。"""
    for u in uarts:
        u.write(bytes([0x00, 0xFF, 0x66, 0x6B]))


def to_hex(b):
    """把 bytes 转成好看的16进制字符串, 调试用。"""
    return ' '.join('{:02X}'.format(x) for x in b) if b else str(b)


class Emm42:
    """一个实例 = 一个电机 (绑定一个串口 + 一个地址)。
       
       参数:
         uart           : 串口对象 (由 open_uart() 返回)
         addr           : 电机通讯地址 (默认 1)
         steps_per_rev  : 每圈脉冲数, 1.8°电机16细分=3200, 0.9°电机16细分=6400
         gear_ratio     : 齿轮减速比 = 从动齿轮齿数 / 主动齿轮齿数
                          例如: 电机15齿→输出90齿, gear_ratio = 90/15 = 6.0
                          表示电机转6圈, 输出端转1圈
                          外部所有角度操作均以输出端为准, 内部自动换算。
         direction_reverse: 反向电机方向 (默认 False)
    """

    def __init__(self, uart, addr=1, steps_per_rev=3200,
                 gear_ratio=1.0, direction_reverse=False):
        # steps_per_rev: 每圈脉冲数
        self.uart = uart
        self.addr = addr
        self.ppr = steps_per_rev
        # gear_ratio: 电机角度 ÷ 输出角度 (>=1 为减速, <1 为增速)
        self.gear_ratio = float(gear_ratio)
        self.reverse = direction_reverse

    # ---------- 底层收发 ----------
    def _send(self, payload, expect=4, timeout_ms=200):
        self.uart.write(bytes(payload + [0x6B]))     # 自动补校验字节
        buf = b''
        last = utime.ticks_ms()
        while utime.ticks_diff(utime.ticks_ms(), last) < timeout_ms:
            if self.uart.any():
                chunk = self.uart.read()
                if chunk:
                    buf += chunk
                    last = utime.ticks_ms()
                    if expect and len(buf) >= expect:
                        break
        return buf

    @staticmethod
    def _ok(resp):
        return len(resp) >= 3 and resp[2] == 0x02

    @staticmethod
    def _u16(v):
        v = int(v)
        return [(v >> 8) & 0xFF, v & 0xFF]

    @staticmethod
    def _u32(v):
        v = int(v)
        return [(v >> 24) & 0xFF, (v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF]

    def _motor_angle(self, output_angle):
        """将输出端角度转换为电机端角度 (考虑齿轮比和方向)。"""
        ang = output_angle * self.gear_ratio
        if self.reverse:
            ang = -ang
        return ang

    def _output_angle(self, motor_angle):
        """将电机端角度转换为输出端角度 (考虑齿轮比和方向)。"""
        if self.reverse:
            motor_angle = -motor_angle
        return motor_angle / self.gear_ratio

    def _deg2pulse(self, angle):
        """将角度(电机端)转换为脉冲数。"""
        return int(round(abs(angle) / 360.0 * self.ppr))

    # ---------- 使能 ----------
    def enable(self, on=True, sync=False):
        """使能(锁轴)。on=False 松轴。"""
        return self._ok(self._send(
            [self.addr, 0xF3, 0xAB, 0x01 if on else 0x00, 0x01 if sync else 0x00]))

    def disable(self):
        return self.enable(False)

    # ---------- 速度模式 ----------
    def speed(self, rpm, acc=10, sync=False):
        """匀速旋转。rpm 以输出端 RPM 为准 (正=CW 负=CCW); acc 0-255档。"""
        motor_rpm = rpm * self.gear_ratio
        if self.reverse:
            motor_rpm = -motor_rpm
        direction = CW if motor_rpm >= 0 else CCW
        return self._ok(self._send(
            [self.addr, 0xF6, direction] + self._u16(abs(motor_rpm)) +
            [acc, 0x01 if sync else 0x00]))

    # ---------- 位置模式 ----------
    def move_by(self, angle, rpm=300, acc=10, sync=False):
        """输出端相对旋转 angle 度 (正=CW 负=CCW)。
           内部自动换算为电机端角度 (×齿轮比)。"""
        return self._pos(angle, rpm, acc, absolute=False, sync=sync)

    def move_to(self, angle, rpm=300, acc=10, sync=False):
        """输出端绝对转到 angle 度 (相对零点, 需先 home 或 clear_position)。
           内部自动换算为电机端角度 (×齿轮比)。"""
        return self._pos(angle, rpm, acc, absolute=True, sync=sync)

    def _pos(self, angle, rpm, acc, absolute, sync):
        motor_angle = self._motor_angle(angle)
        direction = CW if motor_angle >= 0 else CCW
        pulses = self._deg2pulse(motor_angle)
        return self._ok(self._send(
            [self.addr, 0xFD, direction] + self._u16(rpm) + [acc] +
            self._u32(pulses) +
            [0x01 if absolute else 0x00, 0x01 if sync else 0x00]))

    def stop(self, sync=False):
        """立即停止(急停)。"""
        return self._ok(self._send(
            [self.addr, 0xFE, 0x98, 0x01 if sync else 0x00]))

    # ---------- 回零 / 零点 ----------
    def set_zero(self, store=True):
        """把当前位置设为单圈回零的零点。"""
        return self._ok(self._send(
            [self.addr, 0x93, 0x88, 0x01 if store else 0x00]))

    def home(self, mode=HOME_NEAREST, sync=False):
        """触发回零。mode 见 HOME_* 常量。"""
        return self._ok(self._send(
            [self.addr, 0x9A, mode, 0x01 if sync else 0x00]))

    def clear_position(self):
        """位置/误差清零, 作为新零点。"""
        return self._ok(self._send([self.addr, 0x0A, 0x6D]))

    # ---------- 维护 ----------
    def calibrate(self):
        """触发编码器校准(空载, 会正反各转一圈)。闭环首次使用做一次。"""
        return self._ok(self._send([self.addr, 0x06, 0x45]))

    def release_protection(self):
        """解除堵转保护。"""
        return self._ok(self._send([self.addr, 0x0E, 0x52]))

    # ---------- 读取 ----------
    def read_angle(self):
        """读取输出端实时角度 (已换算齿轮比); 失败返回 None。"""
        resp = self._send([self.addr, 0x36], expect=8)
        if len(resp) < 7 or resp[1] != 0x36:
            return None
        raw = (resp[3] << 24) | (resp[4] << 16) | (resp[5] << 8) | resp[6]
        motor_ang = raw * 360.0 / 65536.0
        motor_ang = -motor_ang if resp[2] else motor_ang
        return self._output_angle(motor_ang)

    def read_speed(self):
        """读取输出端实时转速 (已换算齿轮比), 返回 RPM; 失败返回 None。"""
        resp = self._send([self.addr, 0x35], expect=6)
        if len(resp) < 5 or resp[1] != 0x35:
            return None
        motor_rpm = (resp[3] << 8) | resp[4]
        motor_rpm = -motor_rpm if resp[2] else motor_rpm
        return motor_rpm / self.gear_ratio

    def read_status(self):
        """读电机状态标志, 返回 dict; 失败返回 None。"""
        resp = self._send([self.addr, 0x3A], expect=4)
        if len(resp) < 3 or resp[1] != 0x3A:
            return None
        f = resp[2]
        return {
            'enabled':   bool(f & 0x01),
            'reached':   bool(f & 0x02),
            'stalled':   bool(f & 0x04),
            'protected': bool(f & 0x08),
        }

    def is_reached(self):
        st = self.read_status()
        return bool(st and st['reached'])

    def wait_reached(self, timeout_ms=8000):
        """阻塞等待电机到位, 返回 True/False。"""
        time.sleep_ms(100)            # 等运动启动, 避免读到上次的到位标志
        deadline = utime.ticks_add(utime.ticks_ms(), timeout_ms)
        while utime.ticks_diff(deadline, utime.ticks_ms()) > 0:
            if self.is_reached():
                return True
            time.sleep_ms(20)
        return False


# ==================== 使用示例 ====================
if __name__ == '__main__':

    # 电机x (水平方向): 接 ②号座, 15齿→90齿 减速比 90/15 = 6.0
    mx = Emm42(open_uart(2), gear_ratio=6.0)
    # 电机y (垂直方向): 接 ③号座, 10齿→32齿 减速比 32/10 = 3.2 (16:5)
    my = Emm42(open_uart(3), gear_ratio=3.2)

    # 使能
    mx.enable()
    my.enable()
    time.sleep_ms(200)

    # 读当前输出端角度
    print("MX:", mx.read_angle(), " MY:", my.read_angle())

    # 依次各转 90°(输出端), 各 4 次 = 各 360°
    for step in range(1, 5):
        mx.move_by(90); mx.wait_reached()
        my.move_by(90); my.wait_reached()
        print("第{}步: MX={}°  MY={}°".format(step, step * 90, step * 90))

    # ---- 双轴同步示例 (近似同时启动) ----
    # mx.move_by(90, sync=True)        # 缓存不动
    # my.move_by(45, sync=True)        # 缓存不动
    # sync_trigger(mx.uart, my.uart)   # 两轴一起启动

    print("done")
