# -*- coding: utf-8 -*-
# =====================================================================
#  cv_track.py  —  闭环视觉跟踪：摄像头自动跟随矩形中心
#
#  功能: 检测画面中最大矩形, 通过 PID 速度模式控制双轴云台电机,
#        使矩形中心始终趋向画面中心 (offset_x→0, offset_y→0)
#
#  硬件:
#    - 电机 X (水平/Pan) : 接 ②号座 (UART2), 减速比 6:1
#    - 电机 Y (垂直/Tilt): 接 ③号座 (UART3), 减速比 3.2:1
#    - 摄像头: GC系列, 设置 640×480
#    - LCD: ST7701 800×480 (可改)
#
#  标定:
#    水平 FOV=65°,  垂直 FOV=40°  → K_x=0.10156°/px, K_y=0.08333°/px
#
#  调参指南:
#    1. 先调 DIR_X/Y_REVERSE 使电机方向正确
#    2. 增大 PID_Kp → 响应更快但可能震荡
#    3. 增大 PID_Kd → 抑制震荡
#    4. 增大 PID_Ki → 消除稳态误差 (慎用, 容易积分饱和)
#    5. DEADBAND 设太小 → 微小抖动; 设太大 → 对不准
# =====================================================================

import os
import gc
import sys
import time
import cv2
import image

# 添加 libs 目录到模块搜索路径
sys.path.append('/sdcard/libs')

from media.sensor import *
from media.display import *
from media.media import *
from emm42 import Emm42, open_uart


# ======================== 参数配置 ========================

# 图像分辨率
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480

# LCD 显示
LCD_WIDTH    = 800
LCD_HEIGHT   = 480
DISPLAY_TYPE = Display.ST7701   # 根据实际LCD型号修改

# ---- 视觉检测参数 ----
CANNY_LOW    = 20
CANNY_HIGH   = 120
APPROX_RATIO = 0.02               # 轮廓多边形逼近精度比例
MIN_AREA     = 800                # 最小矩形面积
MAX_AREA     = 60000              # 最大矩形面积
MIN_RECT_W   = 40                 # 最小矩形宽度
MIN_RECT_H   = 40                 # 最小矩形高度

# ---- 跟踪稳定性参数 ----
EMA_ALPHA = 0.7              # EMA 平滑系数 (0~1, 越大响应越快但越抖)
LOST_HOLD_MS = 250           # 短暂漏检时保持最后速度的最长时间，超时才停止电机
LOST_FRAMES_MAX = 60         # 连续丢帧N帧后将状态标为真正丢失并清空跟踪状态

# ---- 标定(已知摄像头视场角) ----
FOV_H = 65.0      # 水平视场角 (度)
FOV_V = 40.0      # 垂直视场角 (度)
K_PX2DEG_X = FOV_H / FRAME_WIDTH    # 0.1015625 °/px
K_PX2DEG_Y = FOV_V / FRAME_HEIGHT   # 0.0833333 °/px

# ---- 电机参数 ----
GEAR_X = 6.0      # X轴(水平)减速比: 电机15齿→输出90齿 → 90/15 = 6.0
GEAR_Y = 3.2      # Y轴(垂直)减速比: 电机10齿→输出32齿 → 32/10 = 3.2

# 电机方向反转(实测后调整, True=取反)
DIR_X_REVERSE = False
DIR_Y_REVERSE = False    # Y轴通常需要取反(图像坐标系Y向下, 电机俯仰向上)

# ---- PID 速度模式控制参数 ----
# 单位：Kp 为 RPM/px，Ki 为 RPM/(px·s)，Kd 为 RPM/(px/s)。
# 先以 P+D 运行；只有存在持续稳态偏差时，才将 Ki 从 0 缓慢增大。
# 本轮只调 Y 轴。Y 调完后将 TRACK_X_ENABLED 改回 True，即可恢复双轴跟踪。
TRACK_X_ENABLED = False
TRACK_Y_ENABLED = True

PID_KP_X = 0.25
PID_KI_X = 0.00
PID_KD_X = 0.015
PID_KP_Y = 0.25
PID_KI_Y = 0.00
PID_KD_Y = 0.015
PID_I_LIMIT = 200.0     # 积分项的误差时间积累上限，防止遮挡/限位时积分饱和
MAX_RPM_X = 60.0        # X 轴输出端最大转速
MAX_RPM_Y = 40.0        # Y 轴输出端最大转速；竖直调参先限速确认方向与稳定性
DEADBAND_PX = 6         # 偏移 < ±N像素 时停止对应轴

# ---- 性能参数 ----
PRINT_EVERY_N = 3       # 每N帧输出一次终端日志 (减少串口开销, 提升帧率)
DETECT_SCALE  = 2       # 检测前缩小倍数 (2=320×240检测, 提升速度)
CONTROL_INTERVAL_MS = 80  # PID 速度命令刷新周期；与帧率解耦，约 12.5 Hz
TUNE_MODE = True          # True: 每次 PID 更新输出完整调参日志；调试完成后改为 False
TUNE_LOG_EVERY_N = 3      # 每 N 次 PID 更新输出一次调参日志；3 约为 4 Hz


# ======================== 矩形检测 ========================

def find_best_rectangle(frame):
    """
    在 frame(RGB888 numpy数组) 中检测最大矩形.
    返回: (best_pts, best_rect) 或 (None, None)
        best_pts  : 四边形顶点 (N×1×2)  坐标已还原到原始 frame 尺寸
        best_rect : (x, y, w, h)         坐标已还原到原始 frame 尺寸
    """
    # 缩小图像以加速检测
    if DETECT_SCALE > 1:
        small_w = FRAME_WIDTH // DETECT_SCALE
        small_h = FRAME_HEIGHT // DETECT_SCALE
        small = cv2.resize(frame, (small_w, small_h))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    best_area = 0
    best_pts = None
    best_rect = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        epsilon = APPROX_RATIO * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        if len(approx) != 4:
            continue

        x, y, w, h = cv2.boundingRect(approx)
        if w <= 0 or h <= 0:
            continue
        if w < MIN_RECT_W or h < MIN_RECT_H:
            continue

        rect_area = w * h
        if rect_area <= 0:
            continue
        fill_ratio = area / rect_area
        if fill_ratio < 0.15:
            continue

        if area > best_area:
            best_area = area
            best_pts = approx
            best_rect = (x, y, w, h)

    # 将检测结果坐标还原到原始 640×480 尺寸
    if best_pts is not None and DETECT_SCALE > 1:
        best_pts = best_pts * DETECT_SCALE
        x, y, w, h = best_rect
        best_rect = (x * DETECT_SCALE, y * DETECT_SCALE,
                     w * DETECT_SCALE, h * DETECT_SCALE)

    return best_pts, best_rect


def clamp(value, lower, upper):
    """将 value 限制在 [lower, upper]。"""
    return max(lower, min(upper, value))


# ======================== 主程序 ========================

def main():
    sensor = None
    mx = None
    my = None

    try:
        os.exitpoint(os.EXITPOINT_ENABLE)

        # ---- 1. 初始化电机 ----
        mx = Emm42(open_uart(2), gear_ratio=GEAR_X,
                   direction_reverse=DIR_X_REVERSE)
        my = Emm42(open_uart(3), gear_ratio=GEAR_Y,
                   direction_reverse=DIR_Y_REVERSE)
        mx.enable()
        my.enable()
        time.sleep_ms(100)
        # 速度模式不依赖启动位置；无需为视觉误差建立绝对位置零点。

        # ---- 2. 初始化摄像头 ----
        # GC2093 传感器原生 1280×960@90fps，set_framesize 降采样到 640×480 输出
        sensor = Sensor(width=1280, height=960, fps=90)
        sensor.reset()
        sensor.set_framesize(width=FRAME_WIDTH, height=FRAME_HEIGHT)
        sensor.set_pixformat(Sensor.RGB888)

        # ---- 3. 初始化 LCD ----
        Display.init(DISPLAY_TYPE, width=LCD_WIDTH, height=LCD_HEIGHT,
                     to_ide=True)
        MediaManager.init()

        sensor.run()
        time.sleep(0.5)

        # ---- 4. 初始化变量 ----
        clock = time.clock()
        frame_count = 0
        target_locked = False
        has_seen_target = False
        lost_frames = 0
        lost_start_ms = None
        prev_ox = 0.0
        prev_oy = 0.0
        last_cx = 0
        last_cy = 0
        # PID 状态。误差使用像素单位，Y 轴在写入前转换为电机正方向。
        pid_prev_x = 0.0
        pid_prev_y = 0.0
        pid_integral_x = 0.0
        pid_integral_y = 0.0
        pid_has_sample = False
        last_control_ms = None
        motor_x_running = False
        motor_y_running = False
        cmd_rpm_x = 0.0
        cmd_rpm_y = 0.0
        pid_p_x = 0.0
        pid_p_y = 0.0
        pid_i_x = 0.0
        pid_i_y = 0.0
        pid_d_x = 0.0
        pid_d_y = 0.0
        rpm_limited_x = False
        rpm_limited_y = False
        tune_update_count = 0

        print("[cv_track] 启动, 等待检测目标...")
        print("[CFG] X=%s Y=%s | KpY=%.3f KiY=%.3f KdY=%.3f "
              "MaxRPM_Y=%.1f Deadband=%d LostHold=%dms" %
              (TRACK_X_ENABLED, TRACK_Y_ENABLED,
               PID_KP_Y, PID_KI_Y, PID_KD_Y,
               MAX_RPM_Y, DEADBAND_PX, LOST_HOLD_MS))

        # ---- 主循环 ----
        while True:
            os.exitpoint()
            clock.tick()
            frame_count += 1

            # 采集图像
            img = sensor.snapshot()
            frame = img.to_numpy_ref()

            # 检测矩形
            best_pts, best_rect = find_best_rectangle(frame)

            # ---- 闭环控制（视觉 PID 外环 + 电机速度模式）----
            if best_pts is not None and best_rect is not None:
                # 短暂漏检后重新出现时保留 EMA/PID 历史，避免滤波与 D 项反复清零。
                # 只有连续丢失达到阈值并将 target_locked 置 False 后，才会重新初始化。
                target_reacquired = not target_locked
                lost_frames = 0
                lost_start_ms = None
                if target_reacquired:
                    target_locked = True
                    has_seen_target = True
                    prev_ox, prev_oy = 0.0, 0.0
                    pid_prev_x, pid_prev_y = 0.0, 0.0
                    pid_integral_x, pid_integral_y = 0.0, 0.0
                    pid_has_sample = False
                    last_control_ms = None
                    cmd_rpm_x, cmd_rpm_y = 0.0, 0.0
                    pid_p_x, pid_p_y = 0.0, 0.0
                    pid_i_x, pid_i_y = 0.0, 0.0
                    pid_d_x, pid_d_y = 0.0, 0.0
                    rpm_limited_x, rpm_limited_y = False, False
                    tune_update_count = 0

                x, y, rw, rh = best_rect
                center_x = x + rw // 2
                center_y = y + rh // 2
                img_cx = FRAME_WIDTH // 2
                img_cy = FRAME_HEIGHT // 2
                raw_ox = center_x - img_cx
                raw_oy = center_y - img_cy

                # 保存最后已知中点, 用于丢失时输出
                last_cx, last_cy = center_x, center_y

                # EMA 帧间平滑, 减少检测抖动
                offset_x = prev_ox * (1.0 - EMA_ALPHA) + raw_ox * EMA_ALPHA
                offset_y = prev_oy * (1.0 - EMA_ALPHA) + raw_oy * EMA_ALPHA
                prev_ox, prev_oy = offset_x, offset_y

                # XY 独立死区判断 (避免 X 锁定误停 Y 或反之)
                # 禁用的轴视为已锁定，既不计算 PID，也不会向该电机发送 speed 命令。
                ox_ok = (not TRACK_X_ENABLED) or abs(offset_x) < DEADBAND_PX
                oy_ok = (not TRACK_Y_ENABLED) or abs(offset_y) < DEADBAND_PX

                # 死区内只在“运动 -> 静止”切换时急停一次，避免每帧重复 UART 通讯。
                if ox_ok:
                    pid_integral_x = 0.0
                    cmd_rpm_x = 0.0
                    pid_p_x, pid_i_x, pid_d_x = 0.0, 0.0, 0.0
                    rpm_limited_x = False
                    if motor_x_running:
                        mx.stop()
                        motor_x_running = False

                if oy_ok:
                    pid_integral_y = 0.0
                    cmd_rpm_y = 0.0
                    pid_p_y, pid_i_y, pid_d_y = 0.0, 0.0, 0.0
                    rpm_limited_y = False
                    if motor_y_running:
                        my.stop()
                        motor_y_running = False

                # 以固定时间周期更新 PID，而非每 N 帧；帧率变化不会改变 PID 参数含义。
                now_ms = time.ticks_ms()
                if last_control_ms is None:
                    dt = CONTROL_INTERVAL_MS / 1000.0
                    control_due = True
                else:
                    elapsed_ms = time.ticks_diff(now_ms, last_control_ms)
                    control_due = elapsed_ms >= CONTROL_INTERVAL_MS
                    dt = max(elapsed_ms, 1) / 1000.0

                if control_due:
                    # X 沿用原有轴向符号；Y 保持图像 Y 向下、电机俯仰向上的转换。
                    err_x = offset_x
                    err_y = -offset_y

                    if not ox_ok:
                        pid_integral_x = clamp(pid_integral_x + err_x * dt,
                                               -PID_I_LIMIT, PID_I_LIMIT)
                        derivative_x = ((err_x - pid_prev_x) / dt
                                        if pid_has_sample else 0.0)
                        pid_p_x = PID_KP_X * err_x
                        pid_i_x = PID_KI_X * pid_integral_x
                        pid_d_x = PID_KD_X * derivative_x
                        raw_rpm_x = pid_p_x + pid_i_x + pid_d_x
                        rpm_limited_x = abs(raw_rpm_x) > MAX_RPM_X
                        cmd_rpm_x = clamp(raw_rpm_x, -MAX_RPM_X, MAX_RPM_X)
                        mx.speed(cmd_rpm_x)
                        motor_x_running = True

                    if not oy_ok:
                        pid_integral_y = clamp(pid_integral_y + err_y * dt,
                                               -PID_I_LIMIT, PID_I_LIMIT)
                        derivative_y = ((err_y - pid_prev_y) / dt
                                        if pid_has_sample else 0.0)
                        pid_p_y = PID_KP_Y * err_y
                        pid_i_y = PID_KI_Y * pid_integral_y
                        pid_d_y = PID_KD_Y * derivative_y
                        raw_rpm_y = pid_p_y + pid_i_y + pid_d_y
                        rpm_limited_y = abs(raw_rpm_y) > MAX_RPM_Y
                        cmd_rpm_y = clamp(raw_rpm_y, -MAX_RPM_Y, MAX_RPM_Y)
                        my.speed(cmd_rpm_y)
                        motor_y_running = True

                    pid_prev_x, pid_prev_y = err_x, err_y
                    pid_has_sample = True
                    last_control_ms = now_ms

                    tune_update_count += 1
                    if TUNE_MODE and tune_update_count % TUNE_LOG_EVERY_N == 0:
                        print("[PID] dt=%.3fs raw=(%+d,%+d) ema=(%+.1f,%+.1f) "
                              "P=(%+.2f,%+.2f) I=(%+.2f,%+.2f) "
                              "D=(%+.2f,%+.2f) rpm=(%+.2f,%+.2f) "
                              "deadband=(%s,%s) limit=(%s,%s)" %
                              (dt, raw_ox, raw_oy, offset_x, offset_y,
                               pid_p_x, pid_p_y, pid_i_x, pid_i_y,
                               pid_d_x, pid_d_y, cmd_rpm_x, cmd_rpm_y,
                               ox_ok, oy_ok, rpm_limited_x, rpm_limited_y))

                # 调参模式由 [PID] 日志统一输出，避免与普通跟踪日志交错。
                if not TUNE_MODE and frame_count % PRINT_EVERY_N == 0:
                    if ox_ok and oy_ok:
                        print("[TRACK] ✅ 已锁定!  中点:(%d,%d)  偏移:(%+.1f,%+.1f)" %
                              (center_x, center_y, offset_x, offset_y))
                    else:
                        print("[TRACK] 中点:(%d,%d)  偏移:(%+.1f,%+.1f)  "
                              "速度: X=%+.1fRPM Y=%+.1fRPM  %s" %
                              (center_x, center_y,
                               offset_x, offset_y,
                               cmd_rpm_x, cmd_rpm_y,
                               "X锁定" if ox_ok else ("Y锁定" if oy_ok else "")))

                # ---- 绘制标注 ----
                cv2.drawContours(frame, [best_pts], -1, (0, 255, 0), 2)

                # 矩形中心点
                cv2.circle(frame, (center_x, center_y), 6, (0, 0, 255), -1)
                # 画面中心点
                cv2.circle(frame, (img_cx, img_cy), 6, (255, 0, 0), -1)
                # 连线
                cv2.line(frame, (img_cx, img_cy),
                         (center_x, center_y), (0, 255, 255), 2)

                cv2.putText(frame, "Center:(%d,%d)" % (center_x, center_y),
                            (max(center_x - 80, 10),
                             max(center_y - 12, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                cv2.putText(frame,
                            "Offset:(%+.0f,%+.0f) RPM:(%+.1f,%+.1f)" % (
                                offset_x, offset_y, cmd_rpm_x, cmd_rpm_y),
                            (30, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            else:
                # 当前帧未检测到目标
                lost_frames += 1
                now_ms = time.ticks_ms()
                if lost_start_ms is None:
                    lost_start_ms = now_ms
                lost_elapsed_ms = time.ticks_diff(now_ms, lost_start_ms)

                # 短暂漏检按最后一条 speed 命令惯性跟随；超时后只停止一次。
                if lost_elapsed_ms >= LOST_HOLD_MS:
                    if motor_x_running:
                        mx.stop()
                        motor_x_running = False
                    if motor_y_running:
                        my.stop()
                        motor_y_running = False
                    cmd_rpm_x, cmd_rpm_y = 0.0, 0.0
                if lost_frames >= LOST_FRAMES_MAX:
                    # 连续丢帧超过阈值 → 将状态切换为真正丢失
                    if target_locked:
                        print("[TRACK] ❌ 目标丢失!  最后中点:(%d,%d)" %
                              (last_cx, last_cy))
                        target_locked = False
                        prev_ox, prev_oy = 0.0, 0.0
                        pid_prev_x, pid_prev_y = 0.0, 0.0
                        pid_integral_x, pid_integral_y = 0.0, 0.0
                        pid_has_sample = False
                        last_control_ms = None
                        pid_p_x, pid_p_y = 0.0, 0.0
                        pid_i_x, pid_i_y = 0.0, 0.0
                        pid_d_x, pid_d_y = 0.0, 0.0
                        rpm_limited_x, rpm_limited_y = False, False
                        tune_update_count = 0

            # 显示 FPS
            fps = clock.fps()
            cv2.putText(frame, "FPS: %.1f" % fps, (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # 状态：LOCKED 表示当前帧已经落入双轴死区，不再只表示“曾检测到目标”。
            if best_pts is not None and best_rect is not None:
                status_text = "LOCKED" if ox_ok and oy_ok else "TRACKING"
                status_color = (0, 255, 0) if status_text == "LOCKED" else (0, 255, 255)
            elif lost_frames > 0 and has_seen_target:
                if time.ticks_diff(time.ticks_ms(), lost_start_ms) < LOST_HOLD_MS:
                    status_text = "COAST"
                    status_color = (0, 165, 255)
                else:
                    status_text = "LOST"
                    status_color = (0, 0, 255)
            else:
                status_text = "SEARCHING"
                status_color = (0, 0, 255)
            cv2.putText(frame, status_text, (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

            # 显示到 IDE 虚拟屏 (to_ide=True), LCD 物理屏不刷新
            show_img = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB888,
                                   alloc=image.ALLOC_REF, data=frame)
            Display.show_image(show_img)
            if frame_count % 10 == 0:
                gc.collect()

    except KeyboardInterrupt:
        print("[cv_track] 用户停止")
    except BaseException as e:
        print("[cv_track] 异常:", e)
    finally:
        # ---- 清理 ----
        print("[cv_track] 清理资源...")
        if mx is not None:
            try:
                mx.stop()
                mx.disable()
            except:
                pass
        if my is not None:
            try:
                my.stop()
                my.disable()
            except:
                pass
        if isinstance(sensor, Sensor):
            sensor.stop()
        Display.deinit()
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        time.sleep_ms(100)
        MediaManager.deinit()
        print("[cv_track] 退出完成")


if __name__ == "__main__":
    main()
