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
CANNY_LOW    = 40
CANNY_HIGH   = 120
APPROX_RATIO = 0.02               # 轮廓多边形逼近精度比例
MIN_AREA     = 800                # 最小矩形面积
MAX_AREA     = 60000              # 最大矩形面积
MIN_RECT_W   = 40                 # 最小矩形宽度
MIN_RECT_H   = 40                 # 最小矩形高度

# ---- 跟踪稳定性参数 ----
EMA_ALPHA = 0.7              # EMA 平滑系数 (0~1, 越大响应越快但越抖)
LOST_FRAMES_MAX = 12           # 连续丢帧N帧后才判定目标丢失并停止电机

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
DIR_Y_REVERSE = True   # Y轴通常需要取反(图像坐标系Y向下, 电机俯仰向上)

# ---- 位置模式控制参数 ----
MOVE_RPM = 120          # move_by 时的电机 RPM (输出端)
DEADBAND_PX = 8         # 偏移 < ±N像素 时不动作


# ======================== 矩形检测 ========================

def find_best_rectangle(frame):
    """
    在 frame(RGB888 numpy数组) 中检测最大矩形.
    返回: (best_pts, best_rect) 或 (None, None)
        best_pts  : 四边形顶点 (N×1×2)
        best_rect : (x, y, w, h)
    """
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
        if fill_ratio < 0.25:
            continue

        if area > best_area:
            best_area = area
            best_pts = approx
            best_rect = (x, y, w, h)

    return best_pts, best_rect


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
        target_locked = False
        lost_frames = 0
        prev_ox = 0.0
        prev_oy = 0.0
        last_cx = 0
        last_cy = 0

        print("[cv_track] 启动, 等待检测目标...")

        # ---- 主循环 ----
        while True:
            os.exitpoint()
            clock.tick()

            # 采集图像
            img = sensor.snapshot()
            frame = img.to_numpy_ref()

            # 检测矩形
            best_pts, best_rect = find_best_rectangle(frame)

            # ---- 闭环控制 (位置模式: move_by) ----
            if best_pts is not None and best_rect is not None:
                # 目标检测到, 清零丢帧计数
                lost_frames = 0
                if not target_locked:
                    target_locked = True
                    prev_ox, prev_oy = 0.0, 0.0   # 首次锁定, 重置 EMA 历史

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

                # 像素偏移 → 角度 (输出端), 限制每帧最大转角防止大偏移时命令叠加过冲
                deg_x = max(-5.0, min(5.0, offset_x * K_PX2DEG_X))
                deg_y = max(-4.0, min(4.0, -offset_y * K_PX2DEG_Y))

                # 死区内不动作
                if abs(offset_x) < DEADBAND_PX and abs(offset_y) < DEADBAND_PX:
                    # 停止正在执行的 move_by, 防止过冲
                    mx.stop()
                    my.stop()
                    print("[TRACK] ✅ 已锁定!  中点:(%d,%d)  偏移:(%+.1f,%+.1f)" %
                          (center_x, center_y, offset_x, offset_y))
                else:
                    # 位置模式: 精确转动到目标角度
                    mx.move_by(deg_x, rpm=MOVE_RPM)
                    my.move_by(deg_y, rpm=MOVE_RPM)

                    print("[TRACK] 中点:(%d,%d)  偏移:(%+.1f,%+.1f)  "
                          "转动: X=%+.2f° Y=%+.2f°" %
                          (center_x, center_y,
                           offset_x, offset_y,
                           deg_x, deg_y))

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
                            "Offset:(%+.0f,%+.0f) Deg:(%+.1f,%+.1f)" % (
                                offset_x, offset_y, deg_x, deg_y),
                            (30, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            else:
                # 当前帧未检测到目标
                lost_frames += 1
                if lost_frames >= LOST_FRAMES_MAX:
                    # 连续丢帧超过阈值 → 真正判定丢失
                    if target_locked:
                        print("[TRACK] ❌ 目标丢失!  最后中点:(%d,%d)  停止电机" %
                              (last_cx, last_cy))
                        target_locked = False
                        prev_ox, prev_oy = 0.0, 0.0
                    mx.stop()
                    my.stop()
                # 短暂遮挡: 保持电机静止, 不中断跟踪

            # 显示 FPS
            fps = clock.fps()
            cv2.putText(frame, "FPS: %.1f" % fps, (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # 状态
            status_text = "LOCKED" if target_locked else "SEARCHING"
            status_color = (0, 255, 0) if target_locked else (0, 0, 255)
            cv2.putText(frame, status_text, (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

            # 显示 (原始640x480分辨率, 不缩放)
            show_img = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB888,
                                   alloc=image.ALLOC_REF, data=frame)
            Display.show_image(show_img)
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
