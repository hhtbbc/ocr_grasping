# realtime_ocr_tracking.py
# -*- coding: utf-8 -*-
import time
import cv2
import numpy as np
from paddleocr import PaddleOCR
import D435_rgb_depth as rs  # 相机模块
import rm_control as rm  # 机械臂控制
import convert as cam_to_base  # 眼在手上：相机系->基座系

# ========= 配置参数 =========
TARGET_LABEL = "ZSY"
INTERVAL = 0.1               # 循环刷新（显示）频率
CONFIDENCE_THRESHOLD = 0.90
OCR_PERIOD = 0.4            # ★ 每 1 秒做一次 OCR/定位/下发

# 机械臂与动作参数（保持简单）
init_joint = [85.87, 66.18, -131.87, 0.74, -24.75, 0.01]
ARM_IP = "192.168.10.18"
ARM_MODEL = rm.RML63_I
MOVE_V = 25          # 速度百分比
MOVE_R = 5           # 交融半径
CONNECT = 0          # 不连接轨迹（避免堆叠）
BLOCK = False        # 非阻塞
MIN_STEP = 0.0015    # 小于 1.5mm 的位移就不下发

# （可选）标签与实际作用点在相机系下的固定偏移，单位：米
XYZ_OFFSET = dict(x=0.0, y=0.0, z=0.0)

# ========= 初始化 =========
ocr = PaddleOCR(use_angle_cls=True, use_gpu=False, lang='en')
realsense = rs.RealSenseProcessor()
arm = rm.RobotArmController(ip_address=ARM_IP, model=ARM_MODEL)
# arm.change_work_frame("World")
# arm.change_tool_frame("grip")
print(f"🎯 正在追踪标签：{TARGET_LABEL}")

def get_target_uv(image, target_label, conf_threshold=CONFIDENCE_THRESHOLD):
    """返回(u, v, annotated)。没命中则u/v为None。"""
    try:
        results = ocr.ocr(image, cls=True)
    except Exception as e:
        print(f"❌ OCR 执行异常: {e}")
        return None, None, image

    if not results or results == [[]]:
        print("⚠️ OCR 未识别到任何文字区域")
        return None, None, image

    annotated = image.copy()
    found = False
    u, v = None, None

    try:
        for line in results:
            if not isinstance(line, list):
                continue
            for item in line:
                if not isinstance(item, list) or len(item) != 2:
                    continue

                box, (text, conf) = item
                if conf is None or conf < conf_threshold:
                    continue

                pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
                hit = (text.strip() == target_label)
                color = (0, 255, 0) if hit else (255, 0, 0)
                cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
                cv2.putText(annotated, text, (int(box[0][0]), int(box[0][1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                if hit:
                    xs = [pt[0] for pt in box]
                    ys = [pt[1] for pt in box]
                    u = int(sum(xs) / len(xs))
                    v = int(sum(ys) / len(ys))
                    cv2.circle(annotated, (u, v), 5, (0, 0, 255), -1)
                    found = True
    except Exception as e:
        print(f"⚠️ 解析 OCR 结果异常: {e}")

    if not found:
        print("⚠️ 目标标签未检测到")

    return u, v, annotated

def main():
    # 机械臂姿态初始化（关节回零到一个安全位）
    arm.movej_cmd(init_joint, v=10, r=0, block=True)

    last_ocr_time = 0.0       # ★ 控制识别/下发频率
    last_annotated = None     # 没到识别时，用上一帧标注图显示

    try:
        while True:
            t0 = time.time()

            # 获取相机图像与深度（实时取帧用于显示）
            try:
                color_intr, depth_intrin, color_img, depth_img, aligned_depth_frame = realsense.get_aligned_images()
            except Exception as e:
                print(f"❌ 获取图像失败: {e}")
                time.sleep(0.2)
                continue

            if color_img is None or aligned_depth_frame is None or depth_intrin is None:
                print("⚠️ 图像/深度/内参为空")
                time.sleep(0.2)
                continue

            now = time.time()
            # ★ 只有到点才做 OCR/定位/下发
            if (now - last_ocr_time) >= OCR_PERIOD:
                last_ocr_time = now

                u, v, img_out = get_target_uv(color_img, TARGET_LABEL)
                last_annotated = img_out.copy()

                if u is not None and v is not None:
                    Z = aligned_depth_frame.get_distance(int(u), int(v))
                    if not (Z and Z > 0):
                        print("⚠️ 深度无效")
                    else:
                        # 相机系 3D
                        try:
                            _, Xc, Yc, Zc = realsense.get_3d_camera_coordinate([u, v], aligned_depth_frame, depth_intrin)
                        except Exception as e:
                            print(f"⚠️ 反投影失败: {e}")
                            Xc = Yc = Zc = None

                        if Xc is not None:
                            # 相机系偏移
                            Xc += XYZ_OFFSET["x"]; Yc += XYZ_OFFSET["y"]; Zc += XYZ_OFFSET["z"]

                            # 读取当前末端姿态
                            tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
                            if tag == 0 and ee_pose is not None and len(ee_pose) == 6:
                                # 相机->末端->基座
                                try:
                                    Xb, Yb, Zb = cam_to_base.convert(Xc, Yc, Zc, *ee_pose)
                                except Exception as e:
                                    print(f"⚠️ convert 失败: {e}")
                                    Xb = Yb = Zb = None

                                if Xb is not None:
                                    # 在图像上显示基座坐标
                                    cv2.putText(last_annotated,
                                                f"Base XYZ: [{Xb:.3f}, {Yb:.3f}, {Zb:.3f}] m",
                                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

                                    # 目标位姿：保持当前姿态，仅移动到目标位置
                                    target = [float(Xb), float(Yb)+0.1, float(Zb),
                                              ee_pose[3], ee_pose[4], ee_pose[5]]

                                    # 小步阈值：过小就不发，避免无意义微动
                                    cur = np.array(ee_pose[:3], dtype=float)
                                    dst = np.array(target[:3], dtype=float)
                                    if np.linalg.norm(dst - cur) >= MIN_STEP:
                                        ret = arm.movel_cmd(tuple(target), v=MOVE_V, r=MOVE_R,
                                                            trajectory_connect=CONNECT, block=BLOCK)
                                        if ret != 0:
                                            print(f"⚠️ MoveL 返回: {ret}")

                                    print(f"✅ 检测到 [{TARGET_LABEL}]，图像坐标中心: ({u}, {v})")
                else:
                    print("⚠️ 未检测到目标标签")

            # 显示（非识别周期也更新窗口）
            to_show = last_annotated if last_annotated is not None else color_img
            cv2.imshow("📷 OCR 实时跟踪（1Hz识别+世界坐标显示）", to_show)
            if cv2.waitKey(1) & 0xFF == 27:
                print("⛔ ESC 退出")
                break

            # 控制刷新频率（窗口刷新）
            elapsed = time.time() - t0
            time.sleep(max(0, INTERVAL - elapsed))

    except KeyboardInterrupt:
        print("🛑 Ctrl+C 中断")

    finally:
        cv2.destroyAllWindows()
        try:
            realsense.stop_pipeline()
        except:
            pass
        try:
            arm.shutdown()
        except:
            pass
        print("✅ 程序已退出")

if __name__ == "__main__":
    main()
