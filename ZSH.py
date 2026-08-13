# realtime_ocr_tracking.py
# -*- coding: utf-8 -*-
import time
import cv2
import numpy as np
from paddleocr import PaddleOCR
import D435_rgb_depth as rs  # 相机模块
import rm_control as rm  # 机械臂控制
import convert as cam_to_base  # 眼在手上：相机系->基座系

locked_target = None
LOCK_DIST = 0.10  # 小于 30cm 就锁定

# ========= 配置参数 =========
TARGET_LABEL = "ZSY"
INTERVAL = 0.5  # 每0.1秒更新一次（10Hz刷新率）
CONFIDENCE_THRESHOLD = 0.90

# 机械臂与动作参数（保持简单）
init_joint = [-90, -60, 90, 0, 90, 0]
pos_init = [-0.0000, 0.1379, 0.4033, 3.141, 1.047, -1.57]
ARM_IP = "192.168.10.18"
MOVE_V = 25          # 速度百分比
MOVE_R = 5           # 交融半径
CONNECT = 0          # 轨迹连接（便于连续跟随）
BLOCK = False        # 非阻塞（连续跟随）
SEND_EVERY = 0.20    # 最快每 0.2s 下发一次
MIN_STEP = 0.0015    # 小于 1.5mm 的位移就不下发

# （可选）标签与实际作用点在相机系下的固定偏移，单位：米
XYZ_OFFSET = dict(x=0.0, y=0.0, z=0.0)

# ========= 初始化 =========
ocr = PaddleOCR(use_angle_cls=True, use_gpu=False, lang='en')
realsense = rs.RealSenseProcessor()
arm = rm.RobotArmController(ip_address=ARM_IP)
arm.change_work_frame("World")
arm.change_tool_frame("grip")
print(f"🎯 正在追踪标签：{TARGET_LABEL}")

_last_send = 0.0  # 下发节流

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

                # 绘制识别框
                pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
                hit = (text.strip() == target_label)
                color = (0, 255, 0) if hit else (255, 0, 0)
                cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)
                cv2.putText(annotated, text, (int(box[0][0]), int(box[0][1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # 若为目标标签，计算中心坐标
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
    global _last_send
    arm.movej_cmd(init_joint, v=10, r=0, block=True)
    arm.control_gripper("open", block=True)  # 打开夹爪
    first_target = None   # 第一次识别锁定的目标位置
    final_target = None   # 二次识别锁定的最终目标位置
    stage = 0             # 阶段控制：0=等待第一次识别，1=去前方30cm，2=二次识别&抓取

    try:
        while True:
            t0 = time.time()

            # 获取相机图像与深度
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

            # OCR 检测与绘图
            u, v, img_out = get_target_uv(color_img, TARGET_LABEL)

            if stage == 0:  # 第一次识别阶段
                print("🔍 等待第一次识别目标...")
                if u is not None and v is not None:
                    Z = aligned_depth_frame.get_distance(int(u), int(v))
                    if Z and Z > 0:
                        try:
                            _, Xc, Yc, Zc = realsense.get_3d_camera_coordinate([u, v], aligned_depth_frame, depth_intrin)
                        except Exception as e:
                            print(f"⚠️ 反投影失败: {e}")
                            Xc = Yc = Zc = None

                        if Xc is not None:
                            print(f"📍 识别到目标标签 at 相机系坐标: X={Xc:.3f}, Y={Yc:.3f}, Z={Zc:.3f}")
                            Xc += XYZ_OFFSET["x"]; Yc += XYZ_OFFSET["y"]; Zc += XYZ_OFFSET["z"]
                            tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
                            if  ee_pose is not None and len(ee_pose) == 6:
                                try:
                                    Xb, Yb, Zb = cam_to_base.convert(Xc, Yc, Zc, *ee_pose)
                                except Exception as e:
                                    print(f"⚠️ convert 失败: {e}")
                                    Xb = Yb = Zb = None

                                if Xb is not None:
                                    # 第一次识别到的位置
                                    first_target = [float(Xb), float(Yb), float(Zb),
                                                    ee_pose[3], ee_pose[4], ee_pose[5]]
                                    print(f"✅ 第一次识别锁定: {first_target[:3]}")

                                    # 计算前方30cm点（以Z方向为前方）
                                    approach_target = [first_target[0], first_target[1]-0.3, first_target[2] ,
                                                       first_target[3], first_target[4], first_target[5]]
                                    print(f"➡️ 机械臂移动到目标前方30cm: {approach_target[:3]}")
                                    arm.movel_cmd(tuple(approach_target), v=MOVE_V, r=MOVE_R,trajectory_connect=0, block=True)

                                    # 进入二次识别阶段
                                    stage = 1

            elif stage == 1:  # 已在前方30cm，进行二次识别
                if u is not None and v is not None:
                    Z = aligned_depth_frame.get_distance(int(u), int(v))
                    if Z and Z > 0:
                        try:
                            _, Xc, Yc, Zc = realsense.get_3d_camera_coordinate([u, v], aligned_depth_frame, depth_intrin)
                        except Exception as e:
                            print(f"⚠️ 反投影失败: {e}")
                            Xc = Yc = Zc = None

                        if Xc is not None:
                            Xc += XYZ_OFFSET["x"]; Yc += XYZ_OFFSET["y"]; Zc += XYZ_OFFSET["z"]
                            tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
                            if ee_pose is not None and len(ee_pose) == 6:
                                try:
                                    Xb, Yb, Zb = cam_to_base.convert(Xc, Yc, Zc, *ee_pose)
                                except Exception as e:
                                    print(f"⚠️ convert 失败: {e}")
                                    Xb = Yb = Zb = None

                                if Xb is not None:
                                    final_target = [float(Xb), float(Yb)-0.2, float(Zb),
                                                    ee_pose[3], ee_pose[4], ee_pose[5]]
                                    print(f"✅ 二次识别锁定最终目标: {final_target[:3]}")

                                    # 执行最终抓取
                                    arm.movel_cmd(tuple(final_target), v=MOVE_V, r=MOVE_R,trajectory_connect=0, block=True)
                                    print("🤖 已移动到最终目标点")
                                    stage = 2  # 任务完成
            elif stage == 2:  # 已在前方30cm，进行二次识别
                if u is not None and v is not None:
                    Z = aligned_depth_frame.get_distance(int(u), int(v))
                    if Z and Z > 0:
                        try:
                            _, Xc, Yc, Zc = realsense.get_3d_camera_coordinate([u, v], aligned_depth_frame, depth_intrin)
                        except Exception as e:
                            print(f"⚠️ 反投影失败: {e}")
                            Xc = Yc = Zc = None

                        if Xc is not None:
                            Xc += XYZ_OFFSET["x"]; Yc += XYZ_OFFSET["y"]; Zc += XYZ_OFFSET["z"]
                            tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
                            if ee_pose is not None and len(ee_pose) == 6:
                                try:
                                    Xb, Yb, Zb = cam_to_base.convert(Xc, Yc, Zc, *ee_pose)
                                except Exception as e:
                                    print(f"⚠️ convert 失败: {e}")
                                    Xb = Yb = Zb = None

                                if Xb is not None:
                                    final_target = [float(Xb), float(Yb)-0.15, float(Zb),
                                                    ee_pose[3], ee_pose[4], ee_pose[5]]
                                    print(f"✅ 二次识别锁定最终目标: {final_target[:3]}")

                                    # 执行最终抓取
                                    arm.movel_cmd(tuple(final_target), v=MOVE_V, r=MOVE_R,trajectory_connect=0, block=True)
                                    print("🤖 已移动到最终目标点")
                                    stage = 3  # 任务完成
            elif stage == 3:  # 已在前方30cm，进行二次识别
                if u is not None and v is not None:
                    Z = aligned_depth_frame.get_distance(int(u), int(v))
                    if Z and Z > 0:
                        try:
                            _, Xc, Yc, Zc = realsense.get_3d_camera_coordinate([u, v], aligned_depth_frame, depth_intrin)
                        except Exception as e:
                            print(f"⚠️ 反投影失败: {e}")
                            Xc = Yc = Zc = None

                        if Xc is not None:
                            Xc += XYZ_OFFSET["x"]; Yc += XYZ_OFFSET["y"]; Zc += XYZ_OFFSET["z"]
                            tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
                            if  ee_pose is not None and len(ee_pose) == 6:
                                try:
                                    Xb, Yb, Zb = cam_to_base.convert(Xc, Yc, Zc, *ee_pose)
                                except Exception as e:
                                    print(f"⚠️ convert 失败: {e}")
                                    Xb = Yb = Zb = None

                                if Xb is not None:
                                    final_target = [float(Xb), float(Yb)+0.02, float(Zb)-0.015,
                                                    ee_pose[3], ee_pose[4], ee_pose[5]]
                                    print(f"✅ 三次识别锁定最终目标: {final_target[:3]}")

                                    # 执行最终抓取
                                    arm.movel_cmd(tuple(final_target), v=MOVE_V, r=MOVE_R,trajectory_connect=0, block=True)
                                    print("🤖 已移动到最终目标点")
                                    time.sleep(5.0)  # 每2秒打印一次
                                    arm.control_gripper("close",force=800, block=True)  # 关闭夹爪
                                    final_target = [float(Xb), float(Yb), float(Zb)+0.05,
                                                    ee_pose[3], ee_pose[4], ee_pose[5]]
                                    

                                    
                                    arm.movel_cmd(tuple(final_target), v=MOVE_V, r=MOVE_R,trajectory_connect=0, block=True)
                                    print("🤖 已提起目标物")
                                    final_target = [float(Xb), float(Yb)-0.3, float(Zb),
                                                    ee_pose[3], ee_pose[4], ee_pose[5]]
                                    print(f"✅ 回收: {final_target[:3]}")

                                    # 执行最终抓取
                                    arm.movel_cmd(tuple(final_target), v=MOVE_V, r=MOVE_R,trajectory_connect=0, block=True)
                                    stage = 4  # 任务完成
            else:
                print("🎯 抓取流程已完成，机械臂停留在目标点")
                arm.movej_cmd(init_joint, v=10, r=0, block=True)
                stage = 0  # 重置为初始状态，准备下一次抓取

            # 显示图像
            cv2.imshow("📷 OCR 实时跟踪", img_out)
            if cv2.waitKey(1) & 0xFF == 27:
                print("⛔ ESC 退出")
                break

            # 控制刷新频率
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
