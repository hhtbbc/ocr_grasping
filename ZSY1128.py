# -*- coding: utf-8 -*-
import time
import cv2
import numpy as np
# from paddleocr import PaddleOCR
import D435_rgb_depth as rs  # 相机模块
import rm_control as rm  # 机械臂控制
import convert as cam_to_base  # 眼在手上：相机系->基座系
import ocr_detect as ocr  # OCR 识别模块


# ========= 配置参数 =========
TARGET_LABEL = "Z"

# ==========机械臂参数配置===============
ARM_IP = "192.168.10.18"
ARM_MOVE_V = 25          # 速度百分比
ARM_MOVE_R = 5           # 交融半径
ARM_CONNECT = 0          # 轨迹连接（便于连续跟随）
ARM_BLOCK = False        # 非阻塞（连续跟随）
ARM_TIMEOUT = 30       # 机械臂动作超时时间（秒）   
GRIP_SEND_EVERY = 100    # 夹爪速度
init_joint = [-90, -60, 90, 0, 90, 0]
pose_init = [0.065, 0.427, 0.310, 3.023, -1.355, 1.594] #-0.0000, 0.1379, 0.4033, 3.141, 1.047, -1.57

#==========================================

# ===========ocr参数配置==================
LANG="en"
USE_GPU=False
OCR_CONF=0.8  # 降低阈值，便于识别
#==========================================

# ===========末端偏移参数===================
GRIPPER_Z_OFFSET = 0.08  # 夹爪在目标上方的高度（米）
GRIPPER_APPROACH_DISTANCE = 0.05  # 接近距离：夹爪定位在目标前方的距离（米）
#========================================

def main():
    # ==========机械臂初始化=============
    arm = rm.RobotArmController(ip_address=ARM_IP)
    arm.change_work_frame("World")
    arm.change_tool_frame("grip")
    arm.init_arm(pose_init, v=ARM_MOVE_V, r=ARM_MOVE_R,  speed_gripper=GRIP_SEND_EVERY, height_lift=None,block=ARM_BLOCK,timeout=ARM_TIMEOUT)
    print("zsy项目机械臂准备完成")
    #==================================

    # ==========相机初始化=============
    realsense = rs.RealSenseProcessor()
    print("zsy项目相机准备完成")
    converter = cam_to_base.CameraToBaseConverter()
    # ==========OCR初始化=============
    ocr_detector = ocr.OcrTargetDetector(lang=LANG, use_gpu=USE_GPU, base_conf_threshold=OCR_CONF)
    print("zsy项目OCR识别模块准备完成")
    #==================================
    cv2.namedWindow("Annotated Image", cv2.WINDOW_NORMAL)
    time.sleep(2)  # 等待机械臂和相机稳定
    while True:
        # 获取RGB图像和深度图像
        _, depth_intrin, color_image, depth_image, aligned_depth_frame = realsense.get_aligned_images()

        # OCR识别
        targets, annotated = ocr_detector.get_target_uv(
            color_image, target_label=TARGET_LABEL, conf_threshold=OCR_CONF
        )
        u,v=targets
        if u is None or v is None:
            print("未检测到目标标签，继续下一帧")
            # ✅ 没检测到也可以把原图/上一帧结果显示出来
            cv2.imshow("Annotated Image", color_image)
        else:
            print(f"检测到目标标签，像素坐标：u={targets[0]}, v={targets[1]}")
            cv2.imshow("Annotated Image", annotated)
            # 计算3D坐标
            _,cam_x,cam_y,cam_z=realsense.get_3d_camera_coordinate(targets, aligned_depth_frame, depth_intrin)
            print(f"相机坐标系下目标3D坐标：X={cam_x:.3f}m, Y={cam_y:.3f}m, Z={cam_z:.3f}m")
            # 坐标系转换：相机系 -> 机械臂基座系
            tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
            if  ee_pose is not None and len(ee_pose) == 6:
                try:
                    base_x,base_y,base_z=converter.cam_point_to_base(cam_x, cam_y, cam_z,ee_pose)
                    print(f"基座坐标系下目标3D坐标：X={base_x:.3f}m, Y={base_y:.3f}m, Z={base_z:.3f}m")
                    # 计算最终位置：目标Z + 上升高度 - 接近距离（直接到达目标前方的位置）
                    base_z_final = base_z + GRIPPER_Z_OFFSET
                    targets_base = (base_x, base_y-0.05, base_z_final, ee_pose[3], ee_pose[4], ee_pose[5])
                except Exception as e:
                    print(f"⚠️ convert 失败: {e}检查机械臂链接和末端姿态")
                    continue
                    
            # 机械臂运动到目标位置
            try:
                arm.movej_p_cmd(
                    pose=targets_base,
                    v=ARM_MOVE_V,
                    r=ARM_MOVE_R,
                    block=ARM_BLOCK,
                )
                print("✅ 机械臂已移动到目标位置，程序结束")
                break  # 运动完成后退出循环
            except Exception as e:
                print(f"⚠️ 机械臂运动失败: {e}")

        # ✅ 每一帧都要 waitKey，让窗口刷新 & 响应事件
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):   # ESC 或 q 退出
            break

    # ✅ 循环结束后再统一销毁窗口
    cv2.destroyAllWindows()




if __name__ == "__main__":
    main()
