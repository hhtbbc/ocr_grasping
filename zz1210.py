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
TARGET_LABEL = "夫山"

# ==========机械臂参数配置===============
ARM_IP = "192.168.10.18"
ARM_MOVE_V = 25          # 关节运动速度百分比
ARM_MOVE_L_V = 20        #直线运动速度（抓取时要慢）
ARM_MOVE_R = 5           # 交融半径
ARM_CONNECT = 0          # 轨迹连接
ARM_BLOCK = True         # 建议设为阻塞，确保动作做完再进行下一步
ARM_TIMEOUT = 30         
GRIP_SEND_EVERY = 100    
init_joint = [-90, -60, 90, 0, 90, 0]
pose_init = [0.065, 0.427, 0.310, 3.023, -1.355, 1.594] 
pose_1 = [0.358, -0.024, 0.325, -3.008, -1.43, -0.238]

#==========================================

# ===========ocr参数配置==================
LANG="ch"
USE_GPU=False
OCR_CONF=0.95  # 提高阈值，确保识别准确

# OCR识别中心点偏移校正（像素）- 用于修正识别框偏差
OCR_PIXEL_OFFSET_X = 0  # 负值向左偏移，正值向右（根据实际情况调整）
OCR_PIXEL_OFFSET_Y = 0    # 负值向上偏移，正值向下
#==========================================

# ===========抓取策略参数===================
# 1. 预备点偏移：在相机Z轴方向（即看向物体的方向）后退多少米
# 如果 cam_z 是物体距离，cam_z - 0.12 就是物体前方 12cm 处
PRE_GRASP_DIST = 0.12  

# 2. 抓取点微调：根据夹爪长度和物体实际位置微调
# 如果你的转换矩阵是到法兰的，这里需要加上夹爪长度
# 如果转换矩阵直接到夹爪指尖，这里设为 0 或者很小的值(如 0.01 稍微深抓一点)
GRASP_DEPTH_OFFSET = 0.0  

# 3. 抓取后抬升高度（米）
LIFT_HEIGHT = 0.15 
#========================================

def main():
    # ==========机械臂初始化=============
    arm = rm.RobotArmController(ip_address=ARM_IP)
    arm.change_work_frame("World")
    arm.change_tool_frame("grip") # 确保这是夹爪尖端的工具坐标系

    # ==========相机初始化=============
    realsense = rs.RealSenseProcessor()
    print("郑州项目相机准备完成")
    converter = cam_to_base.CameraToBaseConverter()
    
    # 初始化：回到初始位置，并张开夹爪
    arm.init_arm(pose_init, v=ARM_MOVE_V, r=ARM_MOVE_R, speed_gripper=GRIP_SEND_EVERY, height_lift=None, block=ARM_BLOCK, timeout=ARM_TIMEOUT)
    arm.control_gripper("open") # 确保夹爪先张开
    print("郑州项目机械臂准备完成，夹爪已张开")
    #==================================

    # # ==========相机初始化=============
    # realsense = rs.RealSenseProcessor()
    # print("郑州项目相机准备完成")
    # converter = cam_to_base.CameraToBaseConverter()
    # ==========OCR初始化=============
    ocr_detector = ocr.OcrTargetDetector(lang=LANG, use_gpu=USE_GPU, base_conf_threshold=OCR_CONF)
    print("郑州项目OCR识别模块准备完成")
    #==================================
    
    cv2.namedWindow("Annotated Image", cv2.WINDOW_NORMAL)
    time.sleep(1.5)  # 等待机械臂和相机稳定
    
    try:
        while True:
            # 1. 获取图像
            _, depth_intrin, color_image, depth_image, aligned_depth_frame = realsense.get_aligned_images()

            # 2. OCR识别
            targets, annotated = ocr_detector.get_target_uv(
                color_image, target_label=TARGET_LABEL, conf_threshold=OCR_CONF
            )
            u, v = targets
            
            if u is None or v is None:
                print("未检测到目标标签，继续下一帧")
                cv2.imshow("Annotated Image", color_image)
            else:
                print(f"检测到目标，原始像素坐标：u={u}, v={v}")
                
                # 应用偏移校正
                u_corrected = u + OCR_PIXEL_OFFSET_X
                v_corrected = v + OCR_PIXEL_OFFSET_Y
                print(f"校正后像素坐标：u={u_corrected}, v={v_corrected} (偏移: Δu={OCR_PIXEL_OFFSET_X}, Δv={OCR_PIXEL_OFFSET_Y})")
                
                # 在图像上显示原始点和校正点
                annotated_corrected = annotated.copy()
                cv2.circle(annotated_corrected, (u, v), 8, (0, 0, 255), 2)  # 红色：原始中心
                cv2.circle(annotated_corrected, (u_corrected, v_corrected), 8, (0, 255, 0), -1)  # 绿色：校正中心
                cv2.line(annotated_corrected, (u, v), (u_corrected, v_corrected), (255, 255, 0), 2)  # 连线
                cv2.imshow("Annotated Image", annotated_corrected)
                cv2.waitKey(1) # 刷新窗口

                t_start = time.time()
                # 3. 获取相机坐标系下的 3D 坐标（使用校正后的坐标）
                corrected_targets = (u_corrected, v_corrected)
                _, cam_x, cam_y, cam_z = realsense.get_3d_camera_coordinate(corrected_targets, aligned_depth_frame, depth_intrin)
                print(f"相机系坐标：X={cam_x:.3f}, Y={cam_y:.3f}, Z={cam_z:.3f}")
                t_3d_done = time.time()

                print(f"【耗时】像素->3D坐标: {(t_3d_done - t_start)*1000:.2f} ms")
                
                # 4. 获取机械臂当前状态 (用于坐标转换)
                tag, joint, ee_pose, arm_err, sys_err = arm.get_current_arm_state()
                
                if ee_pose is not None and len(ee_pose) == 6:
                    try:
                        # ==================== 核心逻辑修改区域 ====================
                        
                        # 步骤 A: 计算【预备点】 (Pre-Grasp)
                        # 逻辑：保持 X, Y 不变，Z 轴减去偏移量 (即在相机看来，物体前面一点的位置)
                        # 这样机械臂会先移动到物体前方，而不是直接撞上去
                        cam_z_pre = cam_z - PRE_GRASP_DIST
                        if cam_z_pre < 0.1: 
                            print("⚠️ 距离太近，无法生成预备点，跳过")
                            continue

                        # 转换预备点到基座系
                        base_pre_x, base_pre_y, base_pre_z = converter.cam_point_to_base(cam_x, cam_y, cam_z_pre, ee_pose)
                        
                        # 步骤 B: 计算【抓取点】 (Grasp Pose)
                        # 逻辑：这是物体的实际位置（或者稍微加一点深度偏移以便抓紧）
                        cam_z_grasp = cam_z + GRASP_DEPTH_OFFSET 
                        base_grasp_x, base_grasp_y, base_grasp_z = converter.cam_point_to_base(cam_x, cam_y, cam_z_grasp, ee_pose)

                        # 保持当前的姿态 (Rx, Ry, Rz) 不变，只改变位置
                        # 注意：如果需要特定抓取角度（比如垂直向下），这里需要强制赋值 rx,ry,rz
                        curr_rx, curr_ry, curr_rz = ee_pose[3], ee_pose[4], ee_pose[5]

                        target_pre_pose = [base_pre_x, base_pre_y, base_pre_z, curr_rx, curr_ry, curr_rz]
                        target_grasp_pose = [base_grasp_x, base_grasp_y+0.03, base_grasp_z+0.05, curr_rx, curr_ry, curr_rz]#x0.014

                        print(f"预备点基座坐标: {target_pre_pose[:3]}")
                        print(f"抓取点基座坐标: {target_grasp_pose[:3]}")

                        # ==================== 开始执行动作序列 ====================
                        
                        # 动作 1: MoveJ 快速到达预备点 (此时离物体还有一段距离，不会撞)
                        print(">>> 1. 移动到预备点...")
                        ret = arm.movej_p_cmd(target_pre_pose, v=ARM_MOVE_V, r=0, block=True)
                        if ret != 0: raise Exception("MoveJ 失败")
                        time.sleep(0.5)

                        # 动作 2: MoveL 直线插补慢速接近物体 (解决撞桌子问题关键)
                        print(">>> 2. 直线接近目标...")
                        ret = arm.movel_cmd(target_grasp_pose, v=ARM_MOVE_L_V, block=True)
                        if ret != 0: raise Exception("MoveL 接近失败")
                        
                        # 动作 3: 闭合夹爪
                        print(">>> 3. 执行抓取...")
                        arm.control_gripper("close", force=500) # 根据实际情况调整力度
                        time.sleep(1) # 等待夹紧

                        # 动作 4: MoveL 直线抬升 (防止提起时向侧面偏移撞倒其他物体)
                        print(">>> 4. 抬升物体...")
                        # 仅修改 Z 轴高度
                        lift_pose = target_grasp_pose.copy()
                        lift_pose[2] += LIFT_HEIGHT 
                        
                        # 这里的 lift_pose 最好是在基座坐标系下 Z+ 方向移动
                        # 或者沿工具坐标系 Z- 后退，这里演示基座 Z+ 抬升
                        ret = arm.movel_cmd(lift_pose, v=ARM_MOVE_L_V, block=True)
                        
                        print("✅ 抓取流程结束，准备退出或回原点")
                        
                        # 可选：抓完后回初始点
                        arm.movej_p_cmd(pose_1, v=ARM_MOVE_L_V, r=0, block=True)


                        # 动作 3: songkai夹爪
                        print(">>> 3. 执行抓取...")
                        arm.control_gripper("open", force=500)

                        
                        break # 任务完成，退出循环

                    except Exception as e:
                        print(f"⚠️ 动作执行异常: {e}")
                        # 发生异常尝试停止
                        arm.move_stop()
                        continue
                else:
                    print("⚠️ 无法获取机械臂位姿，跳过")

            # ✅ 每一帧都要 waitKey，让窗口刷新 & 响应事件
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):   # ESC 或 q 退出
                break

    finally:
        # ✅ 循环结束后再统一销毁窗口和释放资源
        realsense.stop_pipeline() # 假设 D435 模块有这个停止函数
        cv2.destroyAllWindows()
        # arm.disconnect() # 如果有断开连接函数可以调用

if __name__ == "__main__":
    main()