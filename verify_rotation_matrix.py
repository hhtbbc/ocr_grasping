#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证相机到末端的旋转矩阵是否正确

方法：
1. 在相机视野中放置标记物
2. 沿末端坐标系的各个轴向移动标记物
3. 观察标记物在图像中的移动方向
4. 验证旋转矩阵是否正确映射了坐标轴关系
"""

import numpy as np
import cv2
import D435_rgb_depth as rs
import rm_control as rm
import convert as cam_to_base
import time


# ========= 配置参数 =========
ARM_IP = "192.168.10.18"
STEP_SIZE = 0.02  # 移动步长，单位：米（2cm）


def draw_coordinate_system(image, origin, x_axis, y_axis, z_axis, label=""):
    """在图像上绘制坐标系"""
    origin = tuple(map(int, origin))
    
    # X轴 - 红色
    x_end = tuple(map(int, x_axis))
    cv2.arrowedLine(image, origin, x_end, (0, 0, 255), 2, tipLength=0.3)
    cv2.putText(image, "X", x_end, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Y轴 - 绿色
    y_end = tuple(map(int, y_axis))
    cv2.arrowedLine(image, origin, y_end, (0, 255, 0), 2, tipLength=0.3)
    cv2.putText(image, "Y", y_end, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Z轴 - 蓝色（通常指向相机，所以画一个圆表示）
    cv2.circle(image, origin, 5, (255, 0, 0), -1)
    cv2.putText(image, "Z(⊙)", (origin[0]+10, origin[1]-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    if label:
        cv2.putText(image, label, (origin[0], origin[1]+30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def verify_rotation_matrix_interactive():
    """交互式验证旋转矩阵"""
    print("="*70)
    print("🔍 旋转矩阵验证工具")
    print("="*70)
    print("\n📋 验证步骤:")
    print("1. 在相机视野中放置一个明显的标记物（比如彩色方块）")
    print("2. 程序会控制机械臂沿不同方向移动")
    print("3. 观察标记物在图像中的移动方向")
    print("4. 程序会自动验证旋转矩阵是否正确")
    print("\n⚠️  确保机械臂周围安全，准备好急停！")
    print("-"*70)
    
    input("按 Enter 键开始...")
    
    # 初始化
    arm = rm.RobotArmController(ip_address=ARM_IP)
    arm.change_work_frame("World")
    arm.change_tool_frame("grip")
    realsense = rs.RealSenseProcessor()
    
    print("\n✅ 初始化完成")
    
    # 记录初始位置
    tag, joint, ee_pose_init, _, _ = arm.get_current_arm_state()
    if ee_pose_init is None:
        print("❌ 无法获取机械臂位姿")
        return
    
    print(f"📍 初始位姿: {ee_pose_init}")
    
    # 获取初始图像和标记物位置
    print("\n👆 请用鼠标在图像窗口中点击标记物位置...")
    cv2.namedWindow("Verification", cv2.WINDOW_NORMAL)
    
    marker_pos = [None]
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            marker_pos[0] = (x, y)
            print(f"✅ 标记物像素位置: ({x}, {y})")
    
    cv2.setMouseCallback("Verification", mouse_callback)
    
    # 等待用户点击标记物
    while marker_pos[0] is None:
        _, depth_intrin, color_image, depth_image, aligned_depth_frame = realsense.get_aligned_images()
        display = color_image.copy()
        cv2.putText(display, "Click on the marker", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Verification", display)
        if cv2.waitKey(1) & 0xFF == 27:
            return
    
    marker_init = marker_pos[0]
    
    # 测试各个轴向的移动
    test_directions = [
        ("末端 +X 方向", [STEP_SIZE, 0, 0, 0, 0, 0]),
        ("末端 -X 方向", [-STEP_SIZE, 0, 0, 0, 0, 0]),
        ("末端 +Y 方向", [0, STEP_SIZE, 0, 0, 0, 0]),
        ("末端 -Y 方向", [0, -STEP_SIZE, 0, 0, 0, 0]),
        ("末端 +Z 方向", [0, 0, STEP_SIZE, 0, 0, 0]),
        ("末端 -Z 方向", [0, 0, -STEP_SIZE, 0, 0, 0]),
    ]
    
    results = []
    
    for direction_name, delta_pose in test_directions:
        print(f"\n🔄 测试 {direction_name}...")
        
        # 计算目标位姿
        target_pose = [ee_pose_init[i] + delta_pose[i] for i in range(6)]
        
        # 移动机械臂
        try:
            arm.movej_p_cmd(target_pose, v=10, r=5, block=True)
            time.sleep(1)  # 等待稳定
        except Exception as e:
            print(f"❌ 移动失败: {e}")
            continue
        
        # 获取新图像
        _, depth_intrin, color_image, depth_image, aligned_depth_frame = realsense.get_aligned_images()
        
        # 要求用户再次点击标记物
        marker_pos[0] = None
        print(f"   👆 请再次点击标记物位置...")
        
        while marker_pos[0] is None:
            display = color_image.copy()
            cv2.circle(display, marker_init, 10, (0, 0, 255), 2)
            cv2.putText(display, f"Testing: {direction_name}", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display, "Click on the marker again", (50, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Verification", display)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        
        if marker_pos[0] is None:
            continue
        
        marker_new = marker_pos[0]
        
        # 计算像素位移
        pixel_delta = (marker_new[0] - marker_init[0], marker_new[1] - marker_init[1])
        pixel_dist = np.sqrt(pixel_delta[0]**2 + pixel_delta[1]**2)
        
        print(f"   📊 像素位移: Δu={pixel_delta[0]:+.1f}, Δv={pixel_delta[1]:+.1f}, 距离={pixel_dist:.1f}")
        
        results.append({
            'direction': direction_name,
            'ee_delta': delta_pose[:3],
            'pixel_delta': pixel_delta,
            'pixel_dist': pixel_dist
        })
        
        # 返回初始位置
        arm.movej_p_cmd(ee_pose_init, v=10, r=5, block=True)
        time.sleep(1)
    
    # 分析结果
    print("\n" + "="*70)
    print("📊 验证结果分析")
    print("="*70)
    
    # 分析旋转矩阵
    R_cam_to_ee = np.array([
        [ 0.0,  1.0, 0.0],
        [-1.0,  0.0, 0.0],
        [ 0.0,  0.0, 1.0]
    ])
    
    print("\n当前旋转矩阵:")
    print(R_cam_to_ee)
    print("\n含义:")
    print("  • 相机X轴 (图像右方) → 末端Y轴")
    print("  • 相机Y轴 (图像下方) → 末端-X轴")
    print("  • 相机Z轴 (光轴朝前) → 末端Z轴")
    
    print("\n实际测试结果:")
    print("-"*70)
    for result in results:
        ee_delta = result['ee_delta']
        pixel_delta = result['pixel_delta']
        
        # 预测像素位移方向
        # 末端坐标变化 -> 相机坐标变化（使用旋转矩阵的逆）
        R_ee_to_cam = R_cam_to_ee.T
        cam_delta = R_ee_to_cam @ np.array(ee_delta)
        
        # 相机坐标 -> 像素方向（X->u, Y->v, Z不影响像素）
        predicted_pixel = (cam_delta[0], cam_delta[1])  # 简化，忽略深度影响
        
        print(f"\n{result['direction']}:")
        print(f"  末端位移: {ee_delta}")
        print(f"  预测像素位移方向: Δu={predicted_pixel[0]:+.3f}, Δv={predicted_pixel[1]:+.3f}")
        print(f"  实际像素位移: Δu={pixel_delta[0]:+.1f}, Δv={pixel_delta[1]:+.1f}")
        
        # 判断方向是否一致
        if abs(predicted_pixel[0]) > 0.001:
            direction_match = np.sign(predicted_pixel[0]) == np.sign(pixel_delta[0])
            print(f"  X方向匹配: {'✅' if direction_match else '❌'}")
        if abs(predicted_pixel[1]) > 0.001:
            direction_match = np.sign(predicted_pixel[1]) == np.sign(pixel_delta[1])
            print(f"  Y方向匹配: {'✅' if direction_match else '❌'}")
    
    print("\n" + "="*70)
    cv2.destroyAllWindows()


def verify_rotation_matrix_simple():
    """简化版验证：通过观察手动移动"""
    print("="*70)
    print("🔍 旋转矩阵简单验证")
    print("="*70)
    print("\n📋 验证方法:")
    print("1. 手动移动机械臂末端（使用示教器）")
    print("2. 观察图像中标记物的移动方向")
    print("3. 对比下面的预期关系")
    print("\n根据当前旋转矩阵 (相机→末端):")
    print("  [ 0,  1, 0]")
    print("  [-1,  0, 0]")
    print("  [ 0,  0, 1]")
    print("\n预期关系:")
    print("  • 末端沿 +X 移动 → 图像中物体向 ⬅️ 左移动")
    print("  • 末端沿 +Y 移动 → 图像中物体向 ➡️ 右移动")
    print("  • 末端沿 +Z 移动 → 图像中物体变小（远离相机）")
    print("-"*70)
    
    realsense = rs.RealSenseProcessor()
    cv2.namedWindow("Camera View", cv2.WINDOW_NORMAL)
    
    print("\n按 'q' 退出")
    
    while True:
        _, depth_intrin, color_image, depth_image, aligned_depth_frame = realsense.get_aligned_images()
        
        # 在图像上标注坐标轴方向
        h, w = color_image.shape[:2]
        center = (w // 2, h // 2)
        
        # 相机坐标系（标准）
        cv2.putText(color_image, "Camera Frame:", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.arrowedLine(color_image, center, (center[0] + 100, center[1]), 
                        (0, 0, 255), 2, tipLength=0.2)
        cv2.putText(color_image, "X (Right)", (center[0] + 110, center[1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.arrowedLine(color_image, center, (center[0], center[1] + 100), 
                        (0, 255, 0), 2, tipLength=0.2)
        cv2.putText(color_image, "Y (Down)", (center[0], center[1] + 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.imshow("Camera View", color_image)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("\n选择验证模式:")
    print("1. 自动验证（需要机械臂控制权限）")
    print("2. 手动验证（观察模式）")
    
    choice = input("\n请选择 (1/2): ").strip()
    
    if choice == "1":
        verify_rotation_matrix_interactive()
    elif choice == "2":
        verify_rotation_matrix_simple()
    else:
        print("无效选择")
