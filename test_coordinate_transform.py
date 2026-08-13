#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机坐标系到机械臂基坐标系转换的测试脚本

说明：
1. 旋转矩阵和平移向量的来源
2. 如何进行手眼标定
3. 如何测试转换是否正确
"""

import numpy as np
from convert import CameraToBaseConverter
from rm_control import RobotArmController
import time


def explain_transform_parameters():
    """
    解释旋转矩阵和平移向量的来源
    """
    print("=" * 80)
    print("相机到机械臂基坐标系转换参数说明")
    print("=" * 80)
    
    print("\n一、旋转矩阵 (Rotation Matrix):")
    print("-" * 80)
    rotation_matrix = np.array([
        [ 0.0,  1.0, 0.0],
        [-1.0,  0.0, 0.0],
        [ 0.0,  0.0, 1.0],
    ])
    print(rotation_matrix)
    
    print("\n含义解释：")
    print("  - 列1 [0, -1, 0]: 相机X轴 对应 末端执行器的 -Y轴")
    print("  - 列2 [1, 0, 0]:  相机Y轴 对应 末端执行器的 +X轴")
    print("  - 列3 [0, 0, 1]:  相机Z轴 对应 末端执行器的 +Z轴")
    print("\n这个旋转矩阵表示相机坐标系相对于末端执行器坐标系旋转了90度")
    
    print("\n二、平移向量 (Translation Vector):")
    print("-" * 80)
    translation_vector = np.array([-0.083, 0.035, -0.16])  # 单位：米
    print(f"平移向量: {translation_vector} 米")
    print(f"          = [{translation_vector[0]*1000:.1f}, {translation_vector[1]*1000:.1f}, {translation_vector[2]*1000:.1f}] 毫米")
    
    print("\n含义解释：")
    print(f"  - X方向: {translation_vector[0]*1000:.1f} mm (相机相对末端执行器向左偏移)")
    print(f"  - Y方向: {translation_vector[1]*1000:.1f} mm (相机相对末端执行器向前偏移)")
    print(f"  - Z方向: {translation_vector[2]*1000:.1f} mm (相机相对末端执行器向下偏移)")
    
    print("\n三、这些参数如何获得？")
    print("-" * 80)
    print("方法1: 手眼标定 (Hand-Eye Calibration)")
    print("  - 使用标定板（如棋盘格或ArUco标记）")
    print("  - 移动机械臂到多个不同位姿")
    print("  - 每个位姿记录：")
    print("    * 机械臂末端位姿 (从机器人控制器读取)")
    print("    * 相机看到的标定板位姿 (通过图像处理计算)")
    print("  - 使用OpenCV的cv2.calibrateHandEye()函数计算")
    print("  - 需要至少5-10组数据，越多越准确")
    
    print("\n方法2: 手动测量 + 估算")
    print("  - 使用卷尺/游标卡尺测量相机中心到末端中心的距离")
    print("  - 根据安装方式估算旋转关系")
    print("  - 精度较低，适合快速原型开发")
    
    print("\n方法3: 迭代优化")
    print("  - 先用手动测量值作为初值")
    print("  - 让机械臂移动到已知位置，相机观测同一物体")
    print("  - 根据观测误差调整参数")
    print("  - 重复直到误差足够小")
    print("=" * 80)


def calibration_method_opencv():
    """
    演示如何使用OpenCV进行手眼标定（示例代码）
    注意：这只是示例框架，实际使用需要真实数据
    """
    print("\n\n" + "=" * 80)
    print("手眼标定方法示例 (使用OpenCV)")
    print("=" * 80)
    
    print("""
# 伪代码示例：
import cv2
import numpy as np

# 准备数据容器
R_gripper2base = []  # 末端到基座的旋转矩阵列表
t_gripper2base = []  # 末端到基座的平移向量列表
R_target2cam = []    # 标定板到相机的旋转矩阵列表
t_target2cam = []    # 标定板到相机的平移向量列表

# 标定流程：
for i in range(10):  # 至少5-10个不同位姿
    # 1. 移动机械臂到位姿i
    # robot.move_to_pose(poses[i])
    
    # 2. 读取末端在基座坐标系下的位姿
    # pose_ee = robot.get_current_pose()
    # R_ee, t_ee = pose_to_matrix(pose_ee)
    # R_gripper2base.append(R_ee)
    # t_gripper2base.append(t_ee)
    
    # 3. 相机拍照，检测标定板
    # image = camera.capture()
    # detected, R_board, t_board = detect_calibration_board(image)
    # R_target2cam.append(R_board)
    # t_target2cam.append(t_board)

# 4. 执行手眼标定
# R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
#     R_gripper2base, t_gripper2base,
#     R_target2cam, t_target2cam,
#     method=cv2.CALIB_HAND_EYE_TSAI
# )

# 5. 保存标定结果
# print("旋转矩阵:", R_cam2gripper)
# print("平移向量:", t_cam2gripper)
    """)


def test_coordinate_transform_basic():
    """
    基础测试：验证坐标转换的正确性
    测试方法：使用已知点进行转换，检查结果是否合理
    """
    print("\n\n" + "=" * 80)
    print("测试1: 基础坐标转换测试")
    print("=" * 80)
    
    # 创建转换器
    converter = CameraToBaseConverter()
    
    # 假设末端当前位姿 (单位：米和弧度)
    ee_pose = [0.3, 0.0, 0.4, 0.0, 0.0, 0.0]  # x, y, z, rx, ry, rz
    print(f"\n末端执行器位姿: {ee_pose}")
    print(f"  位置: [{ee_pose[0]:.3f}, {ee_pose[1]:.3f}, {ee_pose[2]:.3f}] 米")
    print(f"  姿态: [{ee_pose[3]:.3f}, {ee_pose[4]:.3f}, {ee_pose[5]:.3f}] 弧度")
    
    # 测试点1：相机坐标系原点 (0, 0, 0)
    print("\n--- 测试点1: 相机原点 ---")
    cam_point = [0.0, 0.0, 0.0]
    base_point = converter.cam_point_to_base(*cam_point, ee_pose)
    print(f"相机坐标: {cam_point}")
    print(f"基座坐标: [{base_point[0]:.4f}, {base_point[1]:.4f}, {base_point[2]:.4f}] 米")
    print(f"说明: 相机原点应该转换为相机在基座系中的位置")
    
    # 测试点2：相机前方0.5米处的点
    print("\n--- 测试点2: 相机Z轴正方向0.5米 ---")
    cam_point = [0.0, 0.0, 0.5]
    base_point = converter.cam_point_to_base(*cam_point, ee_pose)
    print(f"相机坐标: {cam_point}")
    print(f"基座坐标: [{base_point[0]:.4f}, {base_point[1]:.4f}, {base_point[2]:.4f}] 米")
    print(f"说明: 这个点在相机前方0.5米")
    
    # 测试点3：相机右侧0.1米处的点
    print("\n--- 测试点3: 相机X轴正方向0.1米 ---")
    cam_point = [0.1, 0.0, 0.3]
    base_point = converter.cam_point_to_base(*cam_point, ee_pose)
    print(f"相机坐标: {cam_point}")
    print(f"基座坐标: [{base_point[0]:.4f}, {base_point[1]:.4f}, {base_point[2]:.4f}] 米")
    

def test_with_real_robot():
    """
    实际机器人测试方法（需要真实硬件）
    """
    print("\n\n" + "=" * 80)
    print("测试2: 实际机器人验证方法")
    print("=" * 80)
    
    print("""
实际测试步骤：

1. 准备工作
   - 在工作台上放置一个标记物（如有颜色的方块）
   - 记录标记物在基座坐标系中的实际位置 (可通过示教获得)
   
2. 相机观测
   - 移动机械臂到合适位置，使相机能看到标记物
   - 读取末端当前位姿
   - 使用视觉算法检测标记物在相机坐标系中的位置
   
3. 坐标转换
   - 使用转换器将相机坐标转换为基座坐标
   - 计算转换结果与实际位置的误差
   
4. 验证方法
   a) 静态验证：
      - 固定机械臂位姿，相机多次观测同一物体
      - 转换结果应该一致，误差 < 5mm 说明参数合理
      
   b) 动态验证：
      - 改变机械臂位姿（不同高度、不同角度）
      - 相机观测同一物体
      - 转换到基座系的结果应该接近，误差 < 10mm 可接受
      
   c) 闭环验证：
      - 相机检测物体 -> 坐标转换 -> 机械臂抓取
      - 如果能成功抓取，说明转换准确

5. 误差分析
   如果误差过大，可能原因：
   - 旋转矩阵不准确（表现为方向偏差）
   - 平移向量不准确（表现为位置偏移）
   - 相机内参标定不准（表现为深度方向误差大）
   - 机械臂重复定位精度问题
    """)


def test_practical_example():
    """
    实用示例：模拟一个完整的检测和转换流程
    """
    print("\n\n" + "=" * 80)
    print("测试3: 实用示例 - 模拟检测物体并转换坐标")
    print("=" * 80)
    
    # 创建转换器
    converter = CameraToBaseConverter()
    
    # 模拟场景：机械臂在某个位姿
    ee_pose = [0.35, -0.05, 0.45, 0.0, 1.57, 0.0]  # 末端朝下
    print(f"\n当前末端位姿:")
    print(f"  位置: [{ee_pose[0]:.3f}, {ee_pose[1]:.3f}, {ee_pose[2]:.3f}] 米")
    print(f"  姿态: [{ee_pose[3]:.3f}, {ee_pose[4]:.3f}, {ee_pose[5]:.3f}] 弧度")
    
    # 模拟相机检测到的物体位置（相机坐标系）
    detected_objects = [
        {"name": "瓶子1", "pos": [0.05, 0.02, 0.45]},
        {"name": "瓶子2", "pos": [-0.03, -0.01, 0.50]},
        {"name": "瓶子3", "pos": [0.08, 0.05, 0.42]},
    ]
    
    print("\n相机检测到的物体（相机坐标系）:")
    print("-" * 60)
    for obj in detected_objects:
        cam_pos = obj["pos"]
        print(f"{obj['name']}: [{cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f}] 米")
    
    print("\n转换到基座坐标系:")
    print("-" * 60)
    for obj in detected_objects:
        cam_pos = obj["pos"]
        base_pos = converter.cam_point_to_base(*cam_pos, ee_pose)
        print(f"{obj['name']}: [{base_pos[0]:+.3f}, {base_pos[1]:+.3f}, {base_pos[2]:+.3f}] 米")
        
        # 计算相对于基座的距离
        distance = np.sqrt(base_pos[0]**2 + base_pos[1]**2)
        print(f"         距离基座原点: {distance:.3f} 米")


def test_accuracy_analysis():
    """
    精度分析：测试不同误差对结果的影响
    """
    print("\n\n" + "=" * 80)
    print("测试4: 参数精度对转换结果的影响分析")
    print("=" * 80)
    
    # 标准参数
    R_std = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t_std = np.array([-0.083, 0.035, -0.16])
    
    # 标准转换器
    converter_std = CameraToBaseConverter(R_std, t_std)
    
    # 测试点和末端位姿
    test_point = [0.0, 0.0, 0.5]
    ee_pose = [0.3, 0.0, 0.4, 0.0, 0.0, 0.0]
    
    # 标准结果
    base_std = converter_std.cam_point_to_base(*test_point, ee_pose)
    print(f"\n标准转换结果: [{base_std[0]:.4f}, {base_std[1]:.4f}, {base_std[2]:.4f}]")
    
    # 测试1：平移向量误差 ±5mm
    print("\n--- 平移向量误差 ±5mm 的影响 ---")
    for dx in [-0.005, 0.005]:
        t_error = t_std + np.array([dx, 0, 0])
        converter_err = CameraToBaseConverter(R_std, t_error)
        base_err = converter_err.cam_point_to_base(*test_point, ee_pose)
        error = np.linalg.norm(np.array(base_err) - np.array(base_std))
        print(f"X方向误差 {dx*1000:+.1f}mm: 结果误差 = {error*1000:.2f}mm")
    
    # 测试2：旋转矩阵误差 ±2度
    print("\n--- 旋转角度误差 ±2度 的影响 ---")
    for angle_error in [-2, 2]:
        angle_rad = np.deg2rad(angle_error)
        # 绕Z轴微小旋转
        R_z = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
        R_error = R_std @ R_z
        converter_err = CameraToBaseConverter(R_error, t_std)
        base_err = converter_err.cam_point_to_base(*test_point, ee_pose)
        error = np.linalg.norm(np.array(base_err) - np.array(base_std))
        print(f"Z轴旋转 {angle_error:+.0f}度: 结果误差 = {error*1000:.2f}mm")
    
    print("\n结论：")
    print("  - 平移向量误差会直接传递到结果中")
    print("  - 旋转误差在距离较远时影响更大")
    print("  - 实际应用中，平移精度要求 < 3mm，旋转精度 < 1度")


def manual_calibration_guide():
    """
    手动标定指南
    """
    print("\n\n" + "=" * 80)
    print("手动标定实操指南")
    print("=" * 80)
    
    print("""
详细步骤：

步骤1: 准备标定物
------------------------------------------------------
- 使用带网格的纸板或打印棋盘格图案
- 在工作台上固定标定板，确保位置不会移动
- 用卷尺测量标定板上关键点的实际位置（相对基座坐标系）

步骤2: 测量相机安装参数（粗略估计）
------------------------------------------------------
- 用卷尺测量相机镜头中心到末端法兰中心的距离
  * X方向（左右）: 约 -83mm
  * Y方向（前后）: 约 +35mm  
  * Z方向（上下）: 约 -160mm
  
- 观察相机安装角度，确定旋转关系
  * 如果相机镜头朝前，且向右旋转90度安装
  * 则可能是上面代码中的旋转矩阵

步骤3: 编写测试代码
------------------------------------------------------
""")
    
    test_code = '''
# test_manual_calibration.py
from convert import CameraToBaseConverter
from rm_control import RobotArmController
import numpy as np

# 初始化
robot = RobotArmController(ip_address="192.168.10.18")
converter = CameraToBaseConverter()

# 移动到标定位姿
ee_pose = [0.3, 0.0, 0.4, 0.0, 1.57, 0.0]
robot.robot.Movej_P_Cmd(ee_pose, v=20, r=0, block=True)

# 获取当前末端位姿
current_pose = robot.robot.Get_Current_Arm_State()

# 相机检测标定点（需要实现视觉检测）
# cam_point = detect_calibration_point()  
cam_point = [0.0, 0.0, 0.5]  # 示例

# 转换到基座坐标系
base_point = converter.cam_point_to_base(*cam_point, ee_pose)

# 与实际测量值对比
measured_point = [0.3, 0.0, 0.24]  # 实际测量的位置
error = np.linalg.norm(np.array(base_point) - np.array(measured_point))

print(f"转换结果: {base_point}")
print(f"实测结果: {measured_point}")
print(f"误差: {error*1000:.2f}mm")
'''
    print(test_code)
    
    print("""
步骤4: 迭代优化参数
------------------------------------------------------
1. 运行测试代码，记录误差
2. 如果误差 > 20mm，检查：
   - 旋转矩阵是否正确（方向性错误）
   - 平移向量符号是否正确
3. 微调平移向量：
   - 如果X方向偏大10mm，则减小t[0]值0.01
   - 如果Y方向偏小5mm，则增大t[1]值0.005
4. 重复测试，直到误差 < 5mm

步骤5: 多位姿验证
------------------------------------------------------
- 改变机械臂位姿（至少3个不同位姿）
- 重复测试，确保所有位姿下误差都可接受
- 如果某些位姿误差特别大，可能是旋转矩阵问题

步骤6: 保存参数
------------------------------------------------------
# 将标定好的参数保存到配置文件
import json

calibration_data = {
    "rotation_matrix": R_cam_to_ee.tolist(),
    "translation_vector": t_cam_to_ee.tolist(),
    "calibration_date": "2025-12-02",
    "calibration_error_mm": 3.5
}

with open("camera_calibration.json", "w") as f:
    json.dump(calibration_data, f, indent=2)
    """)


if __name__ == "__main__":
    # 运行所有测试和说明
    explain_transform_parameters()
    calibration_method_opencv()
    test_coordinate_transform_basic()
    test_with_real_robot()
    test_practical_example()
    test_accuracy_analysis()
    manual_calibration_guide()
    
    print("\n\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)
    print("\n总结：")
    print("1. 旋转矩阵和平移向量通过手眼标定或手动测量获得")
    print("2. 可以使用OpenCV的cv2.calibrateHandEye()进行自动标定")
    print("3. 手动标定需要迭代调整参数，对比实测值")
    print("4. 测试方法：固定物体位置，多角度观测，检查转换误差")
    print("5. 合格标准：静态误差 < 5mm，动态误差 < 10mm")
    print("=" * 80)
