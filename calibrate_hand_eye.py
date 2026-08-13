#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手眼标定脚本 - 用于校准相机到末端的转换矩阵

使用方法：
1. 在场景中放置一个已知位置的标定物（比如瓶子）
2. 手动移动机械臂到标定物上方，记录末端位姿
3. 相机识别标定物，得到相机坐标
4. 运行此脚本，输入多组数据，自动计算最优转换矩阵
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares


class HandEyeCalibrator:
    """手眼标定工具"""
    
    def __init__(self):
        self.data_points = []  # 存储标定数据点
        
    def add_calibration_point(self, cam_point, ee_pose, base_point):
        """
        添加一组标定数据
        
        :param cam_point: 相机坐标系下的点 [x, y, z]
        :param ee_pose: 末端位姿 [x, y, z, rx, ry, rz]
        :param base_point: 该点在基座坐标系下的真实坐标 [x, y, z]
        """
        self.data_points.append({
            'cam': np.array(cam_point, dtype=float),
            'ee_pose': np.array(ee_pose, dtype=float),
            'base': np.array(base_point, dtype=float)
        })
        print(f"✅ 已添加第 {len(self.data_points)} 组标定数据")
        
    def calibrate(self, initial_R=None, initial_t=None):
        """
        计算手眼标定参数
        
        :param initial_R: 初始旋转矩阵估计值 (3x3)
        :param initial_t: 初始平移向量估计值 (3,)
        :return: (R_cam_to_ee, t_cam_to_ee, error)
        """
        if len(self.data_points) < 3:
            raise ValueError("至少需要3组标定数据！")
        
        # 初始值
        if initial_R is None:
            initial_R = np.array([
                [ 0.0,  1.0, 0.0],
                [-1.0,  0.0, 0.0],
                [ 0.0,  0.0, 1.0]
            ])
        if initial_t is None:
            initial_t = np.array([-0.087, 0.023, -0.157])
        
        # 将旋转矩阵转换为旋转向量（优化参数）
        r_vec = R.from_matrix(initial_R).as_rotvec()
        x0 = np.concatenate([r_vec, initial_t])  # 6个参数
        
        # 优化
        result = least_squares(self._residual_function, x0, method='lm')
        
        # 提取结果
        r_vec_opt = result.x[:3]
        t_opt = result.x[3:6]
        R_opt = R.from_rotvec(r_vec_opt).as_matrix()
        
        # 计算误差
        avg_error = np.sqrt(result.cost / len(self.data_points))
        
        return R_opt, t_opt, avg_error
    
    def _residual_function(self, params):
        """优化目标函数：最小化预测基座坐标与真实基座坐标的误差"""
        r_vec = params[:3]
        t = params[3:6]
        R_cam_to_ee = R.from_rotvec(r_vec).as_matrix()
        
        residuals = []
        for data in self.data_points:
            # 相机点 -> 末端点
            p_cam_h = np.append(data['cam'], 1.0)
            T_ee_cam = np.eye(4)
            T_ee_cam[:3, :3] = R_cam_to_ee
            T_ee_cam[:3, 3] = t
            p_ee_h = T_ee_cam @ p_cam_h
            
            # 末端点 -> 基座点
            ee_pose = data['ee_pose']
            T_base_ee = self._pose_to_matrix(ee_pose[:3], ee_pose[3:])
            p_base_h = T_base_ee @ p_ee_h
            p_base_pred = p_base_h[:3]
            
            # 计算残差
            error = p_base_pred - data['base']
            residuals.extend(error)
        
        return np.array(residuals)
    
    @staticmethod
    def _pose_to_matrix(position, rpy):
        """位姿转齐次变换矩阵"""
        rot_mat = R.from_euler('xyz', rpy, degrees=False).as_matrix()
        T = np.eye(4)
        T[:3, :3] = rot_mat
        T[:3, 3] = position
        return T
    
    def print_results(self, R_opt, t_opt, error):
        """打印标定结果"""
        print("\n" + "="*60)
        print("🎯 手眼标定结果")
        print("="*60)
        print("\n📐 旋转矩阵 R_cam_to_ee:")
        print(R_opt)
        print("\n📏 平移向量 t_cam_to_ee (单位: 米):")
        print(t_opt)
        print(f"\n📊 平均误差: {error*1000:.2f} mm")
        print("\n💾 将以下参数复制到 convert.py 中:")
        print("-"*60)
        print("rotation_cam_to_ee = np.array([")
        for row in R_opt:
            print(f"    [{row[0]:8.5f}, {row[1]:8.5f}, {row[2]:8.5f}],")
        print("], dtype=float)")
        print(f"\ntranslation_cam_to_ee = np.array([{t_opt[0]:.4f}, {t_opt[1]:.4f}, {t_opt[2]:.4f}], dtype=float)")
        print("="*60)


def interactive_calibration():
    """交互式标定流程"""
    print("="*60)
    print("🔧 手眼标定工具")
    print("="*60)
    print("\n📝 标定步骤:")
    print("1. 在场景中放置标定物（建议使用多个位置的同一物体）")
    print("2. 运行主程序，相机识别目标，记录相机坐标")
    print("3. 手动移动末端到目标位置，记录示教器位姿")
    print("4. 输入数据到本脚本")
    print("\n⚠️  至少需要3组数据，建议5-10组")
    print("-"*60)
    
    calibrator = HandEyeCalibrator()
    
    while True:
        print(f"\n📍 输入第 {len(calibrator.data_points) + 1} 组数据 (输入 'done' 完成标定)")
        
        # 输入相机坐标
        cam_input = input("  相机坐标 [x y z] (例: 0.077 0.252 0.690): ").strip()
        if cam_input.lower() == 'done':
            if len(calibrator.data_points) < 3:
                print("❌ 数据不足，至少需要3组！")
                continue
            break
        
        try:
            cam_point = [float(x) for x in cam_input.split()]
            if len(cam_point) != 3:
                raise ValueError
        except:
            print("❌ 格式错误，请重新输入")
            continue
        
        # 输入末端位姿
        ee_input = input("  末端位姿 [x y z rx ry rz]: ").strip()
        try:
            ee_pose = [float(x) for x in ee_input.split()]
            if len(ee_pose) != 6:
                raise ValueError
        except:
            print("❌ 格式错误，请重新输入")
            continue
        
        # 输入基座真实坐标
        base_input = input("  基座真实坐标 [x y z] (示教器读取): ").strip()
        try:
            base_point = [float(x) for x in base_input.split()]
            if len(base_point) != 3:
                raise ValueError
        except:
            print("❌ 格式错误，请重新输入")
            continue
        
        calibrator.add_calibration_point(cam_point, ee_pose, base_point)
    
    # 执行标定
    print("\n🔄 正在计算最优标定参数...")
    R_opt, t_opt, error = calibrator.calibrate()
    calibrator.print_results(R_opt, t_opt, error)
    
    # 验证
    print("\n🧪 验证标定结果:")
    print("-"*60)
    from convert import CameraToBaseConverter
    converter_old = CameraToBaseConverter()  # 旧参数
    converter_new = CameraToBaseConverter(R_opt, t_opt)  # 新参数
    
    for i, data in enumerate(calibrator.data_points):
        cam = data['cam']
        ee_pose = data['ee_pose']
        base_true = data['base']
        
        # 旧参数预测
        base_old = converter_old.cam_point_to_base(cam[0], cam[1], cam[2], ee_pose)
        error_old = np.linalg.norm(np.array(base_old) - base_true) * 1000
        
        # 新参数预测
        base_new = converter_new.cam_point_to_base(cam[0], cam[1], cam[2], ee_pose)
        error_new = np.linalg.norm(np.array(base_new) - base_true) * 1000
        
        print(f"  数据点 {i+1}:")
        print(f"    真实值:   ({base_true[0]:.3f}, {base_true[1]:.3f}, {base_true[2]:.3f})")
        print(f"    旧参数:   ({base_old[0]:.3f}, {base_old[1]:.3f}, {base_old[2]:.3f})  误差: {error_old:.1f}mm")
        print(f"    新参数:   ({base_new[0]:.3f}, {base_new[1]:.3f}, {base_new[2]:.3f})  误差: {error_new:.1f}mm")


if __name__ == "__main__":
    interactive_calibration()
