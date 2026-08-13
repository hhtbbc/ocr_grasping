#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机深度测试脚本 - 用于诊断深度信息问题

功能：
1. 实时显示RGB图像和深度图像
2. 鼠标点击显示该点的深度值
3. 显示深度统计信息（最小/最大/平均值）
4. 支持保存深度异常的图像用于分析
"""

import cv2
import numpy as np
import D435_rgb_depth as rs
import time
from datetime import datetime


class CameraDepthTester:
    def __init__(self):
        self.realsense = rs.RealSenseProcessor()
        self.clicked_point = None
        self.show_depth_map = True
        self.save_counter = 0
        
        print("="*60)
        print("📷 相机深度测试工具")
        print("="*60)
        print("\n操作说明:")
        print("  • 鼠标左键点击: 查看该点深度值")
        print("  • 键盘 'd': 切换深度图/RGB图显示")
        print("  • 键盘 's': 保存当前帧")
        print("  • 键盘 'r': 显示深度范围统计")
        print("  • 键盘 'q'/ESC: 退出")
        print("-"*60)
        
    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调：记录点击位置"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)
    
    def get_depth_at_point(self, x, y, aligned_depth_frame, radius=5):
        """获取指定点周围区域的深度统计信息"""
        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        h, w = depth_image.shape
        
        # 计算采样区域
        y_min = max(0, y - radius)
        y_max = min(h, y + radius + 1)
        x_min = max(0, x - radius)
        x_max = min(w, x + radius + 1)
        
        # 提取区域
        region = depth_image[y_min:y_max, x_min:x_max]
        valid_depths = region[region > 0]  # 过滤无效深度
        
        if len(valid_depths) == 0:
            return None, None, None, 0
        
        # 转换为米
        depths_m = valid_depths / 1000.0
        return np.min(depths_m), np.max(depths_m), np.median(depths_m), len(valid_depths)
    
    def create_depth_colormap(self, depth_image):
        """创建深度图的彩色可视化"""
        # 归一化到0-255
        depth_normalized = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
        depth_normalized = np.uint8(depth_normalized)
        
        # 应用颜色映射
        depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
        
        return depth_colormap
    
    def analyze_depth_quality(self, aligned_depth_frame):
        """分析深度图质量"""
        depth_image = np.asanyarray(aligned_depth_frame.get_data())
        
        # 统计有效像素
        valid_pixels = np.count_nonzero(depth_image > 0)
        total_pixels = depth_image.size
        valid_ratio = valid_pixels / total_pixels * 100
        
        # 深度范围
        valid_depths = depth_image[depth_image > 0]
        if len(valid_depths) > 0:
            min_depth = np.min(valid_depths) / 1000.0
            max_depth = np.max(valid_depths) / 1000.0
            avg_depth = np.mean(valid_depths) / 1000.0
            std_depth = np.std(valid_depths) / 1000.0
        else:
            min_depth = max_depth = avg_depth = std_depth = 0
        
        return {
            'valid_ratio': valid_ratio,
            'min_depth': min_depth,
            'max_depth': max_depth,
            'avg_depth': avg_depth,
            'std_depth': std_depth
        }
    
    def draw_info_overlay(self, image, depth_stats, clicked_depth_info=None):
        """在图像上绘制信息叠加层"""
        overlay = image.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 绘制半透明背景
        cv2.rectangle(overlay, (10, 10), (400, 180), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
        
        # 绘制统计信息
        y_offset = 30
        cv2.putText(image, f"Valid Pixels: {depth_stats['valid_ratio']:.1f}%", 
                    (15, y_offset), font, 0.5, (0, 255, 0), 1)
        y_offset += 25
        cv2.putText(image, f"Depth Range: {depth_stats['min_depth']:.3f} - {depth_stats['max_depth']:.3f} m", 
                    (15, y_offset), font, 0.5, (0, 255, 0), 1)
        y_offset += 25
        cv2.putText(image, f"Avg Depth: {depth_stats['avg_depth']:.3f} m", 
                    (15, y_offset), font, 0.5, (0, 255, 0), 1)
        y_offset += 25
        cv2.putText(image, f"Std Dev: {depth_stats['std_depth']:.3f} m", 
                    (15, y_offset), font, 0.5, (0, 255, 0), 1)
        
        # 如果有点击点，显示该点深度
        if clicked_depth_info is not None:
            x, y, min_d, max_d, median_d, count = clicked_depth_info
            y_offset += 30
            cv2.putText(image, f"Point ({x}, {y}):", 
                        (15, y_offset), font, 0.5, (0, 255, 255), 1)
            y_offset += 25
            cv2.putText(image, f"  Median: {median_d:.3f} m", 
                        (15, y_offset), font, 0.5, (0, 255, 255), 1)
            y_offset += 20
            cv2.putText(image, f"  Range: {min_d:.3f} - {max_d:.3f} m", 
                        (15, y_offset), font, 0.4, (0, 255, 255), 1)
            
            # 在点击位置绘制十字标记
            cv2.drawMarker(image, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.circle(image, (x, y), 5, (0, 0, 255), 2)
        
        return image
    
    def save_frame(self, color_image, depth_image, depth_stats):
        """保存当前帧"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存RGB图
        rgb_filename = f"camera_test_rgb_{timestamp}.png"
        cv2.imwrite(rgb_filename, color_image)
        
        # 保存深度图（彩色映射）
        depth_colormap = self.create_depth_colormap(depth_image)
        depth_filename = f"camera_test_depth_{timestamp}.png"
        cv2.imwrite(depth_filename, depth_colormap)
        
        # 保存原始深度数据（npy格式）
        depth_raw_filename = f"camera_test_depth_raw_{timestamp}.npy"
        np.save(depth_raw_filename, depth_image)
        
        print(f"\n✅ 已保存:")
        print(f"   RGB: {rgb_filename}")
        print(f"   深度彩色图: {depth_filename}")
        print(f"   深度原始数据: {depth_raw_filename}")
        print(f"   深度统计: {depth_stats}")
    
    def run(self):
        """运行测试"""
        cv2.namedWindow("Camera Depth Test")
        cv2.setMouseCallback("Camera Depth Test", self.mouse_callback)
        
        show_stats = True
        
        try:
            while True:
                # 获取图像
                _, depth_intrin, color_image, depth_image, aligned_depth_frame = \
                    self.realsense.get_aligned_images()
                
                # 分析深度质量
                depth_stats = self.analyze_depth_quality(aligned_depth_frame)
                
                # 选择显示模式
                if self.show_depth_map:
                    display_image = self.create_depth_colormap(depth_image)
                else:
                    display_image = color_image.copy()
                
                # 处理点击点深度
                clicked_depth_info = None
                if self.clicked_point is not None:
                    x, y = self.clicked_point
                    min_d, max_d, median_d, count = self.get_depth_at_point(
                        x, y, aligned_depth_frame
                    )
                    if median_d is not None:
                        clicked_depth_info = (x, y, min_d, max_d, median_d, count)
                
                # 绘制信息叠加
                if show_stats:
                    display_image = self.draw_info_overlay(
                        display_image, depth_stats, clicked_depth_info
                    )
                
                # 显示提示
                mode_text = "Depth Map" if self.show_depth_map else "RGB Image"
                cv2.putText(display_image, f"Mode: {mode_text} (Press 'd' to toggle)", 
                            (10, display_image.shape[0] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow("Camera Depth Test", display_image)
                
                # 键盘控制
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:  # q 或 ESC
                    break
                elif key == ord('d'):  # 切换显示模式
                    self.show_depth_map = not self.show_depth_map
                    print(f"切换到: {'深度图' if self.show_depth_map else 'RGB图'}")
                elif key == ord('s'):  # 保存当前帧
                    self.save_frame(color_image, depth_image, depth_stats)
                elif key == ord('r'):  # 显示详细统计
                    print("\n" + "="*60)
                    print("📊 深度质量统计:")
                    print(f"  有效像素比例: {depth_stats['valid_ratio']:.2f}%")
                    print(f"  深度范围: {depth_stats['min_depth']:.3f} - {depth_stats['max_depth']:.3f} m")
                    print(f"  平均深度: {depth_stats['avg_depth']:.3f} m")
                    print(f"  标准差: {depth_stats['std_depth']:.3f} m")
                    print("="*60)
                elif key == ord('h'):  # 切换信息显示
                    show_stats = not show_stats
        
        finally:
            cv2.destroyAllWindows()
            print("\n✅ 测试结束")


def quick_depth_check():
    """快速深度检查 - 连续采样并报告异常"""
    print("\n🔍 快速深度检查模式 (采样10帧)")
    print("-"*60)
    
    realsense = rs.RealSenseProcessor()
    time.sleep(1)
    
    depths_list = []
    
    for i in range(10):
        _, depth_intrin, color_image, depth_image, aligned_depth_frame = \
            realsense.get_aligned_images()
        
        # 中心点深度
        h, w = depth_image.shape
        center_depth = aligned_depth_frame.get_distance(w//2, h//2)
        depths_list.append(center_depth)
        
        print(f"  帧 {i+1}: 中心点深度 = {center_depth:.3f} m")
        time.sleep(0.1)
    
    # 统计
    depths_array = np.array(depths_list)
    print("\n📊 统计结果:")
    print(f"  平均值: {np.mean(depths_array):.3f} m")
    print(f"  标准差: {np.std(depths_array):.3f} m")
    print(f"  最小值: {np.min(depths_array):.3f} m")
    print(f"  最大值: {np.max(depths_array):.3f} m")
    
    # 判断稳定性
    if np.std(depths_array) > 0.05:
        print("\n⚠️  警告: 深度波动较大，可能存在以下问题:")
        print("    1. 物体表面反光或透明")
        print("    2. 环境光线干扰")
        print("    3. 相机距离物体太近或太远")
        print("    4. 物体边缘或薄物体")
    else:
        print("\n✅ 深度读数稳定")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        quick_depth_check()
    else:
        tester = CameraDepthTester()
        tester.run()
