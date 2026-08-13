#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR 实时调试工具 - 用于调试识别框准确性

功能：
1. 实时显示相机画面
2. 显示所有 OCR 识别框和文字
3. 高亮目标标签
4. 显示识别中心点（原始+校正后）
5. 可调整参数并实时生效
"""

import cv2
import numpy as np
import D435_rgb_depth as rs
import ocr_detect as ocr
import time

# ========= 配置参数 =========
TARGET_LABEL = "山"  # 目标标签
OCR_CONF = 0.5  # 置信度阈值（降低以看到更多候选）
LANG = "ch"  # 语言：ch-中文，en-英文
USE_GPU = False

# OCR识别中心点偏移校正（像素）
OCR_PIXEL_OFFSET_X = 40
OCR_PIXEL_OFFSET_Y = 0

# 显示选项
SHOW_ALL_TEXT = False  # 显示所有识别的文字
SHOW_CONFIDENCE = False  # 显示置信度
SHOW_CENTER_POINT = True  # 显示中心点

class OCRDebugger:
    def __init__(self):
        self.realsense = rs.RealSenseProcessor()
        self.ocr_detector = ocr.OcrTargetDetector(
            lang=LANG, 
            use_gpu=USE_GPU, 
            base_conf_threshold=OCR_CONF
        )
        
        self.offset_x = OCR_PIXEL_OFFSET_X
        self.offset_y = OCR_PIXEL_OFFSET_Y
        self.conf_threshold = OCR_CONF
        self.show_all = SHOW_ALL_TEXT
        self.show_conf = SHOW_CONFIDENCE
        self.show_center = SHOW_CENTER_POINT
        
        print("="*70)
        print("🔍 OCR 实时调试工具")
        print("="*70)
        print(f"\n当前配置:")
        print(f"  目标标签: '{TARGET_LABEL}'")
        print(f"  置信度阈值: {OCR_CONF}")
        print(f"  语言: {LANG}")
        print(f"  像素偏移: X={OCR_PIXEL_OFFSET_X}, Y={OCR_PIXEL_OFFSET_Y}")
        print("\n操作说明:")
        print("  • 键盘 'a': 切换显示所有文字/仅目标")
        print("  • 键盘 'c': 切换显示置信度")
        print("  • 键盘 'p': 切换显示中心点")
        print("  • 键盘 '+': 增加置信度阈值")
        print("  • 键盘 '-': 降低置信度阈值")
        print("  • 键盘 '←': X偏移减小（左移）")
        print("  • 键盘 '→': X偏移增大（右移）")
        print("  • 键盘 '↑': Y偏移减小（上移）")
        print("  • 键盘 '↓': Y偏移增大（下移）")
        print("  • 键盘 's': 保存当前帧")
        print("  • 键盘 'q'/ESC: 退出")
        print("-"*70)
    
    def draw_text_box(self, image, box, text, conf, is_target=False):
        """绘制识别框和文字"""
        # 转换为整数坐标
        pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
        
        # 选择颜色
        if is_target:
            color = (0, 255, 0)  # 绿色 - 目标标签
            thickness = 3
        else:
            color = (255, 0, 0)  # 蓝色 - 其他文字
            thickness = 2
        
        # 绘制边框
        cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness)
        
        # 准备文字标签
        label = text
        if self.show_conf:
            label += f" ({conf:.2f})"
        
        # 计算文字位置（左上角）
        text_pos = (int(box[0][0]), int(box[0][1]) - 10)
        
        # 绘制文字背景
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            image,
            (text_pos[0], text_pos[1] - text_height - 5),
            (text_pos[0] + text_width, text_pos[1] + baseline),
            color,
            -1
        )
        
        # 绘制文字
        cv2.putText(
            image, label, text_pos,
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        
        return pts
    
    def draw_center_points(self, image, box, is_target=False):
        """绘制中心点（原始+校正）"""
        if not self.show_center:
            return
        
        # 计算原始中心
        pts = np.array(box, dtype=np.float32)
        rect = cv2.minAreaRect(pts)
        center = rect[0]
        u = int(center[0])
        v = int(center[1])
        
        # 校正后中心
        u_corrected = u + self.offset_x
        v_corrected = v + self.offset_y
        
        if is_target:
            # 目标标签：显示原始和校正点
            # 红色圆圈：原始中心
            cv2.circle(image, (u, v), 8, (0, 0, 255), 2)
            cv2.putText(image, "Raw", (u+10, v-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            # 绿色实心圆：校正中心
            cv2.circle(image, (u_corrected, v_corrected), 8, (0, 255, 0), -1)
            cv2.putText(image, "Corrected", (u_corrected+10, v_corrected+10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 连线
            cv2.line(image, (u, v), (u_corrected, v_corrected), (255, 255, 0), 2)
            
            # 显示偏移量
            offset_text = f"Offset: ({self.offset_x}, {self.offset_y})"
            cv2.putText(image, offset_text, (u_corrected, v_corrected-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        else:
            # 其他文字：只显示中心点
            cv2.circle(image, (u, v), 5, (255, 0, 0), -1)
    
    def draw_info_overlay(self, image, stats):
        """绘制信息叠加层"""
        overlay = image.copy()
        
        # 绘制半透明背景
        cv2.rectangle(overlay, (10, 10), (500, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)
        
        # 绘制统计信息
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_offset = 30
        
        cv2.putText(image, f"Target: '{TARGET_LABEL}'", 
                    (15, y_offset), font, 0.6, (0, 255, 255), 2)
        y_offset += 30
        
        cv2.putText(image, f"Confidence Threshold: {self.conf_threshold:.2f}", 
                    (15, y_offset), font, 0.5, (0, 255, 0), 1)
        y_offset += 25
        
        cv2.putText(image, f"Total Detected: {stats['total']}", 
                    (15, y_offset), font, 0.5, (255, 255, 255), 1)
        y_offset += 25
        
        cv2.putText(image, f"Target Found: {'Yes' if stats['target_found'] else 'No'}", 
                    (15, y_offset), font, 0.5, 
                    (0, 255, 0) if stats['target_found'] else (0, 0, 255), 2)
        y_offset += 25
        
        cv2.putText(image, f"Pixel Offset: X={self.offset_x}, Y={self.offset_y}", 
                    (15, y_offset), font, 0.5, (255, 255, 0), 1)
        
        # 显示模式
        modes = []
        if self.show_all:
            modes.append("All Text")
        else:
            modes.append("Target Only")
        if self.show_conf:
            modes.append("Conf")
        if self.show_center:
            modes.append("Center")
        
        mode_text = "Mode: " + ", ".join(modes)
        cv2.putText(image, mode_text, (15, image.shape[0] - 15),
                   font, 0.5, (255, 255, 255), 1)
        
        return image
    
    def process_frame(self, color_image):
        """处理一帧图像"""
        # OCR识别
        results = self.ocr_detector.ocr.ocr(color_image)
        
        annotated = color_image.copy()
        stats = {'total': 0, 'target_found': False}
        
        if not results or results == [[]] or results == [None]:
            return annotated, stats
        
        try:
            for page_result in results:
                if isinstance(page_result, dict):
                    rec_texts = page_result.get('rec_texts', [])
                    rec_scores = page_result.get('rec_scores', [])
                    rec_polys = page_result.get('rec_polys', [])
                    
                    for i, (text, conf) in enumerate(zip(rec_texts, rec_scores)):
                        if i >= len(rec_polys):
                            continue
                        
                        box = rec_polys[i]
                        
                        # 过滤低置信度
                        if conf < self.conf_threshold:
                            continue
                        
                        stats['total'] += 1
                        
                        # 判断是否是目标
                        is_target = TARGET_LABEL.upper() in text.strip().upper()
                        if is_target:
                            stats['target_found'] = True
                        
                        # 决定是否显示
                        if self.show_all or is_target:
                            # 绘制识别框和文字
                            self.draw_text_box(annotated, box, text, conf, is_target)
                            
                            # 绘制中心点
                            self.draw_center_points(annotated, box, is_target)
        
        except Exception as e:
            print(f"⚠️ 处理识别结果异常: {e}")
        
        return annotated, stats
    
    def save_frame(self, image, stats):
        """保存当前帧"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ocr_debug_{timestamp}.png"
        cv2.imwrite(filename, image)
        print(f"\n✅ 已保存: {filename}")
        print(f"   统计: {stats}")
    
    def run(self):
        """运行调试工具"""
        cv2.namedWindow("OCR Debug", cv2.WINDOW_NORMAL)
        
        try:
            while True:
                # 获取图像
                _, depth_intrin, color_image, depth_image, aligned_depth_frame = \
                    self.realsense.get_aligned_images()
                
                # 处理图像
                annotated, stats = self.process_frame(color_image)
                
                # 绘制信息叠加
                annotated = self.draw_info_overlay(annotated, stats)
                
                # 显示
                cv2.imshow("OCR Debug", annotated)
                
                # 键盘控制
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:  # 退出
                    break
                elif key == ord('a'):  # 切换显示所有/仅目标
                    self.show_all = not self.show_all
                    print(f"显示模式: {'所有文字' if self.show_all else '仅目标'}")
                elif key == ord('c'):  # 切换显示置信度
                    self.show_conf = not self.show_conf
                    print(f"置信度显示: {'开' if self.show_conf else '关'}")
                elif key == ord('p'):  # 切换显示中心点
                    self.show_center = not self.show_center
                    print(f"中心点显示: {'开' if self.show_center else '关'}")
                elif key == ord('+') or key == ord('='):  # 增加阈值
                    self.conf_threshold = min(1.0, self.conf_threshold + 0.05)
                    print(f"置信度阈值: {self.conf_threshold:.2f}")
                elif key == ord('-') or key == ord('_'):  # 降低阈值
                    self.conf_threshold = max(0.0, self.conf_threshold - 0.05)
                    print(f"置信度阈值: {self.conf_threshold:.2f}")
                elif key == 81:  # 左箭头
                    self.offset_x -= 5
                    print(f"X偏移: {self.offset_x}")
                elif key == 83:  # 右箭头
                    self.offset_x += 5
                    print(f"X偏移: {self.offset_x}")
                elif key == 82:  # 上箭头
                    self.offset_y -= 5
                    print(f"Y偏移: {self.offset_y}")
                elif key == 84:  # 下箭头
                    self.offset_y += 5
                    print(f"Y偏移: {self.offset_y}")
                elif key == ord('s'):  # 保存
                    self.save_frame(annotated, stats)
        
        finally:
            cv2.destroyAllWindows()
            print("\n✅ 调试结束")
            print(f"\n最终参数:")
            print(f"  OCR_PIXEL_OFFSET_X = {self.offset_x}")
            print(f"  OCR_PIXEL_OFFSET_Y = {self.offset_y}")
            print(f"  OCR_CONF = {self.conf_threshold:.2f}")


if __name__ == "__main__":
    debugger = OCRDebugger()
    debugger.run()
