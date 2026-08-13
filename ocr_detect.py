#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
from paddleocr import PaddleOCR


class OcrTargetDetector:
    """
    简单的 OCR 目标检测封装：
      - 初始化时创建 PaddleOCR 实例
      - 提供 get_target_uv() 方法：根据目标文字返回中心像素坐标和标注图
    """

    def __init__(self,
                 lang: str = "en",
                 use_gpu: bool = False,
                 base_conf_threshold: float = 0.5):
        """
        :param lang:       PaddleOCR 语言
        :param use_gpu:    是否使用 GPU
        :param base_conf_threshold: 默认置信度阈值
        """
        # 新版 PaddleOCR 使用 device 参数代替 use_gpu
        device = "gpu" if use_gpu else "cpu"
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            device=device,
            lang=lang
        )
        self.base_conf_threshold = base_conf_threshold

    def get_target_uv(self, image, target_label: str,
                    conf_threshold: float = None):
        """
        在一张图像中查找指定文字区域，返回 (u, v, annotated_img)

        :param image:          BGR 图像 (np.ndarray)
        :param target_label:   目标文字（完全匹配）
        :param conf_threshold: 置信度阈值；若为 None 则使用初始化时的 base_conf_threshold
        :return: (targets, annotated)
                - targets: (u, v)，若未检测到则为 (None, None)
                - annotated: 只绘制"目标标签"的标注图（带置信度）
        """
        if conf_threshold is None:
            conf_threshold = self.base_conf_threshold

        try:
            results = self.ocr.ocr(image)
        except Exception as e:
            print(f"❌ OCR 执行异常: {e}")
            return (None, None), image

        # 调试：打印原始 OCR 返回结果
        # print(f"🔍 OCR 原始返回: {type(results)}")

        if not results:
            print("⚠️ OCR 未识别到任何文字区域")
            return (None, None), image

        annotated = image.copy()

        # 🔍 先统计所有命中的候选框，选置信度最高的那一个
        best_candidate = None  # (box, text, conf, u, v)
        best_conf = -1.0

        try:
            # 新版 PaddleOCR 返回格式: [{'rec_texts': [...], 'rec_scores': [...], 'rec_polys': [...]}]
            for page_result in results:
                # 处理新版格式（字典）
                if isinstance(page_result, dict):
                    rec_texts = page_result.get('rec_texts', [])
                    rec_scores = page_result.get('rec_scores', [])
                    rec_polys = page_result.get('rec_polys', [])
                    
                    for i, (text, conf) in enumerate(zip(rec_texts, rec_scores)):
                        box = rec_polys[i] if i < len(rec_polys) else None
                        
                        # 调试：打印所有识别到的文字
                        print(f"  📝 识别到: '{text}' (置信度: {conf:.2f})")
                        
                        if conf is None or conf < conf_threshold:
                            continue

                        # 使用包含匹配（忽略大小写）
                        if target_label.upper() not in text.strip().upper():
                            continue

                        # 计算当前框中心
                        if box is not None and len(box) >= 4:
                            # 方法1: 使用最小外接矩形的中心（更准确）
                            pts = np.array(box, dtype=np.float32)
                            rect = cv2.minAreaRect(pts)  # 获取旋转矩形
                            center = rect[0]  # 矩形中心
                            u = int(center[0])
                            v = int(center[1])
                            
                            # 方法2（备选）: 使用边界框的中心
                            # xs = [pt[0] for pt in box]
                            # ys = [pt[1] for pt in box]
                            # u = int((min(xs) + max(xs)) / 2)  # X方向中点
                            # v = int((min(ys) + max(ys)) / 2)  # Y方向中点
                        else:
                            continue

                        # 更新最佳候选（按置信度最大）
                        if conf > best_conf:
                            best_conf = conf
                            best_candidate = (box, text, conf, u, v)
                
                # 兼容旧版格式（列表）
                elif isinstance(page_result, list):
                    for item in page_result:
                        if not isinstance(item, (list, tuple)) or len(item) != 2:
                            continue
                        box, (text, conf) = item
                        print(f"  📝 识别到: '{text}' (置信度: {conf:.2f})")
                        
                        if conf is None or conf < conf_threshold:
                            continue
                        if target_label.upper() not in text.strip().upper():
                            continue
                        
                        xs = [pt[0] for pt in box]
                        ys = [pt[1] for pt in box]
                        u = int(sum(xs) / len(xs))
                        v = int(sum(ys) / len(ys))
                        
                        if conf > best_conf:
                            best_conf = conf
                            best_candidate = (box, text, conf, u, v)

        except Exception as e:
            print(f"⚠️ 解析 OCR 结果异常: {e}")
            return (None, None), image

        # 🧾 根据 best_candidate 决定返回与绘制
        if best_candidate is None:
            print("⚠️ 目标标签未检测到")
            return (None, None), image

        box, text, conf, u, v = best_candidate

        # ✅ 只绘制目标标签框（绿色）
        pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
        color = (0, 255, 0)
        cv2.polylines(annotated, [pts], isClosed=True,
                    color=color, thickness=2)

        # 🔢 把文本 + 置信度一起画上去，例如：ZSY(0.93)
        label = f"{text}({conf:.2f})"
        cv2.putText(annotated, label,
                    (int(box[0][0]), int(box[0][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2)

        # 标记中心点
        cv2.circle(annotated, (u, v), 5, (0, 0, 255), -1)

        targets = (u, v)
        return targets, annotated

