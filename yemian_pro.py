import pyrealsense2 as rs
import numpy as np
import cv2

# 瓶子总容量（ml）—— 你可以根据实际实验瓶设定
BOTTLE_VOLUME = 1000.0  

def detect_bottle_contour(frame):
    """检测瓶子轮廓并返回最大轮廓"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 50, 150)

    # 形态学操作：闭运算连接边缘
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 假设瓶子是最大轮廓
    c = max(contours, key=cv2.contourArea)
    return c

def detect_liquid_level(frame, contour):
    """检测液面水平线"""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)  # 填充瓶子区域

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    masked = cv2.bitwise_and(gray, gray, mask=mask)

    edges = cv2.Canny(masked, 50, 150)

    # 在瓶子范围内做水平投影
    projection = np.sum(edges, axis=1)
    if np.max(projection) == 0:
        return None

    liquid_row = np.argmax(projection)
    return liquid_row

def main():
    # === 初始化 RealSense ===
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            frame = np.asanyarray(color_frame.get_data())

            # 1. 检测瓶子轮廓
            contour = detect_bottle_contour(frame)
            if contour is None:
                cv2.putText(frame, "No bottle detected",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Bottle Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # 绘制瓶子轮廓（蓝色线条）
            cv2.drawContours(frame, [contour], -1, (255, 0, 0), 2)

            # 获取瓶子的外接矩形，便于计算高度
            x, y, w, h = cv2.boundingRect(contour)

            # 2. 检测液面
            liquid_row = detect_liquid_level(frame, contour)
            if liquid_row is not None:
                # 画红色液面线
                cv2.line(frame, (x, liquid_row), (x + w, liquid_row), (0, 0, 255), 2)
                cv2.putText(frame, "Liquid", (x + w + 10, liquid_row),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # 3. 百分比容积估算（简化为直筒）
                total_height = h
                liquid_height = (y + h) - liquid_row
                percentage = (liquid_height / total_height) * 100
                est_volume = (percentage / 100.0) * BOTTLE_VOLUME

                # 显示百分比和容量
                cv2.putText(frame, f"Volume: {percentage:.1f}% ({est_volume:.1f} ml)",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 显示结果
            cv2.imshow("Bottle Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
