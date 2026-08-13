import pyrealsense2 as rs
import numpy as np
import cv2

# === 手动框（像你现在的标定） ===
BOTTLE_VOLUME = 1000.0
BOTTLE_TOP    = 230
BOTTLE_BOTTOM = 360
BOTTLE_LEFT   = 280
BOTTLE_RIGHT  = 380

# 初值：S通道阈值 与 行填充比例阈值（%）
INIT_S_TH   = 80
INIT_FILL_P = 40   # 一行里液体像素占比，超过这个才算“液体”

def nothing(x): pass

def detect_liquid_by_hsv(frame, s_th, fill_ratio_thresh, x_margin=6):
    """
    基于HSV饱和度的液面检测：
    1) ROI内取S通道做阈值(> s_th)
    2) 形态学开闭去噪
    3) 逐行统计液体像素占比，从底部向上找到连续液体区的上边界
    """
    # 灰度仅用于展示用，不参与分割
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]

    # 只看瓶子ROI
    roi_S = S[BOTTLE_TOP:BOTTLE_BOTTOM, BOTTLE_LEFT:BOTTLE_RIGHT]

    # 阈值 -> 二值掩膜（只显示ROI这张图）
    _, roi_mask = cv2.threshold(roi_S, s_th, 255, cv2.THRESH_BINARY)

    # 形态学去噪（可按需要微调）
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, k, iterations=1)
    roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, k, iterations=1)

    # 避开两侧玻璃边缘造成的高亮/反光，取中间带
    h, w = roi_mask.shape
    xl = max(0, x_margin)
    xr = w - x_margin
    core = roi_mask[:, xl:xr]

    # 逐行填充比例（0~1）
    row_fill = np.mean(core > 0, axis=1)

    # 从底部向上找连续液体区的上边界
    filled = row_fill > fill_ratio_thresh
    i = h - 1
    # 先跳过底部可能的非液体（反光/台面颜色）
    while i >= 0 and not filled[i]:
        i -= 1
    if i < 0:
        # 没有检测到液体
        liquid_row = BOTTLE_BOTTOM
        percentage = 0.0
        est_volume = 0.0
        return percentage, est_volume, liquid_row, roi_mask

    # 现在 i 在最底部的液体行，向上走到“变为非液体”的那一行
    while i >= 0 and filled[i]:
        i -= 1
    liquid_top_idx = i + 1   # ROI 内的行号
    liquid_row = BOTTLE_TOP + liquid_top_idx  # 映射回整帧坐标

    total_h = (BOTTLE_BOTTOM - BOTTLE_TOP)
    liquid_h = (BOTTLE_BOTTOM - liquid_row)
    percentage = (liquid_h / total_h) * 100.0
    est_volume = (percentage / 100.0) * BOTTLE_VOLUME

    return percentage, est_volume, liquid_row, roi_mask

def main():
    # RealSense
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)

    # 主窗口 + 滑动条
    cv2.namedWindow("Bottle Estimation")
    cv2.createTrackbar("S_th",   "Bottle Estimation", INIT_S_TH,   255, nothing)
    cv2.createTrackbar("Fill%",  "Bottle Estimation", INIT_FILL_P, 100, nothing)  # 0~100%

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            frame = np.asanyarray(color_frame.get_data())

            # 读滑动条参数
            s_th  = cv2.getTrackbarPos("S_th",  "Bottle Estimation")
            fillp = cv2.getTrackbarPos("Fill%", "Bottle Estimation") / 100.0

            # 检测液面（返回ROI的二值图用于显示）
            percentage, est_volume, liquid_row, roi_binary = detect_liquid_by_hsv(
                frame, s_th, fillp, x_margin=6
            )

            # 画框与标注
            cv2.rectangle(frame, (BOTTLE_LEFT, BOTTLE_TOP), (BOTTLE_RIGHT, BOTTLE_BOTTOM), (255, 0, 0), 2)
            cv2.putText(frame, "Top",    (BOTTLE_LEFT + 5, BOTTLE_TOP - 10),   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
            cv2.putText(frame, "Bottom", (BOTTLE_LEFT + 5, BOTTLE_BOTTOM + 25),cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

            # 液面红线
            cv2.line(frame, (BOTTLE_LEFT, liquid_row), (BOTTLE_RIGHT, liquid_row), (0, 0, 255), 2)
            cv2.putText(frame, "Liquid", (BOTTLE_RIGHT + 10, liquid_row), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

            # 容量显示（大号字好看）
            cv2.putText(frame, f"Volume: {percentage:.1f}% ({est_volume:.1f} ml)",
                        (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0,255,0), 3)

            # 只显示 ROI 的二值图（液体掩膜）
            cv2.imshow("Bottle Estimation", frame)
            cv2.imshow("Binary ROI", roi_binary)

            if cv2.waitKey(1) & 0xFF == 'q':
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
