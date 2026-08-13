# touming_test_fixed_view.py
# -*- coding: utf-8 -*-
import cv2
import numpy as np

# -------- RealSense 支持（可选） ----------
try:
    import pyrealsense2 as rs
    HAS_RS = True
except Exception:
    HAS_RS = False

# 目标统一分辨率（图像固定显示为这个大小）
TARGET_W, TARGET_H = 640, 480

# 初始参数
BOTTLE_VOLUME = 1000.0
INIT_TOP, INIT_BOTTOM = 230, 360
INIT_LEFT, INIT_RIGHT = 280, 380
INIT_S_TH = 80
INIT_FILL_P = 40
INIT_X_MARGIN = 6

# ========== 工具 ==========
def resize_to_640x480(img):
    if img is None: return None
    if img.shape[1] == TARGET_W and img.shape[0] == TARGET_H:
        return img
    return cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

def ensure_roi_valid(top, bottom, left, right):
    top    = int(np.clip(top,    0, TARGET_H - 1))
    bottom = int(np.clip(bottom, 0, TARGET_H - 1))
    left   = int(np.clip(left,   0, TARGET_W - 1))
    right  = int(np.clip(right,  0, TARGET_W - 1))
    if top > bottom: top, bottom = bottom, top
    if left > right: left, right = right, left
    if bottom - top < 2:  bottom = min(TARGET_H - 1, top + 2)
    if right  - left < 2: right  = min(TARGET_W - 1, left + 2)
    return top, bottom, left, right

# ========== 输入源 ==========
class ImageSource:
    def __init__(self, path): self.path = path; self.img=None; self._ok=False
    def start(self):
        img = cv2.imread(self.path)
        if img is None: raise RuntimeError(f"无法读取图片：{self.path}")
        self.img = resize_to_640x480(img); self._ok=True; return True
    def read(self):  return None if not self._ok else self.img.copy()
    def stop(self):  self._ok=False
    def is_opened(self): return self._ok

class WebcamSource:
    def __init__(self, index=0, width=TARGET_W, height=TARGET_H, fps=30):
        self.index=index; self.width=width; self.height=height; self.fps=fps; self.cap=None
    def start(self):
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(self.index, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                self.cap = cap; return True
        raise RuntimeError(f"无法打开摄像头 {self.index}")
    def read(self):
        if self.cap is None or not self.cap.isOpened(): return None
        ok, frame = self.cap.read()
        return resize_to_640x480(frame) if ok else None
    def stop(self): 
        if self.cap is not None: self.cap.release()
        self.cap=None
    def is_opened(self): return self.cap is not None and self.cap.isOpened()

class RealSenseSource:
    def __init__(self, width=TARGET_W, height=TARGET_H, fps=30):
        self.width=width; self.height=height; self.fps=fps
        self.pipeline=None; self.config=None; self.started=False
    def start(self):
        if not HAS_RS: raise RuntimeError("未安装 pyrealsense2")
        self.pipeline = rs.pipeline(); self.config = rs.config()
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.pipeline.start(self.config); self.started=True; return True
    def read(self):
        if not self.started: return None
        frames = self.pipeline.wait_for_frames()
        color = frames.get_color_frame()
        if not color: return None
        img = np.asanyarray(color.get_data())
        return resize_to_640x480(img)
    def stop(self):
        if self.started: self.pipeline.stop()
        self.started=False
    def is_opened(self): return self.started

# ========== 检测 ==========
def detect_liquid_by_hsv(frame, s_th, fill_ratio_thresh, *, x_margin=6):
    """
    改进版：小ROI放大处理 + 上下左右自适应边带剔除 + 自适应形态学核
    返回：百分比、估算体积、液面行号（整帧坐标）、用于显示的 ROI 二值图(原尺寸)
    """
    # HSV 的 S 通道做分割
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]

    # 只看瓶子 ROI

    h_top, h_bot = INIT_TOP, INIT_BOTTOM
    w_left, w_right = INIT_LEFT, INIT_RIGHT
    roi_S = S[h_top:h_bot, w_left:w_right]
    if roi_S.size == 0:
        # ROI 非法时直接返回空
        return 0.0, 0.0, h_bot, np.zeros((1, 1), np.uint8)

    h, w = roi_S.shape

    # ---------- 1) 小ROI放大到更“细腻”的分辨率 ----------
    MIN_SIDE = 120  # 目标最短边
    scale = 1.0
    if min(h, w) < 80:
        scale = max(2.0, float(MIN_SIDE) / float(min(h, w)))
    if scale > 1.0:
        roi_proc = cv2.resize(roi_S, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    else:
        roi_proc = roi_S

    hp, wp = roi_proc.shape

    # ---------- 2) 阈值二值化（沿用你的 s_th）+ 自适应形态学 ----------
    _, mask = cv2.threshold(roi_proc, s_th, 255, cv2.THRESH_BINARY)

    # 自适应核：随尺寸变化；并轻微平滑
    kx = max(3, int(round(wp / 80)))   # 宽越大核越大
    ky = max(3, int(round(hp / 120)))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (kx | 1, ky | 1))  # 奇数核
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    # ---------- 3) 上下左右都剔边：避免粘在玻璃边缘 ----------
    # x_margin：你原有的，改为随缩放同步放大
    xm = int(round(x_margin * scale))
    xm = max(2, min(xm, wp // 4))  # 保护：最多裁去宽度的1/4

    # y_margin：按比例自适应（2% 高度）
    ym = max(2, int(round(0.02 * hp)))
    ym = min(ym, hp // 4)

    xl, xr = xm, max(xm, wp - xm)
    yt, yb = ym, max(ym, hp - ym)
    if xl >= xr or yt >= yb:
        # 核心带为空，直接认为无液体
        mask_disp = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if scale > 1.0 else mask
        return 0.0, 0.0, h_bot, mask_disp

    core = mask[yt:yb, xl:xr]

    # ---------- 4) 逐行填充比例，从底向上找液面 ----------
    row_fill = np.mean(core > 0, axis=1)  # 0~1
    filled = row_fill > float(fill_ratio_thresh)  # 仍使用滑条阈值

    i = core.shape[0] - 1
    while i >= 0 and not filled[i]:
        i -= 1
    if i < 0:
        # 未检测到液体
        mask_disp = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if scale > 1.0 else mask
        return 0.0, 0.0, h_bot, mask_disp

    while i >= 0 and filled[i]:
        i -= 1
    # 液面在核心带内的行号（放大坐标系）
    liquid_top_idx_scaled = yt + (i + 1)

    # 把放大坐标映射回原ROI行号/整帧行号
    liquid_top_idx = int(round(liquid_top_idx_scaled / scale))
    liquid_row = h_top + np.clip(liquid_top_idx, 0, h - 1)

    total_h = (h_bot - h_top)
    liquid_h = max(0, (h_bot - liquid_row))
    percentage = (liquid_h / total_h) * 100.0
    est_volume = (percentage / 100.0) * BOTTLE_VOLUME

    # 用于显示的二值图，按原 ROI 尺寸返回
    mask_disp = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) if scale > 1.0 else mask
    return percentage, est_volume, liquid_row, mask_disp

# ========== 主程序 ==========
def main():
    IMAGE_PATH = "test.jpg"

    # 先尝试图片源
    try:
        src = ImageSource(IMAGE_PATH); src.start(); mode = "image"
    except Exception as e:
        print("图片源失败：", e)
        try:
            src = WebcamSource(0); src.start(); mode = "webcam"
        except Exception as e2:
            if HAS_RS:
                try:
                    src = RealSenseSource(); src.start(); mode = "realsense"
                except Exception as e3:
                    print("RealSense 失败：", e3); return
            else:
                print("没有可用输入源"); return

    print("运行中：1=图片  2=USB摄像头  3=RealSense  q/ESC=退出")
    print("当前模式：", mode)

    # 窗口：一个“控制”，一个“预览”(640×480)
    CTRL_WIN = "Bottle Controls"
    VIEW_WIN = "Bottle View (640x480)"
    ROI_WIN  = "Binary ROI"

    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)    # 只放滑条
    cv2.namedWindow(VIEW_WIN, cv2.WINDOW_AUTOSIZE)  # 预览严格跟随图像大小
    cv2.namedWindow(ROI_WIN,  cv2.WINDOW_AUTOSIZE)

    # 滑条放在 CTRL_WIN
    cv2.createTrackbar("S_th",     CTRL_WIN, INIT_S_TH,   255, lambda x: None)
    cv2.createTrackbar("Fill%",    CTRL_WIN, INIT_FILL_P, 100, lambda x: None)
    cv2.createTrackbar("Top",      CTRL_WIN, INIT_TOP,    TARGET_H-1, lambda x: None)
    cv2.createTrackbar("Bottom",   CTRL_WIN, INIT_BOTTOM, TARGET_H-1, lambda x: None)
    cv2.createTrackbar("Left",     CTRL_WIN, INIT_LEFT,   TARGET_W-1, lambda x: None)
    cv2.createTrackbar("Right",    CTRL_WIN, INIT_RIGHT,  TARGET_W-1, lambda x: None)
    cv2.createTrackbar("x_margin", CTRL_WIN, INIT_X_MARGIN, 50, lambda x: None)

    while True:
        frame = src.read()
        if frame is None:
            key = cv2.waitKey(10) & 0xFF
            if key in (ord('q'), 27): break
            continue

        # 读滑条
        s_th   = cv2.getTrackbarPos("S_th",   CTRL_WIN)
        fillp  = cv2.getTrackbarPos("Fill%",  CTRL_WIN) / 100.0
        top    = cv2.getTrackbarPos("Top",    CTRL_WIN)
        bottom = cv2.getTrackbarPos("Bottom", CTRL_WIN)
        left   = cv2.getTrackbarPos("Left",   CTRL_WIN)
        right  = cv2.getTrackbarPos("Right",  CTRL_WIN)
        xmg    = cv2.getTrackbarPos("x_margin", CTRL_WIN)
        top, bottom, left, right = ensure_roi_valid(top, bottom, left, right)

        # 检测
        pct, vol, y_line, roi_bin = detect_liquid_by_hsv(frame, s_th, fillp, x_margin=xmg)
        # 画框与文本（在 640×480 的 frame 上）
        cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2)
        cv2.putText(frame, "Top",    (left+5, max(0, top-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
        cv2.putText(frame, "Bottom", (left+5, min(TARGET_H-5, bottom+22)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
        cv2.line(frame, (left, y_line), (right, y_line), (0,0,255), 2)
        cv2.putText(frame, "Liquid", (right+10, y_line), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        cv2.putText(frame, f"Mode: {mode}", (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
        cv2.putText(frame, f"Volume: {pct:.1f}% ({vol:.1f} ml)", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,0), 3)

        # 显示——预览窗口大小即 640×480（不会被滑条撑大）
        cv2.imshow(VIEW_WIN, frame)
        cv2.imshow(ROI_WIN, roi_bin)

        # 键盘切换输入源
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        if key == ord('1'):
            try:
                src.stop(); src = ImageSource("test.jpg"); src.start(); mode = "image"
                print("切到 image")
            except Exception as e:
                print("切到 image 失败：", e)
        if key == ord('2'):
            try:
                src.stop(); src = WebcamSource(0); src.start(); mode = "webcam"
                print("切到 webcam")
            except Exception as e:
                print("切到 webcam 失败：", e)
        if key == ord('3') and HAS_RS:
            try:
                src.stop(); src = RealSenseSource(); src.start(); mode = "realsense"
                print("切到 realsense")
            except Exception as e:
                print("切到 realsense 失败：", e)

    try: src.stop()
    except Exception: pass
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
