# OCR Grasping

基于 OCR、Intel RealSense 深度相机和睿尔曼机械臂的视觉抓取实验项目。程序从彩色图像中识别目标字符，结合深度信息计算目标三维坐标，再通过手眼标定参数将相机坐标转换为机械臂基座坐标并执行运动。

## 主要模块

- `ZSY1128.py`：英文字符识别与定位主流程，默认目标为 `Z`。
- `zz1210.py`：中文目标识别及完整抓取流程示例。
- `D435_rgb_depth.py`：RealSense 彩色/深度帧对齐与三维坐标计算。
- `ocr_detect.py`：PaddleOCR 封装与目标字符筛选。
- `convert.py`、`calibrate_hand_eye.py`：相机坐标转换和手眼标定。
- `robotic_arm.py`、`rm_control.py`：机械臂厂商 SDK 封装及高层控制。
- `libs/`：Windows、Linux x86 和 Linux ARM 平台的原生 SDK 库。
- `test_*.py`、`ocr_debug_tool.py`：机械臂、相机、坐标转换和 OCR 诊断脚本。

## 环境要求

- Python 3.9 或更高版本
- Intel RealSense D435 系列相机及对应驱动
- 可访问的睿尔曼机械臂控制器
- Windows 64 位、Windows 32 位、Linux x86_64 或 Linux ARM 环境

创建虚拟环境并安装 Python 依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy scipy opencv-python paddleocr paddlepaddle pyrealsense2
```

Linux/macOS 请使用 `source .venv/bin/activate` 激活环境。项目未提供锁定版本的依赖文件；部署时建议记录验证过的依赖版本。

## 配置与运行

运行前检查入口脚本顶部的配置参数：

- `ARM_IP`：机械臂控制器地址，当前默认值为 `192.168.10.18`。
- `TARGET_LABEL`、`LANG`、`OCR_CONF`：识别目标、语言和置信度阈值。
- `pose_init`、速度、夹爪和偏移参数：必须依据现场设备和标定结果设置。

先执行语法检查：

```powershell
python -m compileall .
```

确认相机、机械臂、工作坐标系和工具坐标系正确后运行：

```powershell
python ZSY1128.py
```

OpenCV 窗口中按 `q` 或 `Esc` 可退出。常用诊断命令：

```powershell
python test_camera_depth.py
python test_coordinate_transform.py
python test_arm_control.py
python ocr_debug_tool.py
```

## 安全提示

部分测试脚本会直接连接并移动机械臂。首次运行或修改标定、位姿、速度、坐标系后，请降低速度，清空工作区，确认急停可用，并由操作人员全程监控。不要在未连接真实设备时把硬件诊断结果视为通过。

## 开发说明

当前测试以交互式诊断脚本为主，尚未配置自动化测试框架。贡献代码前请阅读 [`AGENTS.md`](AGENTS.md)，保持硬件访问集中在现有适配模块，并在提交说明中记录测试平台、设备型号和执行过的命令。
