# Repository Guidelines

## Project Structure & Module Organization

This repository is a script-oriented Python project for OCR-guided robotic grasping. Core hardware adapters live at the repository root: `D435_rgb_depth.py` controls the Intel RealSense camera, `robotic_arm.py` wraps the vendor SDK, and `rm_control.py` provides higher-level arm operations. OCR and coordinate conversion are implemented in `ocr_detect.py`, `convert.py`, and `calibrate_hand_eye.py`. Workflow entry points include `ZSY1128.py`, `ZSH.py`, and `zz1210.py`. Manual diagnostic scripts follow the `test_*.py` pattern. Native vendor libraries are stored under `libs/{win_32,win_64,linux_arm,linux_x86}`; keep platform binaries in their existing directories.

## Build, Test, and Development Commands

There is no packaging or build system. Create an isolated environment and install the runtime dependencies manually:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy scipy opencv-python paddleocr paddlepaddle pyrealsense2
```

Use `python -m compileall .` for a fast syntax check. Run the main workflow with `python ZSY1128.py`. Run focused diagnostics with commands such as `python test_coordinate_transform.py` or `python test_camera_depth.py`. Most scripts require connected hardware and may open interactive OpenCV windows.

## Coding Style & Naming Conventions

Use four-space indentation and UTF-8 source files. Follow PEP 8 where practical: `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for calibration constants. Keep hardware access behind the existing adapter modules instead of duplicating SDK calls. Add short comments for coordinate frames, units, and safety-critical motion values. No formatter or linter is configured, so keep unrelated formatting out of focused changes.

## Testing Guidelines

Tests are currently executable diagnostic scripts rather than an automated pytest suite, and no coverage threshold is defined. Name new diagnostics `test_<feature>.py`. Separate calculations that can run offline from tests that move the robot. Before hardware testing, perform a syntax check, verify IP addresses and calibration values, clear the work area, and use conservative speeds.

## Commit & Pull Request Guidelines

History currently contains only `Initial commit`; use concise, imperative messages such as `Fix depth sampling near image edges`. Keep commits scoped to one behavior. Pull requests should explain the change, list commands run, identify tested hardware and OS, and note calibration or safety implications. Include screenshots or relevant logs for OCR and camera-output changes, and link the associated issue when available.
