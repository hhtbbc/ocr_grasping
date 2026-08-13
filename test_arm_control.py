#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂控制测试脚本
功能：
1. 连接机械臂
2. 用户输入初始位姿进行初始化
3. 测试基本运动功能
4. 测试夹爪功能
"""

import time
import rm_control as rm
from robotic_arm import RML63_I


def print_banner():
    """打印欢迎信息"""
    print("=" * 70)
    print(" " * 20 + "机械臂控制测试程序")
    print("=" * 70)
    print()


def get_user_pose():
    """获取用户输入的初始位姿"""
    print("请输入机械臂初始位姿（单位：米和度）")
    print("提示：输入格式为 6 个数值，用空格分隔")
    print("      X Y Z RX RY RZ")
    print("示例：-0.0000 0.1379 0.4033 180 60 -90")
    print()
    
    while True:
        try:
            user_input = input("请输入初始位姿 (或按回车使用默认值): ").strip()
            
            if user_input == "":
                # 使用默认值
                pose = [-0.0000, 0.1379, 0.4033, 3.141, 1.047, -1.57]
                print(f"使用默认位姿: {pose}")
                print(f"  位置(米): X={pose[0]:.4f}, Y={pose[1]:.4f}, Z={pose[2]:.4f}")
                print(f"  姿态(弧度): RX={pose[3]:.4f}, RY={pose[4]:.4f}, RZ={pose[5]:.4f}")
                return pose
            
            # 解析用户输入
            values = user_input.split()
            if len(values) != 6:
                print("❌ 错误：需要输入 6 个数值！请重新输入。\n")
                continue
            
            # 转换为浮点数
            x, y, z, rx, ry, rz = [float(v) for v in values]
            
            # 检查角度是否为度数（如果大于6.28，认为是度数）
            import math
            if abs(rx) > 6.28 or abs(ry) > 6.28 or abs(rz) > 6.28:
                print("检测到角度为度数，自动转换为弧度...")
                rx = math.radians(rx)
                ry = math.radians(ry)
                rz = math.radians(rz)
            
            pose = [x, y, z, rx, ry, rz]
            print(f"✓ 设置位姿: {pose}")
            print(f"  位置(米): X={pose[0]:.4f}, Y={pose[1]:.4f}, Z={pose[2]:.4f}")
            print(f"  姿态(弧度): RX={pose[3]:.4f}, RY={pose[4]:.4f}, RZ={pose[5]:.4f}")
            
            # 确认
            confirm = input("确认使用此位姿？(y/n): ").strip().lower()
            if confirm in ['y', 'yes', '']:
                return pose
            else:
                print("重新输入...\n")
                
        except ValueError:
            print("❌ 错误：输入格式不正确，请输入数字！\n")
        except Exception as e:
            print(f"❌ 错误：{e}\n")


def test_arm_connection(arm_ip="192.168.10.18"):
    """测试机械臂连接"""
    print("\n" + "-" * 70)
    print("步骤 1: 测试机械臂连接")
    print("-" * 70)
    
    try:
        print(f"正在连接机械臂 (IP: {arm_ip})...")
        arm = rm.RobotArmController(ip_address=arm_ip, model=RML63_I)
        print("✓ 机械臂连接成功！")
        return arm
    except Exception as e:
        print(f"❌ 连接失败：{e}")
        return None


def test_arm_initialization(arm, init_pose):
    """测试机械臂初始化"""
    print("\n" + "-" * 70)
    print("步骤 2: 初始化机械臂")
    print("-" * 70)
    
    try:
        print("正在初始化机械臂...")
        print("  - 使能关节")
        print("  - 移动到初始位姿")
        print("  - 释放夹爪")
        
        arm.init_arm(
            pose=init_pose,
            v=25,                    # 速度 25%
            r=5,                     # 交融半径
            speed_gripper=500,       # 夹爪速度
            height_lift=None,        # 不使用升降机
            block=True,              # 阻塞等待完成
            timeout=30
        )
        
        print("✓ 初始化完成！")
        return True
        
    except Exception as e:
        print(f"❌ 初始化失败：{e}")
        return False


def test_get_current_pose(arm):
    """测试获取当前位姿"""
    print("\n" + "-" * 70)
    print("步骤 3: 读取当前位姿")
    print("-" * 70)
    
    try:
        current_state = arm.robot.Get_Current_Arm_State()
        pose = current_state.Pose
        
        print("当前机械臂位姿：")
        print(f"  位置(米): X={pose.position.x:.4f}, Y={pose.position.y:.4f}, Z={pose.position.z:.4f}")
        print(f"  姿态(弧度): RX={pose.euler.rx:.4f}, RY={pose.euler.ry:.4f}, RZ={pose.euler.rz:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 读取失败：{e}")
        return False


def test_gripper(arm):
    """测试夹爪功能"""
    print("\n" + "-" * 70)
    print("步骤 4: 测试夹爪")
    print("-" * 70)
    
    try:
        print("1. 夹爪释放（张开）...")
        arm.robot.Set_Gripper_Release(500, True, 10)
        time.sleep(2)
        print("   ✓ 夹爪已张开")
        
        print("2. 夹爪抓取（闭合）...")
        arm.robot.Set_Gripper_Pick_On(500, True, 10)
        time.sleep(2)
        print("   ✓ 夹爪已闭合")
        
        print("3. 夹爪释放（复位）...")
        arm.robot.Set_Gripper_Release(500, True, 10)
        time.sleep(1)
        print("   ✓ 夹爪已复位")
        
        print("✓ 夹爪测试完成！")
        return True
        
    except Exception as e:
        print(f"❌ 夹爪测试失败：{e}")
        return False


def test_simple_movement(arm):
    """测试简单移动"""
    print("\n" + "-" * 70)
    print("步骤 5: 测试简单移动")
    print("-" * 70)
    
    try:
        # 获取当前位姿
        current_state = arm.robot.Get_Current_Arm_State()
        pose = current_state.Pose
        current_pos = [
            pose.position.x, 
            pose.position.y, 
            pose.position.z,
            pose.euler.rx,
            pose.euler.ry,
            pose.euler.rz
        ]
        
        print("1. 向上移动 5cm...")
        target_pos = current_pos.copy()
        target_pos[2] += 0.05  # Z方向 +5cm
        arm.robot.Movej_P_Cmd(target_pos, v=20, r=0, trajectory_connect=0, block=True)
        time.sleep(1)
        print("   ✓ 完成")
        
        print("2. 向右移动 5cm...")
        target_pos[0] += 0.05  # X方向 +5cm
        arm.robot.Movej_P_Cmd(target_pos, v=20, r=0, trajectory_connect=0, block=True)
        time.sleep(1)
        print("   ✓ 完成")
        
        print("3. 返回初始位置...")
        arm.robot.Movej_P_Cmd(current_pos, v=20, r=0, trajectory_connect=0, block=True)
        time.sleep(1)
        print("   ✓ 完成")
        
        print("✓ 移动测试完成！")
        return True
        
    except Exception as e:
        print(f"❌ 移动测试失败：{e}")
        return False


def interactive_mode(arm):
    """交互式控制模式"""
    print("\n" + "=" * 70)
    print(" " * 20 + "交互式控制模式")
    print("=" * 70)
    print("\n可用命令：")
    print("  1. pose    - 查看当前位姿")
    print("  2. open    - 打开夹爪")
    print("  3. close   - 关闭夹爪")
    print("  4. up      - 向上移动 2cm")
    print("  5. down    - 向下移动 2cm")
    print("  6. left    - 向左移动 2cm")
    print("  7. right   - 向右移动 2cm")
    print("  8. forward - 向前移动 2cm")
    print("  9. back    - 向后移动 2cm")
    print("  0. quit    - 退出程序")
    print()
    
    while True:
        try:
            cmd = input("请输入命令 (输入help查看帮助): ").strip().lower()
            
            if cmd in ['q', 'quit', 'exit', '0']:
                print("退出交互模式...")
                break
                
            elif cmd == 'help':
                print("\n命令列表:")
                print("  pose, open, close, up, down, left, right, forward, back, quit")
                
            elif cmd == 'pose':
                current_state = arm.robot.Get_Current_Arm_State()
                pose = current_state.Pose
                print(f"位置: X={pose.position.x:.4f}, Y={pose.position.y:.4f}, Z={pose.position.z:.4f}")
                print(f"姿态: RX={pose.euler.rx:.4f}, RY={pose.euler.ry:.4f}, RZ={pose.euler.rz:.4f}")
                
            elif cmd == 'open':
                print("打开夹爪...")
                arm.robot.Set_Gripper_Release(500, True, 10)
                print("✓ 完成")
                
            elif cmd == 'close':
                print("关闭夹爪...")
                arm.robot.Set_Gripper_Pick_On(500, True, 10)
                print("✓ 完成")
                
            elif cmd in ['up', 'down', 'left', 'right', 'forward', 'back']:
                current_state = arm.robot.Get_Current_Arm_State()
                pose = current_state.Pose
                target = [
                    pose.position.x, pose.position.y, pose.position.z,
                    pose.euler.rx, pose.euler.ry, pose.euler.rz
                ]
                
                delta = 0.02  # 2cm
                if cmd == 'up':
                    target[2] += delta
                    print("向上移动 2cm...")
                elif cmd == 'down':
                    target[2] -= delta
                    print("向下移动 2cm...")
                elif cmd == 'left':
                    target[0] -= delta
                    print("向左移动 2cm...")
                elif cmd == 'right':
                    target[0] += delta
                    print("向右移动 2cm...")
                elif cmd == 'forward':
                    target[1] += delta
                    print("向前移动 2cm...")
                elif cmd == 'back':
                    target[1] -= delta
                    print("向后移动 2cm...")
                
                arm.robot.Movej_P_Cmd(target, v=20, r=0, trajectory_connect=0, block=True)
                print("✓ 完成")
                
            else:
                print(f"未知命令: {cmd}，输入 help 查看帮助")
                
        except KeyboardInterrupt:
            print("\n\n收到中断信号，退出...")
            break
        except Exception as e:
            print(f"❌ 错误：{e}")


def main():
    """主函数"""
    print_banner()
    
    # 获取用户输入的初始位姿
    init_pose = get_user_pose()
    
    # 测试连接
    arm = test_arm_connection(arm_ip="192.168.10.18")
    if arm is None:
        print("\n程序终止。")
        return
    
    # 初始化
    if not test_arm_initialization(arm, init_pose):
        print("\n初始化失败，程序终止。")
        return
    
    # 读取当前位姿
    test_get_current_pose(arm)
    
    # 测试夹爪
    test_gripper(arm)
    
    # 测试移动
    test_simple_movement(arm)
    
    # 询问是否进入交互模式
    print("\n" + "=" * 70)
    choice = input("测试完成！是否进入交互式控制模式？(y/n): ").strip().lower()
    if choice in ['y', 'yes']:
        interactive_mode(arm)
    
    print("\n" + "=" * 70)
    print(" " * 20 + "测试程序结束")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断。")
    except Exception as e:
        print(f"\n❌ 程序异常：{e}")
        import traceback
        traceback.print_exc()
