from robotic_arm import *
import time
import math
from typing import Optional
class RobotArmController():
    def __init__(self, ip_address="192.168.10.18", model=RML63_I):
        """初始化并连接机械臂，支持指定IP地址和型号"""
        self.robot = Arm(model, ip_address)  # 直接传递字符串，不需要转换
        if self.robot.API_Version():
            print(f"成功连接到机械臂，IP地址：{ip_address}")
        else:
            print("连接机械臂失败。")
    def init_arm(
        self,
        pose,
        v: int = 35,
        r: int = 0,
        speed_gripper: int = 500,
        height_lift: Optional[float] = None,  # ✅ 兼容 3.8/3.9 的写法
        speed_lift: int = 30,
        block: bool = True,
        timeout: float = 30,
    ):
        """初始化机械臂"""
        # 关节使能
        self.set_joint_en_state(7, True, block=block)
        print("关节使能完成")
        time.sleep(0.5)

        # 回到初始位姿
        self.robot.Movej_P_Cmd(pose, v, r, trajectory_connect=0, block=block)
        print("机械臂回到初始位置完成")

        # 只有在 height_lift 传了值时才设置升降机
        if height_lift is not None:
            self.robot.Set_Lift_Height(height_lift, speed_lift, block=block)
            print(f"升降机初始化完成，高度={height_lift}, 速度={speed_lift}")
        else:
            print("未指定升降机高度，跳过升降机初始化")

        # 夹爪打开
        self.robot.Set_Gripper_Release(speed_gripper, block, timeout)
        print("夹爪释放完成。")

    
    def get_joint_en_state(self):
        """
        获取关节使能状态
        """
        try:
            result, state = self.robot.Get_Joint_EN_State()
            if result == 0:
                print(f"Joint enable state: {state}")
            else:
                print(f"Failed to get joint enable state. Error code: {result}")
            return result, state
        except Exception as e:
            print(f"An error occurred while getting joint enable state: {e}")
            return -1, None  # 返回失败的错误码和 None
    
    def set_joint_en_state(self, joint_num, state, block=True):
        """
        设置指定关节的使能状态
        
        参数：
        - joint_num: 关节序号，1~7
        - state: True-使能，False-掉使能
        - block: True-阻塞，False-非阻塞
        """
        try:
            result = self.robot.Set_Joint_EN_State(joint_num, state, block)
            if result == 0:
                print(f"Joint {joint_num} enable state set to {'enabled' if state else 'disabled'}")
            else:
                print(f"Failed to set joint {joint_num} enable state. Error code: {result}")
            return result
        except Exception as e:
            print(f"An error occurred while setting joint {joint_num} enable state: {e}")
            return -1  # 返回失败的错误码

    def get_current_tool_frame(self):
        """
        获取当前工具坐标系
        
        返回：
        - 0: 成功，返回工具坐标系
        - 错误码: 失败
        """
        try:
            result, tool = self.robot.Get_Current_Tool_Frame()
            if result == 0:
                print(f"Current tool frame: {tool}")
            else:
                print(f"Failed to get current tool frame. Error code: {result}")
            return result, tool
        except Exception as e:
            print(f"An error occurred while getting current tool frame: {e}")
            return -1, None  # 返回失败的错误码和 None
    
    def get_given_tool_frame(self, name):
        """
        获取指定工具坐标系
        
        参数：
        - name: 目标工具坐标系的名称
        
        返回：
        - 0: 成功，返回指定工具坐标系
        - 错误码: 失败
        """
        try:
            result, tool = self.robot.Get_Given_Tool_Frame(name)
            if result == 0:
                print(f"Tool frame '{name}': {tool}")
            else:
                print(f"Failed to get tool frame '{name}'. Error code: {result}")
            return result, tool
        except Exception as e:
            print(f"An error occurred while getting tool frame '{name}': {e}")
            return -1, None  # 返回失败的错误码和 None
    
    def get_all_tool_frames(self):
        """
        获取所有工具坐标系名称
        
        返回：
        - 0: 成功，返回工具坐标系名称数组和数量
        - 错误码: 失败
        """
        try:
            result, names, length = self.robot.Get_All_Tool_Frame()
            if result == 0:
                print(f"All tool frames: {names}, Number of tool frames: {length}")
            else:
                print(f"Failed to get all tool frames. Error code: {result}")
            return result, names, length
        except Exception as e:
            print(f"An error occurred while getting all tool frames: {e}")
            return -1, None, 0  # 返回失败的错误码和 None


    def set_joint_parameters(self, joint_speeds=[180]*7, joint_accs=[600]*7, joint_limits=[(-180, 180), (-180, 180), (-225, 225), (-225, 225), (-225, 225), (-225, 225), (-225, 225)]):
        """设置关节的速度、加速度和限位参数"""
        # 设置每个关节的最大速度、加速度和位置限位
        for i in range(7):
            self.robot.Set_Joint_Speed(i+1, joint_speeds[i], True)  # 设置关节最大速度
            self.robot.Set_Joint_Acc(i+1, joint_accs[i], True)  # 设置关节最大加速度
            self.robot.Set_Joint_Min_Pos(i+1, joint_limits[i][0], True)  # 设置关节最小位置
            self.robot.Set_Joint_Max_Pos(i+1, joint_limits[i][1], True)  # 设置关节最大位置
        
        print("关节参数设置成功。")

    def change_work_frame(self, name="World"):
            """
            切换到某个工作坐标系，默认World坐标系
            """
            tag = self.robot.Change_Work_Frame(name)  # 修改为 self.robot
            print(f'change_work_frame:{tag}')
            time.sleep(0.5)
            return tag
    def change_tool_frame(self, name="grip"):
        """
        切换到某个工具坐标系，默认grip坐标系
        """
        tag = self.robot.Change_Tool_Frame(name)  # 修改为 self.robot
        print(f'change_tool_frame:{tag}')
        time.sleep(0.5)
        return tag

    def move_stop(self, block=True):
        """
        快速急停
        """
        tag = self.robot.Move_Stop_Cmd(block)  # 修改为 self.robot
        print(f'move_stop:{tag}')
        return tag
    
    def move_pause(self, block=True):
        """
        暂停运动
        """
        tag = self.robot.Move_Pause_Cmd(block)  # 修改为 self.robot
        print(f'move_pause:{tag}')
        return tag
    
    def check_pose_validity(self, pose):
            """
            检查目标位姿是否超出机械臂的有效工作半径（600mm）
            """
            # 计算目标位姿的笛卡尔坐标系下的距离
            x, y, z = pose[:3]  # 假设pose的前三个元素是位置坐标 (x, y, z)
            distance = math.sqrt(x**2 + y**2 + z**2)  # 计算原点到目标点的距离

            # 如果距离大于600mm，返回False
            if distance > 2:  # 600+175=775
                print(f"Error: The pose is out of the valid working radius (750mm). Distance: {distance:.2f}m.")
                return False
            return True

    def movej_cmd(self, joint, v, r, trajectory_connect=0, block=True):
        """
        movej_cmd 关节空间运动
        ArmSocket socket句柄
        joint 目标关节1~7角度数组
        v 速度百分比系数，1~100。
        r 交融半径百分比系数，0~100。
        trajectory_connect 代表是否和下一条运动一起规划，0代表立即规划，1代表和下一条轨迹一起规划，当为1时，轨迹不会立即执行
        block True 阻塞 False 非阻塞
        return 0-成功，失败返回:错误码, rm_define.h查询.
        """

        tag = self.robot.Movej_Cmd(joint, v, r, trajectory_connect=0, block=True)  # 修改为 self.robot
        print(f'movej_cmd:{tag}')
        return tag

    def movel_cmd(self, pose, v=10, r=0, trajectory_connect=0, block=True):
        """
        笛卡尔空间直线运动
        
        pose 目标位姿,位置单位：米，姿态单位：弧度
        v 速度百分比系数，1~100。
        r 交融半径百分比系数，0~100。
        trajectory_connect 代表是否和下一条运动一起规划，0代表立即规划，1代表和下一条轨迹一起规划，当为1时，轨迹不会立即执行
        block True 阻塞 False 非阻塞
        
        return:0-成功，失败返回:错误码, rm_define.h查询
        """
        # 校验目标位姿是否在有效范围内
        if not self.check_pose_validity(pose):
            return -1  # 返回错误码
        
        tag = self.robot.Movel_Cmd(pose, v, r, trajectory_connect=trajectory_connect, block=block)  # 修改为 self.robot
        print(f'movel_cmd:{tag}')
        return tag
    
    def movej_p_cmd(self, pose, v, r, trajectory_connect=0, block=True):
        """
        该函数用于关节空间运动到目标位姿
        param ArmSocket socket句柄
        pose: 目标位姿，位置单位：米，姿态单位：弧度。 注意：目标位姿必须是机械臂当前工具坐标系相对于当前工作坐标系的位姿，
              用户在使用该指令前务必确保，否则目标位姿会出错！！
        v 速度百分比系数，1~100。
        r 交融半径百分比系数，0~100。
        trajectory_connect: 代表是否和下一条运动一起规划，0代表立即规划，1代表和下一条轨迹一起规划，当为1时，轨迹不会立即执行
        block True 阻塞 False 非阻塞
        return 0-成功，失败返回:错误码
        """
        # 校验目标位姿是否在有效范围内
        if not self.check_pose_validity(pose):
            return -1  # 返回错误码
        
        tag = self.robot.Movej_P_Cmd(pose, v, r, trajectory_connect=0, block=True)  # 修改为 self.robot
        print(f'movej_p_cmd:{tag}')
        return tag
    
    def move_to_target_Directly_with_splitting(self,target_pose, v=10, r=0, block=True):
        """
        按照目标点位姿，分阶段拆分路径并执行笛卡尔空间直线运动
        1. 姿态对齐（旋转部分）
        2. Z轴对齐（深度方向）
        3. XY平面对齐
        :param current_pose: 当前坐标 (x, y, z, roll, pitch, yaw)
        :param target_pose: 目标坐标 (x, y, z, roll, pitch, yaw)
        :param num_points: 插值点数目，分割的路径点数量
        :param v: 速度百分比系数（1~100）
        :param r: 交融半径百分比系数（0~100）
        :param block: 是否阻塞，True为阻塞，False为非阻塞
        :return: 0 - 成功，非0 - 错误码
        """
        current_pose=self.get_current_arm_state()[2]
        print(f"当前位姿是{current_pose}")
        if not self.check_pose_validity(target_pose):
            print ("目标位姿超出有效范围")
            return -1  # 返回错误码
        # 步骤1：姿态对齐（旋转部分）
        # 这里只涉及旋转部分，位置不变化
        # 直接对目标点的姿态进行调整

        pose_stage1 = (current_pose[0], current_pose[1], current_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage1, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"姿态对齐失败，错误码：{result}")
            return result
        print("姿态对齐成功。")
        #time.sleep(0.5)
        # 步骤2：Z轴对齐（深度方向）
        # 在姿态对齐之后，沿Z轴方向逐步移动，直到到达目标位置的Z轴
        pose_stage2 = (current_pose[0], current_pose[1], target_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage2, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"Z轴对齐失败，错误码：{result}")
            return result
        print("Z轴对齐成功。")
        #time.sleep(0.5)
        # 步骤3：XY平面对齐
        # Z轴对齐之后，接下来沿XY平面对齐，直接到达目标位置的X、Y坐标
        pose_stage3 = (current_pose[0], target_pose[1], target_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage3, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"Y对齐失败，错误码：{result}")
            return result
        print("Y轴对齐成功。")
        pose_stage4 = (target_pose[0], target_pose[1], target_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage4, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"X平面对齐失败，错误码：{result}")
            return result
        print("X轴对齐成功。")
        print("已到目标点位")
        return 0  # 所有路径点成功执行，返回0表示成功

    def move_to_target_sideway_with_splitting(self,target_pose, v=10, r=0, block=True):
        """
        按照目标点位姿，分阶段拆分路径并执行笛卡尔空间直线运动
        1. 姿态对齐（旋转部分）
        2. Z轴对齐（深度方向）
        3. XY平面对齐
        :param current_pose: 当前坐标 (x, y, z, roll, pitch, yaw)
        :param target_pose: 目标坐标 (x, y, z, roll, pitch, yaw)
        :param num_points: 插值点数目，分割的路径点数量
        :param v: 速度百分比系数（1~100）
        :param r: 交融半径百分比系数（0~100）
        :param block: 是否阻塞，True为阻塞，False为非阻塞
        :return: 0 - 成功，非0 - 错误码
        """
        current_pose=self.get_current_arm_state()[2]
        print(f"当前位姿是{current_pose}")
        if not self.check_pose_validity(target_pose):
            print ("目标位姿超出有效范围")
            return -1  # 返回错误码
        # 步骤1：姿态对齐（旋转部分）
        # 这里只涉及旋转部分，位置不变化
        # 直接对目标点的姿态进行调整

        pose_stage1 = (current_pose[0], current_pose[1], current_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage1, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"姿态对齐失败，错误码：{result}")
            return result
        print("姿态对齐成功。")
        #time.sleep(0.5)
        # 步骤2：Z轴对齐（深度方向）
        # 在姿态对齐之后，沿Z轴方向逐步移动，直到到达目标位置的Z轴
        pose_stage2 = (current_pose[0], current_pose[1], target_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage2, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"Z轴对齐失败，错误码：{result}")
            return result
        print("Z轴对齐成功。")
        #time.sleep(0.5)
        # 步骤3：XY平面对齐
        # Z轴对齐之后，接下来沿XY平面对齐，直接到达目标位置的X、Y坐标
        pose_stage3 = (target_pose[0],current_pose[1], target_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage3, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"Y对齐失败，错误码：{result}")
            return result
        print("Y轴对齐成功。")
        pose_stage4 = (target_pose[0], target_pose[1], target_pose[2], target_pose[3], target_pose[4], target_pose[5])
        result = self.movel_cmd(pose_stage4, v, r, trajectory_connect=0, block=block)
        if result != 0:
            print(f"X平面对齐失败，错误码：{result}")
            return result
        print("X轴对齐成功。")
        print("已到目标点位")

        return 0  # 所有路径点成功执行，返回0表示成功

    def get_current_arm_state(self):
        '''
        该函数用于获取机械臂当前状态
        参数
        返回值 成功返回：(0, joint, pose, Arm_Err, Sys_Err)
        joint：关节 1~7 角度数组
        pose：机械臂当前位姿[x,y,z,rx,ry,rz]
        Arm_Err：机械臂运行错误代码
        Sys_Err：控制器错误代码。
        失败返回：错误码，查询 API 错误类型。
        '''
        tag = self.robot.Get_Current_Arm_State()  # 修改为 self.robot
        
        #print(f'get_current_arm_state:{tag}')
        return tag

    def set_hand_seq(self, seq_num, block=1):
        """
        设置灵巧手目标动作序列
        """
        tag = self.robot.Set_Hand_Seq(seq_num, block)  # 修改为 self.robot
        print(f'set_hand_seq:{tag}')
        return tag

    def gripper_init(self, min_limit=0, max_limit=1000, block=True):
        """初始化夹爪"""
        self.robot.Set_Gripper_Route(min_limit)
        print(f"夹爪初始化成功。最大开合度为：{max_limit}，最小开合度为：{min_limit}")
    
    def control_gripper(self, action, speed=500, force=300, position=1000, block=True, timeout=10):
        """控制夹爪"""
        if action == "open":
            self.robot.Set_Gripper_Release(speed, block, timeout)
            print("夹爪已松开。")
        elif action == "close":
            # 确保传递一个浮动类型的数值
            self.robot.Set_Gripper_Pick(speed, force, block, timeout)
            print(f"夹爪已夹取，力度为 {force}。")
        elif action == "pose":
            self.robot.Set_Gripper_Position(position, block, timeout)
        else:
            print("无效的夹爪动作。")
    
    def control_lift(self, height=1000, lim_high=1240, lim_low=-1380, speed=50, block=True):
        """控制升降机"""
        if height > lim_high or height < lim_low:
            print("升降机高度超出范围。")
            return
        self.robot.Set_Lift_Height(height, speed, block)
        print(f"升降机已设置到 {height} 毫米高度。")

    def shutdown(self):
        """关闭机械臂连接"""
        self.robot.RM_API_UnInit()
        self.robot.Arm_Socket_Close()
        
        print("机械臂连接已关闭。")
    def get_io_out_state(self):
        """获取IO状态"""
        tag,DO_state,AO_voltage = self.robot.Get_IO_Output()  # 修改为 self.robot
        print(f"DO_state:{DO_state},AO_voltage:{AO_voltage}")
        return tag,DO_state,AO_voltage
    def get_io_in_state(self):
        """获取IO状态"""
        tag,DO_state,AO_voltage = self.robot.Get_IO_Input()  # 修改为 self.robot
        print(f"DO_state:{DO_state},AO_voltage:{AO_voltage}")
        return tag,DO_state,AO_voltage
def main():
    """主函数，用于控制机械臂。"""
    # 初始化机械臂连接
    arm = RobotArmController(ip_address="192.168.10.18", model=RM65)
    #切换工作坐标系
    arm.change_work_frame(name="World")
    print("切换到World坐标系")
    time.sleep(2)
    #切换工具坐标系
    arm.change_tool_frame(name="grip")
    print("切换到grip坐标系")
    arm.shutdown()

if __name__ == "__main__":
    main()
