#!/usr/bin/env python3
"""
JoyCon (左+右) 双柄控制 AlohaMini 双臂机械臂
通过 WiFi 网络连接机器人上的树莓派（ZMQ），无需 USB 线。

右手柄控制右手臂 + 左手臂；左手柄控制左手臂（映射到十字键）。

按键映射:
  【右手柄】
  摇杆 ↑↓        -> 右手臂前伸/后退（多关节联动）
  摇杆 ←→        -> 右手臂肩部 左转/右转
  X / B          -> 底盘 前进/后退
  Y / A          -> 底盘 右移/左移
  R (肩键)       -> 升降轴 上升
  按下摇杆        -> 升降轴 下降
  ZR (扳机)      -> 右夹爪 开/关 切换
  R + Y          -> 底盘 右旋转
  R + A          -> 底盘 左旋转
  Home           -> 右手臂收回蜷缩状态 + 升降归零 + 右夹爪关闭

  【左手柄】
  摇杆 ↑↓        -> 左手臂前伸/后退（多关节联动）
  摇杆 ←→        -> 左手臂肩部 左转/右转
  ↑ / ↓ (十字)   -> 底盘 前进/后退
  → / ← (十字)   -> 底盘 右移/左移
  L (肩键)       -> 升降轴 上升
  按下摇杆        -> 升降轴 下降
  ZL (扳机)      -> 左夹爪 开/关 切换
  L + →          -> 底盘 右旋转
  L + ←          -> 底盘 左旋转
  Minus (-)      -> 左手臂收回蜷缩状态 + 升降归零 + 左夹爪关闭

使用前:
  1. 机器人树莓派上运行: python alohamini_host.py --robot_model alohamini2
  2. 确认电脑能 ping 通树莓派 IP
  3. 左右两个手柄蓝牙都已连接
  4. 运行本脚本
"""

import sys
import time

# ========== 路径设置：使用 lerobot_alohamini 仓库 ==========
sys.path.insert(0, "/home/liyiteng/lerobot_alohamini/src")

# ========== 导入 ==========
from lerobot.robots.alohamini import AlohaMiniClient, AlohaMiniClientConfig
import joyconrobotics


# ========== ⚠️ 必填参数：树莓派 IP ==========
REMOTE_IP = "192.168.3.70"  # ← 改成你机器人树莓派的实际 IP！

# ========== 可调参数 ==========
ROBOT_MODEL = "alohamini2"     # 必须和树莓派上 --robot_model 一致！

# 手臂关节名称（按 alohamini2 6-dof 配置，左右臂共用同一组关节名）
ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
]

STICK_DEADZONE = 500      # 摇杆死区（原始值范围 0-4095，中位 ~2000）
STEP_ARM = 2.0            # 摇杆满推时每步关节增量（归一化单位，调大方便观察到运动）

# ========== 多关节联动权重 ==========
# 摇杆 ↑↓（前进/后退）：手臂末端沿 X 轴平移，多关节协调
#   关节1 shoulder_pan  — 水平旋转（前后不动）
#   关节2 shoulder_lift — 肩俯仰（辅助前伸）
#   关节3 elbow_flex    — 肘伸展（主力）
#   关节4 wrist_flex    — 腕俯仰（反向补偿保姿态）
#   关节5 wrist_yaw     — 腕偏航（前后不动）
#   关节6 wrist_roll    — 腕旋转（前后不动）
STICK_Y_WEIGHTS = {
    "shoulder_pan":   0.0,    # 不动
    "shoulder_lift":  0.6,    # 辅助前伸
    "elbow_flex":     1.0,    # 主力前伸
    "wrist_flex":    -0.3,    # 反向补偿
    "wrist_yaw":      0.0,    # 不动
    "wrist_roll":     0.0,    # 不动
}

# 摇杆 ←→（左转/右转）：整臂水平旋转
STICK_X_WEIGHTS = {
    "shoulder_pan":   1.0,    # 主力水平旋转
    "shoulder_lift":  0.0,
    "elbow_flex":     0.0,
    "wrist_flex":     0.0,
    "wrist_yaw":      0.0,
    "wrist_roll":     0.0,
}

# 未在权重表中的关节不会被摇杆控制（保持当前位置）
# 按住复位键时手臂收回的目标位置（蜷缩收拢状态）
# 左右臂使用同一组目标值，如需镜像请分别调整肩部 pan 的符号
HOME_JOINTS = {
    "shoulder_pan":    0.0,   # 水平居中
    "shoulder_lift": -100.0,   # 肩膀下沉收紧
    "elbow_flex":     100.0,   # 肘部弯曲收起
    "wrist_flex":    80.0,   # 腕部内收
    "wrist_yaw":       0.0,   # 腕偏航居中
    "wrist_roll":      0.0,   # 腕旋转居中
}

JOINT_LIMITS = {           # 关节软限位
    "shoulder_pan":   (-100, 100),
    "shoulder_lift":  (-100, 100),
    "elbow_flex":     (-100, 100),
    "wrist_flex":     (-100, 100),
    "wrist_yaw":      (-100, 100),
    "wrist_roll":     (-100, 100),
}

STEP_LIFT_MM = 5          # 升降每步 mm
LIFT_MAX_MM = 600
LIFT_MIN_MM = 0

BASE_SPEED = 0.1          # 底盘移动速度 m/s
BASE_SPEED_ROT = 30.0     # 底盘旋转速度 deg/s

CONTROL_FREQ = 20         # 控制频率 Hz
GRIPPER_DEBOUNCE = 0.3    # 夹爪防抖秒数


def norm_stick(vertical, horizontal, deadzone=STICK_DEADZONE):
    """把原始摇杆值(0~4095, 中位~2000)归一化到[-1,1]，并做死区过滤。"""
    y = (vertical - 2000) / 2000.0    # +1=上推(前进), -1=下推(后退)
    x = (horizontal - 2000) / 2000.0  # +1=右推, -1=左推
    dn = deadzone / 2000.0
    if abs(y) < dn:
        y = 0.0
    if abs(x) < dn:
        x = 0.0
    return y, x


# ========== 初始化机器人客户端（连接树莓派） ==========
print("=" * 60)
print(f"正在连接机器人树莓派 ({REMOTE_IP}) ...")

config = AlohaMiniClientConfig(
    remote_ip=REMOTE_IP,
    id="joycon_controller",
    robot_model=ROBOT_MODEL,  # 在你的 repo 中 robot_model 已是 config 的正式字段
)

robot = AlohaMiniClient(config=config)
robot.connect()
print("✅ 已连接到机器人")

# ========== 启动时双臂移动到蜷缩初始位置 ==========
print("正在移动双臂到初始蜷缩位置...")
init_action = {}
for j in ARM_JOINTS:
    init_action[f"arm_right_{j}.pos"] = HOME_JOINTS[j]
    init_action[f"arm_left_{j}.pos"] = HOME_JOINTS[j]
init_action["arm_right_gripper.pos"] = 0.0
init_action["arm_left_gripper.pos"] = 0.0
init_action["x.vel"] = 0.0
init_action["y.vel"] = 0.0
init_action["theta.vel"] = 0.0
init_action["lift_axis.height_mm"] = 0.0
robot.send_action(init_action)
time.sleep(0.5)  # 给机器人一点时间响应
print("✅ 双臂已到达初始蜷缩位置\n")
home_str = " ".join(f"{j.split('_')[-1][:4]}:{HOME_JOINTS[j]:+.0f}" for j in ARM_JOINTS)
print(f"   初始目标: [{home_str}] 升:0mm 夹:关")

# ========== 初始化左右手柄 ==========
print("\n正在连接 Right JoyCon 手柄...")
joy_right = joyconrobotics.JoyconRobotics(device="right")
print("✅ 右手柄已就绪")

print("正在连接 Left JoyCon 手柄...")
joy_left = joyconrobotics.JoyconRobotics(device="left")
print("✅ 左手柄已就绪\n")

print("按键映射:")
print("  [右手] 摇杆 ↑↓/←→ -> 右手臂 前伸后退/左右转")
print("  [右手] X/B 前/后, Y/A 右/左, R 升, 按下摇杆 降, ZR 右夹爪")
print("  [右手] R+Y 右旋, R+A 左旋, Home 右手复位")
print("  [左手] 摇杆 ↑↓/←→ -> 左手臂 前伸后退/左右转")
print("  [左手] ↑/↓ 前/后, →/← 右/左, L 升, 按下摇杆 降, ZL 左夹爪")
print("  [左手] L+→ 右旋, L+← 左旋, Minus 左手复位")
print("  Ctrl+C     -> 退出\n")
print("=" * 60)

# ========== 主控制循环 ==========
target_joints_right = HOME_JOINTS.copy()
target_joints_left = HOME_JOINTS.copy()
target_gripper_right = 0.0
target_gripper_left = 0.0
target_height = 0.0
last_gripper_toggle_right = 0.0
last_gripper_toggle_left = 0.0

try:
    while True:
        loop_start = time.time()

        # ---- 读右 JoyCon 摇杆（直接读原始值，避免库的 get_stick 对左柄的 bug） ----
        r_stick_v = joy_right.joycon.get_stick_right_vertical()
        r_stick_h = joy_right.joycon.get_stick_right_horizontal()
        r_stick_btn = bool(joy_right.joycon.get_button_r_stick())
        r_y_norm, r_x_norm = norm_stick(r_stick_v, r_stick_h)

        # ---- 读左 JoyCon 摇杆 ----
        l_stick_v = joy_left.joycon.get_stick_left_vertical()
        l_stick_h = joy_left.joycon.get_stick_left_horizontal()
        l_stick_btn = bool(joy_left.joycon.get_button_l_stick())
        l_y_norm, l_x_norm = norm_stick(l_stick_v, l_stick_h)

        # ---- 读右 JoyCon 按键 ----
        r_x = joy_right.joycon.get_button_x()
        r_b = joy_right.joycon.get_button_b()
        r_y = joy_right.joycon.get_button_y()
        r_a = joy_right.joycon.get_button_a()
        r_r = joy_right.joycon.get_button_r()
        r_zr = joy_right.joycon.get_button_zr()
        r_home = joy_right.joycon.get_button_home()

        # ---- 读左 JoyCon 按键 ----
        l_up = joy_left.joycon.get_button_up()
        l_down = joy_left.joycon.get_button_down()
        l_left = joy_left.joycon.get_button_left()
        l_right = joy_left.joycon.get_button_right()
        l_l = joy_left.joycon.get_button_l()
        l_zl = joy_left.joycon.get_button_zl()
        l_minus = joy_left.joycon.get_button_minus()

        # ---- 复位检测（优先级最高：按住时对应臂的摇杆不生效） ----
        right_reset = bool(r_home)
        left_reset = bool(l_minus)

        if right_reset:
            for j in ARM_JOINTS:
                target_joints_right[j] = HOME_JOINTS[j]
            target_gripper_right = 0.0

        if left_reset:
            for j in ARM_JOINTS:
                target_joints_left[j] = HOME_JOINTS[j]
            target_gripper_left = 0.0

        # ---- 摇杆联动更新关节（复位时跳过对应臂） ----
        if not right_reset:
            for joint, weight in STICK_Y_WEIGHTS.items():
                target_joints_right[joint] += r_y_norm * weight * STEP_ARM
            for joint, weight in STICK_X_WEIGHTS.items():
                target_joints_right[joint] += r_x_norm * weight * STEP_ARM

        if not left_reset:
            for joint, weight in STICK_Y_WEIGHTS.items():
                target_joints_left[joint] += l_y_norm * weight * STEP_ARM
            for joint, weight in STICK_X_WEIGHTS.items():
                target_joints_left[joint] += l_x_norm * weight * STEP_ARM

        # 关节限位（双臂）
        for j in ARM_JOINTS:
            lo, hi = JOINT_LIMITS.get(j, (-100, 100))
            target_joints_right[j] = max(lo, min(hi, target_joints_right[j]))
            target_joints_left[j] = max(lo, min(hi, target_joints_left[j]))

        # ---- 底盘控制（共享，双臂输入叠加） ----
        base_vx = 0.0
        base_vy = 0.0
        base_vtheta = 0.0

        # 前进/后退
        if r_x:
            base_vx += BASE_SPEED
        if r_b:
            base_vx -= BASE_SPEED
        if l_up:
            base_vx += BASE_SPEED
        if l_down:
            base_vx -= BASE_SPEED

        # 升降 / 组合键旋转
        if r_r and r_y:
            base_vtheta += BASE_SPEED_ROT      # 右旋
        elif r_r and r_a:
            base_vtheta -= BASE_SPEED_ROT      # 左旋
        elif r_r:
            target_height = min(LIFT_MAX_MM, target_height + STEP_LIFT_MM)  # R单独=上升

        if l_l and l_right:
            base_vtheta += BASE_SPEED_ROT      # 右旋
        elif l_l and l_left:
            base_vtheta -= BASE_SPEED_ROT      # 左旋
        elif l_l:
            target_height = min(LIFT_MAX_MM, target_height + STEP_LIFT_MM)  # L单独=上升

        # 按下摇杆下降
        if r_stick_btn:
            target_height = max(LIFT_MIN_MM, target_height - STEP_LIFT_MM)
        if l_stick_btn:
            target_height = max(LIFT_MIN_MM, target_height - STEP_LIFT_MM)

        # 平移（右移/左移，不和组合键冲突）
        if r_y and not r_r:
            base_vy += BASE_SPEED
        if r_a and not r_r:
            base_vy -= BASE_SPEED
        if l_right and not l_l:
            base_vy += BASE_SPEED
        if l_left and not l_l:
            base_vy -= BASE_SPEED

        # ---- 夹爪切换 ----
        now = time.time()
        if r_zr and (now - last_gripper_toggle_right) > GRIPPER_DEBOUNCE:
            target_gripper_right = 0.0 if target_gripper_right > 50 else 100.0
            last_gripper_toggle_right = now
            print(f"\n✂️ 右夹爪 -> {'关' if target_gripper_right < 50 else '开'}")
        if l_zl and (now - last_gripper_toggle_left) > GRIPPER_DEBOUNCE:
            target_gripper_left = 0.0 if target_gripper_left > 50 else 100.0
            last_gripper_toggle_left = now
            print(f"\n✂️ 左夹爪 -> {'关' if target_gripper_left < 50 else '开'}")

        # ---- 构建并发送 Action ----
        action = {}
        for j in ARM_JOINTS:
            action[f"arm_right_{j}.pos"] = target_joints_right[j]
            action[f"arm_left_{j}.pos"] = target_joints_left[j]
        action["arm_right_gripper.pos"] = target_gripper_right
        action["arm_left_gripper.pos"] = target_gripper_left
        action["x.vel"] = base_vx
        action["y.vel"] = base_vy
        action["theta.vel"] = base_vtheta
        action["lift_axis.height_mm"] = target_height

        robot.send_action(action)

        # ---- 实时显示 ----
        delta_r = " ".join(
            f"{j.split('_')[-1][:4]}:{target_joints_right[j]-HOME_JOINTS[j]:+6.1f}" for j in ARM_JOINTS
        )
        delta_l = " ".join(
            f"{j.split('_')[-1][:4]}:{target_joints_left[j]-HOME_JOINTS[j]:+6.1f}" for j in ARM_JOINTS
        )
        print(
            f"\r  右🕹Y:{r_y_norm:+.2f} X:{r_x_norm:+.2f} | 左🕹Y:{l_y_norm:+.2f} X:{l_x_norm:+.2f}"
            f"\n  右Δ: [{delta_r}]"
            f"\n  左Δ: [{delta_l}]"
            f"\n  升:{target_height:5.0f}mm | 右夹:{'关' if target_gripper_right < 50 else '开'}"
            f" 左夹:{'关' if target_gripper_left < 50 else '开'}"
            f" | 底Vx:{base_vx:+.1f} Vy:{base_vy:+.1f} θ:{base_vtheta:+5.0f}   ",
            end=""
        )

        # 频率控制
        elapsed = time.time() - loop_start
        time.sleep(max(0, 1.0 / CONTROL_FREQ - elapsed))

except KeyboardInterrupt:
    print("\n\n检测到中断，正在退出...")
finally:
    robot.disconnect()
    print("机器人已断开连接")
