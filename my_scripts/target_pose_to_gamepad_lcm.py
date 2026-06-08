import os
import sys
import math
import time
from typing import Optional

SDK_DIR = os.path.expanduser("~/workspaces/engineai_robotics_native_sdk")
VIRTUAL_GAMEPAD_DIR = os.path.join(SDK_DIR, "tools", "virtual_gamepad")

if VIRTUAL_GAMEPAD_DIR not in sys.path:
    sys.path.insert(0, VIRTUAL_GAMEPAD_DIR)

import lcm
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    QoSHistoryPolicy,
    QoSReliabilityPolicy,
    QoSDurabilityPolicy,
)

from interface_protocol.msg import LinkInfo
from lcm_msgs.data import GamepadKeys


def clamp(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi]."""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """
    Convert quaternion to yaw.
    ROS common convention: quaternion = [x, y, z, w].
    """
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class TargetPoseToGamepadLCM(Node):
    def __init__(self):
        super().__init__("target_pose_to_gamepad_lcm")

        # -------- Parameters --------
        self.declare_parameter("target_x", 0.0)
        self.declare_parameter("target_y", 0.0)
        self.declare_parameter("target_yaw", 0.0)  # rad

        self.declare_parameter("pose_topic", "/simulation/base_link")
        self.declare_parameter("lcm_url", "udpm://239.255.76.67:7667?ttl=0")
        self.declare_parameter("lcm_channel", "virtual_gamepad/gamepad_keys")

        # P controller gains: output joystick range is [-1, 1]
        self.declare_parameter("kp_forward", 0.6)
        self.declare_parameter("kp_lateral", 0.6)
        self.declare_parameter("kp_yaw", 0.8)

        # Saturation
        self.declare_parameter("max_forward", 0.5)
        self.declare_parameter("max_lateral", 0.4)
        self.declare_parameter("max_turn", 0.4)

        # Deadband and tolerance
        self.declare_parameter("position_tolerance", 0.10)  # m
        self.declare_parameter("yaw_tolerance", 0.10)       # rad
        self.declare_parameter("deadband", 0.03)

        # Control frequency
        self.declare_parameter("control_rate", 20.0)

        # If true, send LB+B for a short time at startup to enter walk mode.
        # For safety, default is false. You can manually use virtual_gamepad.py to switch to walk.
        self.declare_parameter("auto_walk", False)
        self.declare_parameter("auto_walk_duration", 0.8)

        # Direction signs, used to adapt to actual robot convention.
        # If lateral direction is opposite, set lateral_sign = -1.
        # If yaw direction is opposite, set yaw_sign = 1.
        self.declare_parameter("forward_sign", 1.0)
        self.declare_parameter("lateral_sign", 1.0)
        self.declare_parameter("yaw_sign", -1.0)

        # DEbug --------
        self.declare_parameter("debug_print", True)
        self.declare_parameter("debug_period", 0.2)

        self.target_x = float(self.get_parameter("target_x").value)
        self.target_y = float(self.get_parameter("target_y").value)
        self.target_yaw = float(self.get_parameter("target_yaw").value)

        self.pose_topic = str(self.get_parameter("pose_topic").value)
        self.lcm_url = str(self.get_parameter("lcm_url").value)
        self.lcm_channel = str(self.get_parameter("lcm_channel").value)

        self.kp_forward = float(self.get_parameter("kp_forward").value)
        self.kp_lateral = float(self.get_parameter("kp_lateral").value)
        self.kp_yaw = float(self.get_parameter("kp_yaw").value)

        self.max_forward = abs(float(self.get_parameter("max_forward").value))
        self.max_lateral = abs(float(self.get_parameter("max_lateral").value))
        self.max_turn = abs(float(self.get_parameter("max_turn").value))

        self.position_tolerance = float(self.get_parameter("position_tolerance").value)
        self.yaw_tolerance = float(self.get_parameter("yaw_tolerance").value)
        self.deadband = float(self.get_parameter("deadband").value)

        self.control_rate = float(self.get_parameter("control_rate").value)
        self.auto_walk = bool(self.get_parameter("auto_walk").value)
        self.auto_walk_duration = float(self.get_parameter("auto_walk_duration").value)

        self.forward_sign = float(self.get_parameter("forward_sign").value)
        self.lateral_sign = float(self.get_parameter("lateral_sign").value)
        self.yaw_sign = float(self.get_parameter("yaw_sign").value)

        self.debug_print = bool(self.get_parameter("debug_print").value)
        self.debug_period = float(self.get_parameter("debug_period").value)
        self.last_debug_time = 0.0

        # -------- State --------
        self.current_x: Optional[float] = None
        self.current_y: Optional[float] = None
        self.current_yaw: Optional[float] = None

        self.start_time = time.time()
        self.reached = False

        

        # -------- LCM publisher --------
        self.lcm_handle = lcm.LCM(self.lcm_url)

        # -------- ROS2 subscription --------
        pose_qos = QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        durability=QoSDurabilityPolicy.VOLATILE,
        )

        self.pose_sub = self.create_subscription(
            LinkInfo,
            self.pose_topic,
            self.pose_callback,
            pose_qos,
        )

        timer_period = 1.0 / self.control_rate
        self.timer = self.create_timer(timer_period, self.control_loop)

        self.get_logger().info(
            f"Target pose controller started. "
            f"target=({self.target_x:.3f}, {self.target_y:.3f}, {self.target_yaw:.3f} rad), "
            f"pose_topic={self.pose_topic}, lcm_channel={self.lcm_channel}"
        )

    def pose_callback(self, msg: LinkInfo):
        self.current_x = msg.pose.position.x
        self.current_y = msg.pose.position.y

        q = msg.pose.orientation
        self.current_yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)

    def apply_deadband(self, value: float) -> float:
        if abs(value) < self.deadband:
            return 0.0
        return value

    def make_gamepad_msg(
        self,
        left_stick_x: float = 0.0,
        left_stick_y: float = 0.0,
        right_stick_y: float = 0.0,
        lb: bool = False,
        b: bool = False,
    ) -> GamepadKeys:
        msg = GamepadKeys()
        msg.timestamp = int(time.time() * 1_000_000)

        # 12 digital buttons:
        # LB=0, RB=1, A=2, B=3, X=4, Y=5, BACK=6, START=7,
        # CROSS_X_UP=8, CROSS_X_DOWN=9, CROSS_Y_LEFT=10, CROSS_Y_RIGHT=11
        msg.digital_states = [0] * 12
        if lb:
            msg.digital_states[0] = 1
        if b:
            msg.digital_states[3] = 1

        # 6 analog states:
        # LT=0, RT=1, LEFT_STICK_X=2, LEFT_STICK_Y=3, RIGHT_STICK_X=4, RIGHT_STICK_Y=5
        msg.analog_states = [0.0] * 6
        msg.analog_states[2] = float(left_stick_x)
        msg.analog_states[3] = float(left_stick_y)
        msg.analog_states[5] = float(right_stick_y)

        return msg

    def publish_gamepad(
        self,
        left_stick_x: float = 0.0,
        left_stick_y: float = 0.0,
        right_stick_y: float = 0.0,
        lb: bool = False,
        b: bool = False,
    ):
        msg = self.make_gamepad_msg(
            left_stick_x=left_stick_x,
            left_stick_y=left_stick_y,
            right_stick_y=right_stick_y,
            lb=lb,
            b=b,
        )
        self.lcm_handle.publish(self.lcm_channel, msg.encode())

    def control_loop(self):
        # Optional: send LB+B at startup to enter walk mode.
        if self.auto_walk and (time.time() - self.start_time < self.auto_walk_duration):
            self.publish_gamepad(lb=True, b=True)
            return

        if self.current_x is None or self.current_y is None or self.current_yaw is None:
            self.publish_gamepad(0.0, 0.0, 0.0)
            self.debug_log(
                "No /simulation/base_link received yet. "
                "Publishing zero joystick: LX=0.00, LY=0.00, RY=0.00"
            )
            return  

        dx = self.target_x - self.current_x
        dy = self.target_y - self.current_y
        yaw = self.current_yaw

        distance = math.hypot(dx, dy)
        yaw_error = normalize_angle(self.target_yaw - yaw)

        # World position error -> robot body frame.
        # body_forward: positive means target is in front of robot.
        # body_left: positive means target is on robot's left side.
        body_forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        body_left = -math.sin(yaw) * dx + math.cos(yaw) * dy

        # User convention:
        # left_stick_x positive -> move forward
        # left_stick_y positive -> move right
        # right_stick_y positive -> turn right
        body_right = -body_left

        if distance < self.position_tolerance:
            forward_cmd = 0.0
            lateral_cmd = 0.0
        else:
            forward_cmd = self.forward_sign * self.kp_forward * body_forward
            lateral_cmd = self.lateral_sign * self.kp_lateral * body_right

        if abs(yaw_error) < self.yaw_tolerance:
            turn_cmd = 0.0
        else:
            turn_cmd = self.yaw_sign * self.kp_yaw * yaw_error

        forward_cmd = clamp(forward_cmd, -self.max_forward, self.max_forward)
        lateral_cmd = clamp(lateral_cmd, -self.max_lateral, self.max_lateral)
        turn_cmd = clamp(turn_cmd, -self.max_turn, self.max_turn)

        forward_cmd = self.apply_deadband(forward_cmd)
        lateral_cmd = self.apply_deadband(lateral_cmd)
        turn_cmd = self.apply_deadband(turn_cmd)

        if distance < self.position_tolerance and abs(yaw_error) < self.yaw_tolerance:
            if not self.reached:
                self.get_logger().info(
                    f"Target reached. current=({self.current_x:.3f}, "
                    f"{self.current_y:.3f}, {self.current_yaw:.3f}), "
                    f"distance={distance:.3f}, yaw_error={yaw_error:.3f}"
                )
                self.reached = True
            self.publish_gamepad(0.0, 0.0, 0.0)
            return

        self.reached = False

        self.publish_gamepad(
            left_stick_x=forward_cmd,
            left_stick_y=lateral_cmd,
            right_stick_y=turn_cmd,
        )

        self.debug_log(
            f"target=({self.target_x:.2f}, {self.target_y:.2f}, {self.target_yaw:.2f}) | "
            f"current=({self.current_x:.2f}, {self.current_y:.2f}, {self.current_yaw:.2f}) | "
            f"distance={distance:.3f}, yaw_error={yaw_error:.3f} | "
            f"body_error: forward={body_forward:.3f}, right={body_right:.3f} | "
            f"joystick: LX_forward={forward_cmd:.3f}, "
            f"LY_right={lateral_cmd:.3f}, "
            f"RY_turn_right={turn_cmd:.3f}"
        )
    
    def debug_log(self, text: str):
        if not self.debug_print:
            return

        now = time.time()
        if now - self.last_debug_time < self.debug_period:
            return

        self.last_debug_time = now
        self.get_logger().info(text)


def main():
    rclpy.init()
    node = TargetPoseToGamepadLCM()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Send zero command before exit.
        node.publish_gamepad(0.0, 0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

