"""
emoecho.robot.ros2_publisher
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Publishes validated joint targets from GenesisBridge to ROS 2 as
trajectory_msgs/JointTrajectory messages on /emoecho/joint_targets.

Requires: ROS 2 (Humble or Iron) with rclpy installed in the active
Python environment. If rclpy is unavailable the module degrades gracefully
and logs targets to stdout instead.

Usage
-----
    pub = ROS2Publisher()
    pub.setup()
    pub.publish(joint_positions, joint_names)
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .pose_mlp import JOINT_NAMES

logger = logging.getLogger(__name__)

TOPIC = "/emoecho/joint_targets"


class ROS2Publisher:
    """
    Thin wrapper around a ROS 2 JointTrajectory publisher.

    Falls back to a no-op stdout logger if rclpy is unavailable.
    """

    def __init__(self, node_name: str = "emoecho_publisher") -> None:
        self._node_name = node_name
        self._node      = None
        self._publisher = None
        self._available = False
        self._msg_count = 0

    def setup(self) -> bool:
        """
        Initialise rclpy and create the publisher node.

        Returns True if ROS 2 is available, False otherwise.
        """
        try:
            import rclpy                                               # type: ignore
            from rclpy.node import Node                                # type: ignore
            from trajectory_msgs.msg import JointTrajectory            # type: ignore
            from trajectory_msgs.msg import JointTrajectoryPoint       # type: ignore

            if not rclpy.ok():
                rclpy.init()

            self._node = rclpy.create_node(self._node_name)
            self._publisher = self._node.create_publisher(
                JointTrajectory, TOPIC, qos_profile=10
            )
            self._JointTrajectory      = JointTrajectory
            self._JointTrajectoryPoint = JointTrajectoryPoint
            self._available = True
            logger.info(f"ROS2Publisher: publishing on {TOPIC}")
            return True

        except ImportError:
            logger.warning(
                "rclpy not found. ROS 2 publishing disabled. "
                "Joint targets will be logged to stdout."
            )
            self._available = False
            return False

    def publish(
        self,
        joint_positions: np.ndarray,
        joint_names: list[str] | None = None,
        time_from_start_ns: int = 33_000_000,   # 33 ms → 30 Hz
    ) -> None:
        """
        Publish *joint_positions* as a JointTrajectory message.

        Parameters
        ----------
        joint_positions : np.ndarray shape (N_DOFS,)
        joint_names     : list of joint name strings; defaults to JOINT_NAMES
        time_from_start_ns : trajectory point timing
        """
        self._msg_count += 1
        names = joint_names or JOINT_NAMES

        if self._available:
            from builtin_interfaces.msg import Duration   # type: ignore

            msg = self._JointTrajectory()
            msg.joint_names = names

            pt = self._JointTrajectoryPoint()
            pt.positions = joint_positions.tolist()
            pt.time_from_start = Duration(
                sec=time_from_start_ns // 1_000_000_000,
                nanosec=time_from_start_ns % 1_000_000_000,
            )
            msg.points = [pt]
            msg.header.stamp = self._node.get_clock().now().to_msg()
            self._publisher.publish(msg)

        else:
            # Graceful degradation: log to stdout
            vals = ", ".join(f"{n}={v:+.3f}" for n, v in zip(names, joint_positions))
            print(f"[ROS2 stub #{self._msg_count:05d}]  {vals}")

    def shutdown(self) -> None:
        if self._available and self._node is not None:
            self._node.destroy_node()
            try:
                import rclpy  # type: ignore
                rclpy.shutdown()
            except Exception:
                pass
