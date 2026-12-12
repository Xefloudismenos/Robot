"""
Lightweight ROS 2 bridge receiving UDP JSON telemetry from main.py (127.0.0.1:5005)
and publishing standard Odometry and RViz2 MarkerArray topics.

Requires ROS 2 (Galactic / Humble / Jazzy) with rclpy, nav_msgs, visualization_msgs.
"""

import json
import math
import socket
from typing import Dict

import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

PX_TO_M = 0.02  # 800x600 px -> 16m x 12m metric arena


class SwarmTelemetryBridge(Node):
    def __init__(self, port: int = 5005):
        super().__init__("swarm_telemetry_bridge")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)

        self.odom_pubs: Dict[int, object] = {}
        self.bvc_pub = self.create_publisher(MarkerArray, "/swarm/bvc_markers", 10)
        self.obs_pub = self.create_publisher(MarkerArray, "/swarm/obstacles", 10)
        self.timer = self.create_timer(0.03, self._poll_udp)
        self.get_logger().info(f"Listening for simulator UDP telemetry on 127.0.0.1:{port}")

    def _poll_udp(self) -> None:
        latest = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
                latest = data
            except BlockingIOError:
                break
        if latest is None:
            return

        payload = json.loads(latest.decode("utf-8"))
        stamp = self.get_clock().now().to_msg()

        bvc_markers = MarkerArray()
        for r in payload.get("robots", []):
            rid = int(r["id"])
            if rid not in self.odom_pubs:
                self.odom_pubs[rid] = self.create_publisher(Odometry, f"/robot_{rid}/odom", 10)

            ex, ey, eth = r["est"]
            cov = r.get("cov_xy", [0.0, 0.0, 0.0, 0.0])

            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "map"
            odom.child_frame_id = f"robot_{rid}_base_link"
            odom.pose.pose.position.x = ex * PX_TO_M
            odom.pose.pose.position.y = (600.0 - ey) * PX_TO_M
            odom.pose.pose.orientation.z = math.sin(-eth * 0.5)
            odom.pose.pose.orientation.w = math.cos(-eth * 0.5)
            odom.pose.covariance[0] = cov[0] * (PX_TO_M ** 2)
            odom.pose.covariance[1] = -cov[1] * (PX_TO_M ** 2)
            odom.pose.covariance[6] = -cov[2] * (PX_TO_M ** 2)
            odom.pose.covariance[7] = cov[3] * (PX_TO_M ** 2)
            odom.twist.twist.linear.x = float(r["v"]) * PX_TO_M
            odom.twist.twist.angular.z = -float(r["w"])
            self.odom_pubs[rid].publish(odom)

            bvc = r.get("bvc", [])
            if len(bvc) >= 3:
                m = Marker()
                m.header.stamp = stamp
                m.header.frame_id = "map"
                m.ns = "u_bvc"
                m.id = rid
                m.type = Marker.LINE_STRIP
                m.action = Marker.ADD
                m.lifetime.sec = 0
                m.lifetime.nanosec = 200_000_000
                m.scale.x = 0.04
                m.color.r = 0.2 + 0.2 * (rid % 3)
                m.color.g = 0.75
                m.color.b = 0.95
                m.color.a = 0.9
                for px, py in bvc + [bvc[0]]:
                    m.points.append(Point(x=px * PX_TO_M, y=(600.0 - py) * PX_TO_M, z=0.05))
                bvc_markers.markers.append(m)

        self.bvc_pub.publish(bvc_markers)

        obs_markers = MarkerArray()
        for idx, poly in enumerate(payload.get("polygons", [])):
            if len(poly) < 3:
                continue
            m = Marker()
            m.header.stamp = stamp
            m.header.frame_id = "map"
            m.ns = "polygons"
            m.id = idx
            m.type = Marker.LINE_STRIP
            m.action = Marker.ADD
            m.scale.x = 0.08
            m.color.r = 0.82
            m.color.g = 0.60
            m.color.b = 0.40
            m.color.a = 1.0
            for px, py in poly + [poly[0]]:
                m.points.append(Point(x=px * PX_TO_M, y=(600.0 - py) * PX_TO_M, z=0.1))
            obs_markers.markers.append(m)

        self.obs_pub.publish(obs_markers)


def main() -> None:
    rclpy.init()
    node = SwarmTelemetryBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.sock.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()