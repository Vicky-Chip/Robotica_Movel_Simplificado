#!/usr/bin/env python3
"""
Nó Principal ROS 2 de Navegação Autônoma em Ambiente Desconhecido (rm_parte3_jean):
- NÃO acessa nenhum mapa prévio nem coordenadas reais de obstáculos.
- Lê apenas `/scan` (LiDAR 2D 360°, 2,0 m), os 3 ultrassons frontais e a pose do robô.
- Processa o LiDAR explicitamente como nuvem de pontos:
    * Validação e filtragem de leituras inválidas / fora do alcance / outliers;
    * Projeção para `base_link` e transformação SE(2) para `odom`;
    * Agrupamento Euclidiano (clustering) de obstáculos;
    * Publicação nativa de `sensor_msgs/msg/PointCloud2` em `/parte3_jean/cloud_local`
      e `/parte3_jean/cloud_world`.
- Executa navegação ponto-a-ponto até `(goal_x, goal_y)` (ou metas via `/goal_pose`)
  integrando o contorno por nuvem de pontos (TangentBug / Wall-Following) com a
  inversão cinemática M(theta)^-1 do controlador de ponto deslocado d da Parte I.
"""

import json
import math
import threading
import numpy as np

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import String

from gz import transport13
from gz.msgs10.pose_v_pb2 import Pose_V

from .pointcloud_processor import (
    build_pointcloud2_msg,
    cluster_pointcloud,
    filter_and_project_lidar,
    fuse_ultrasonic_points,
    transform_body_to_world,
)
from .reactive_fl_navigator import ReactiveFeedbackLinearizationNavigator


def quaternion_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def min_valid_range(msg: LaserScan, max_r: float) -> float:
    arr = np.asarray(msg.ranges, dtype=float)
    valid = np.isfinite(arr) & (arr >= max(0.02, msg.range_min)) & (arr <= max_r)
    if not np.any(valid):
        return max_r
    return float(np.min(arr[valid]))


class Parte3JeanNavigatorNode(Node):
    def __init__(self):
        super().__init__('parte3_jean_navigator')

        self.declare_parameter('world_name', 'arena_parte3_obstaculos')
        self.declare_parameter('goal_x', 3.8)
        self.declare_parameter('goal_y', 3.8)
        self.declare_parameter('goal_tolerance', 0.16)
        self.declare_parameter('lidar_max_range', 2.0)
        self.declare_parameter('ultrasonic_max_range', 1.5)
        self.declare_parameter('safe_radius', 0.35)
        self.declare_parameter('control_point_d', 0.15)
        self.declare_parameter('kp_fl', 1.8)
        self.declare_parameter('max_speed', 0.48)
        self.declare_parameter('max_turn', 2.20)

        self.world_name = str(self.get_parameter('world_name').value)
        self.goal_x = float(self.get_parameter('goal_x').value)
        self.goal_y = float(self.get_parameter('goal_y').value)
        self.goal_tol = float(self.get_parameter('goal_tolerance').value)
        self.lidar_max_range = float(self.get_parameter('lidar_max_range').value)
        self.ultra_max_range = float(self.get_parameter('ultrasonic_max_range').value)
        self.control_point_d = float(self.get_parameter('control_point_d').value)

        self.navigator = ReactiveFeedbackLinearizationNavigator(
            lidar_max_range=self.lidar_max_range,
            ultrasonic_max_range=self.ultra_max_range,
            safe_radius=float(self.get_parameter('safe_radius').value),
            control_point_d=self.control_point_d,
            kp_fl=float(self.get_parameter('kp_fl').value),
            max_v=float(self.get_parameter('max_speed').value),
            max_w=float(self.get_parameter('max_turn').value),
        )

        self.pose = None
        self.gz_pose_received = False
        self.pose_lock = threading.Lock()

        self.raw_scan = None
        self.scan_angle_min = -math.pi
        self.scan_angle_inc = 2.0 * math.pi / 360.0
        self.scan_range_min = 0.12
        self.min_lidar = self.lidar_max_range
        self.u_front = self.ultra_max_range
        self.u_left = self.ultra_max_range
        self.u_right = self.ultra_max_range

        self.reached = False
        self.step_counter = 0

        # Subscrições de sensores e pose (zero acesso a mapa/obstáculos!)
        self.gz_node = transport13.Node()
        self.gz_node.subscribe(Pose_V, f'/world/{self.world_name}/dynamic_pose/info', self.on_gz_pose_v)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/ultrasonic/front/scan', self.on_u_front, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/ultrasonic/left/scan', self.on_u_left, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/ultrasonic/right/scan', self.on_u_right, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/goal_pose', self.on_goal_pose, 10)

        latched_qos = QoSProfile(
            depth=2,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/parte3_jean/robot_pose', 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/parte3_jean/goal_pose', latched_qos)
        self.path_pub = self.create_publisher(Path, '/parte3_jean/robot_path', 10)
        self.cloud_local_pub = self.create_publisher(PointCloud2, '/parte3_jean/cloud_local', 10)
        self.cloud_world_pub = self.create_publisher(PointCloud2, '/parte3_jean/cloud_world', 10)
        self.status_pub = self.create_publisher(String, '/parte3_jean/status', 10)
        self.debug_pub = self.create_publisher(String, '/parte3_jean/perception_debug', 10)

        self.robot_path_msg = Path()
        self.robot_path_msg.header.frame_id = 'odom'

        self.dt = 0.02  # 50 Hz
        self.timer = self.create_timer(self.dt, self.control_step)
        self.get_logger().info(
            f'rm_parte3_jean iniciado! Ambiente 100% desconhecido | Mundo={self.world_name} | '
            f'Meta=({self.goal_x:.2f}, {self.goal_y:.2f}) | d={self.control_point_d:.2f}m | '
            f'LiDAR={self.lidar_max_range:.1f}m (PointCloud2 + Clustering)'
        )

    def on_gz_pose_v(self, msg: Pose_V):
        for p in msg.pose:
            if p.name == 'rm_bot':
                qw, qx, qy, qz = p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                with self.pose_lock:
                    self.pose = (p.position.x, p.position.y, yaw)
                    self.gz_pose_received = True
                break

    def on_odom(self, msg: Odometry):
        if self.gz_pose_received:
            return
        p = msg.pose.pose.position
        yaw = quaternion_to_yaw(msg.pose.pose.orientation)
        with self.pose_lock:
            self.pose = (p.x, p.y, yaw)

    def on_goal_pose(self, msg: PoseStamped):
        self.goal_x = float(msg.pose.position.x)
        self.goal_y = float(msg.pose.position.y)
        self.reached = False
        self.navigator.reset_state()
        self.get_logger().info(f'Nova meta recebida em /goal_pose: ({self.goal_x:.2f}, {self.goal_y:.2f})')

    def on_scan(self, msg: LaserScan):
        self.raw_scan = np.asarray(msg.ranges, dtype=float)
        self.scan_angle_min = float(msg.angle_min)
        self.scan_angle_inc = float(msg.angle_increment)
        self.scan_range_min = max(0.12, float(msg.range_min))
        valid = np.isfinite(self.raw_scan) & (self.raw_scan >= self.scan_range_min) & (self.raw_scan <= self.lidar_max_range)
        self.min_lidar = float(np.min(self.raw_scan[valid])) if np.any(valid) else self.lidar_max_range

    def on_u_front(self, msg: LaserScan):
        self.u_front = min_valid_range(msg, self.ultra_max_range)

    def on_u_left(self, msg: LaserScan):
        self.u_left = min_valid_range(msg, self.ultra_max_range)

    def on_u_right(self, msg: LaserScan):
        self.u_right = min_valid_range(msg, self.ultra_max_range)

    def publish_cmd(self, v: float, w: float):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def control_step(self):
        with self.pose_lock:
            cur_pose = self.pose
        if cur_pose is None:
            return

        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return

        x, y, yaw = cur_pose
        stamp = now.to_msg()
        self.step_counter += 1

        # Publica pose do robô e meta
        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = 'odom'
        pose_msg.pose.position.x = x
        pose_msg.pose.position.y = y
        pose_msg.pose.orientation.z = math.sin(yaw * 0.5)
        pose_msg.pose.orientation.w = math.cos(yaw * 0.5)
        self.pose_pub.publish(pose_msg)

        if self.step_counter == 1 or self.step_counter % 50 == 0:
            g_msg = PoseStamped()
            g_msg.header.stamp = stamp
            g_msg.header.frame_id = 'odom'
            g_msg.pose.position.x = self.goal_x
            g_msg.pose.position.y = self.goal_y
            g_msg.pose.orientation.w = 1.0
            self.goal_pub.publish(g_msg)

        if self.step_counter % 8 == 0:
            self.robot_path_msg.header.stamp = stamp
            self.robot_path_msg.poses.append(pose_msg)
            self.path_pub.publish(self.robot_path_msg)

        # 1) Pipeline de Percepção: LaserScan bruto -> Filtragem -> Nuvem 2D -> Clustering
        proc = filter_and_project_lidar(
            self.raw_scan,
            self.scan_angle_min,
            self.scan_angle_inc,
            range_min=self.scan_range_min,
            max_range=self.lidar_max_range,
        )
        pts_lidar = proc['pts_filtered']
        labels, clusters = cluster_pointcloud(pts_lidar, eps=0.25, min_pts=3)
        pts_world = transform_body_to_world(pts_lidar, x, y, yaw)

        # Publica nuvens nativas PointCloud2 a 10 Hz (a cada 5 passos)
        if self.step_counter % 5 == 0:
            self.cloud_local_pub.publish(build_pointcloud2_msg(pts_lidar, labels, 'base_link', stamp))
            self.cloud_world_pub.publish(build_pointcloud2_msg(pts_world, labels, 'odom', stamp))

        # Fusão com ultrassons frontais para proteção de curtíssimo alcance
        local_fused = fuse_ultrasonic_points(
            pts_lidar, self.u_front, self.u_left, self.u_right, self.ultra_max_range
        )
        min_ultra = min(self.u_front, self.u_left, self.u_right)

        if self.reached:
            self.publish_cmd(0.0, 0.0)
            self.status_pub.publish(
                String(
                    data=f'CONCLUIDO|{self.goal_x:.3f}|{self.goal_y:.3f}|0.0|META_ATINGIDA|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|{len(clusters)}|{len(pts_lidar)}'
                )
            )
            return

        # 2) Passo do Navegador Autônomo integrado à linearização por ponto deslocado d
        res = self.navigator.compute_step(
            x=x,
            y=y,
            yaw=yaw,
            goal_x=self.goal_x,
            goal_y=self.goal_y,
            local_pts=local_fused,
            u_front=self.u_front,
            u_left=self.u_left,
            u_right=self.u_right,
            goal_tol=self.goal_tol,
        )

        self.publish_cmd(res['v'], res['w'])
        if res['reached']:
            self.reached = True
            self.get_logger().info(
                f'>>> META ATINGIDA ({self.goal_x:.2f}, {self.goal_y:.2f})! '
                f'Dist final = {res["dist_goal"]*100:.1f} cm <<<'
            )

        self.status_pub.publish(
            String(
                data=f'NAV|{self.goal_x:.3f}|{self.goal_y:.3f}|{res["dist_goal"]:.4f}|{res["mode"]}|'
                     f'{self.min_lidar:.3f}|{min_ultra:.3f}|{len(clusters)}|{len(pts_lidar)}'
            )
        )

        # Publica snapshot detalhado de percepção (bruto vs processado + clusters + corredores) a 5 Hz
        if self.step_counter % 10 == 0 and self.raw_scan is not None:
            raw_r = proc['raw_ranges']
            raw_clean = [
                round(float(val), 4) if math.isfinite(val) else -1.0
                for val in raw_r.tolist()
            ]
            dbg = {
                'pose': [round(x, 4), round(y, 4), round(yaw, 4)],
                'goal': [round(self.goal_x, 4), round(self.goal_y, 4)],
                'mode': res['mode'],
                'v': round(res['v'], 4),
                'w': round(res['w'], 4),
                'alpha_goal': round(res['alpha_goal'], 4),
                'chosen_angle': round(res['chosen_angle'], 4),
                'bypass_side': int(self.navigator.bypass_side),
                'angle_min': round(self.scan_angle_min, 5),
                'angle_inc': round(self.scan_angle_inc, 5),
                'raw_ranges': raw_clean,
                'n_valid': int(np.sum(proc['valid_mask'])),
                'n_out_of_range': int(np.sum(proc['out_of_range_mask'])),
                'n_invalid': int(np.sum(proc['invalid_mask'])),
                'n_outliers': int(proc['num_outliers_removed']),
                'pts_body': np.round(pts_lidar, 4).tolist(),
                'pts_world': np.round(pts_world, 4).tolist(),
                'labels': labels.tolist(),
                'clusters': clusters,
                'clearances': [round(float(c), 4) for c in res['clearances'].tolist()],
            }
            self.debug_pub.publish(String(data=json.dumps(dbg)))


def main(args=None):
    rclpy.init(args=args)
    node = Parte3JeanNavigatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        try:
            if rclpy.ok():
                node.publish_cmd(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
