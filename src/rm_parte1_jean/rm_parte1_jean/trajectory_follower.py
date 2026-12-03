#!/usr/bin/env python3
"""
Nó ROS 2 de Rastreamento em Malha Fechada (rm_parte1_jean):
- Arena 10x10m limpa (sem obstáculos, sem mapeamento SLAM, sem ruídos e sem distúrbios).
- Segue sequencialmente as 5 trajetórias analíticas centralizadas na origem (0, 0):
    1: (A cos 5t, A sen 3t)
    2: (A cos 3t, A sen 5t)
    3: (A cos t,  A sen 3t)
    4: (A cos 3t, A sen t)
    5: (A cos t,  A sen t)
- Usa exclusivamente o Controlador por Linearização por Realimentação de Ponto
  Deslocado à distância d (feedback_linearization_controller.py):
    [v, w]^T = M(theta)^-1 * [vx_r + kx*(x_r - x_d), vy_r + ky*(y_r - y_d)]^T
"""

import math
import threading

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

from gz import transport13
from gz.msgs10.pose_v_pb2 import Pose_V

from .feedback_linearization_controller import (
    control_point_position,
    go_to_start_feedback_linearization,
    track_reference_feedback_linearization,
)
from .trajectories import TRAJECTORIES_SPEC, compute_reference, trajectory_period


def quaternion_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class JeanTrajectoryFollower(Node):
    def __init__(self):
        super().__init__('trajectory_follower_jean')

        # Parâmetros do controlador de ponto deslocado à distância d
        self.declare_parameter('amplitude', 3.0)
        self.declare_parameter('control_point_d', 0.15)
        self.declare_parameter('kx', 2.0)
        self.declare_parameter('ky', 2.0)
        self.declare_parameter('max_speed', 0.55)
        self.declare_parameter('max_turn', 2.40)
        self.declare_parameter('trajectory_id', 0)   # 0 = todas as 5 em sequência; 1..5 = apenas uma
        self.declare_parameter('loop_sequence', True)
        self.declare_parameter('skip_go_to_start', False)
        self.declare_parameter('world_name', 'arena_sem_caixas')

        self.amplitude = float(self.get_parameter('amplitude').value)
        self.control_point_d = float(self.get_parameter('control_point_d').value)
        self.kx = float(self.get_parameter('kx').value)
        self.ky = float(self.get_parameter('ky').value)
        self.max_v = float(self.get_parameter('max_speed').value)
        self.max_w = float(self.get_parameter('max_turn').value)
        traj_param = int(self.get_parameter('trajectory_id').value)
        self.loop_sequence = bool(self.get_parameter('loop_sequence').value)
        self.skip_go_to_start = bool(self.get_parameter('skip_go_to_start').value)
        self.world_name = str(self.get_parameter('world_name').value)

        if traj_param in TRAJECTORIES_SPEC:
            self.sequence = [traj_param]
        else:
            self.sequence = [1, 2, 3, 4, 5]

        self.seq_idx = 0
        self.current_traj_id = self.sequence[0]
        # Se skip_go_to_start=True, inicia diretamente em SEGUINDO_TRAJETORIA (condição inicial fora da curva)
        self.state = 'SEGUINDO_TRAJETORIA' if self.skip_go_to_start else 'INDO_PARA_INICIO'
        self.traj_start_clock = None

        self.pose = None
        self.gz_pose_received = False
        self.pose_lock = threading.Lock()

        # Leitura direta da pose real (sem ruído) no Gazebo + fallback para /odom
        self.gz_node = transport13.Node()
        gz_topic = f'/world/{self.world_name}/dynamic_pose/info'
        self.gz_node.subscribe(Pose_V, gz_topic, self.on_gz_pose_v)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)

        # Publicadores de comando e telemetria
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/parte1_jean/robot_pose', 10)
        self.cp_pub = self.create_publisher(PoseStamped, '/parte1_jean/control_point_pose', 10)
        self.ref_pub = self.create_publisher(PoseStamped, '/parte1_jean/reference_pose', 10)
        self.ref_path_pub = self.create_publisher(Path, '/parte1_jean/reference_path', 10)
        self.robot_path_pub = self.create_publisher(Path, '/parte1_jean/robot_path', 10)
        self.cp_path_pub = self.create_publisher(Path, '/parte1_jean/control_point_path', 10)
        self.status_pub = self.create_publisher(String, '/parte1_jean/status', 10)

        self.robot_path_msg = Path()
        self.robot_path_msg.header.frame_id = 'odom'
        self.cp_path_msg = Path()
        self.cp_path_msg.header.frame_id = 'odom'
        self.step_counter = 0

        self.dt = 0.02  # 50 Hz em tempo simulado
        self.timer = self.create_timer(self.dt, self.control_step)
        self.get_logger().info(
            f'rm_parte1_jean iniciado! Controlador: Linearização por Ponto Deslocado '
            f'(d={self.control_point_d:.2f}m, kx={self.kx:.1f}, ky={self.ky:.1f}) | '
            f'Trajetórias={self.sequence} | Amplitude={self.amplitude:.1f}m | '
            f'skip_go_to_start={self.skip_go_to_start}'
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

    def publish_cmd(self, v: float, w: float):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def publish_ideal_curve(self, traj_id: int, stamp):
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = 'odom'
        period = trajectory_period(traj_id)
        n_pts = 360
        for i in range(n_pts + 1):
            tk = (i / n_pts) * period
            xr, yr, *_ = compute_reference(traj_id, tk, self.amplitude)
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = xr
            ps.pose.position.y = yr
            path.poses.append(ps)
        self.ref_path_pub.publish(path)

    def control_step(self):
        with self.pose_lock:
            cur_pose = self.pose
        if cur_pose is None:
            return

        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return

        x, y, yaw = cur_pose
        x_d, y_d = control_point_position(x, y, yaw, self.control_point_d)
        stamp = now.to_msg()

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = 'odom'
        pose_msg.pose.position.x = x
        pose_msg.pose.position.y = y
        pose_msg.pose.orientation.z = math.sin(yaw * 0.5)
        pose_msg.pose.orientation.w = math.cos(yaw * 0.5)
        self.pose_pub.publish(pose_msg)

        cp_msg = PoseStamped()
        cp_msg.header.stamp = stamp
        cp_msg.header.frame_id = 'odom'
        cp_msg.pose.position.x = x_d
        cp_msg.pose.position.y = y_d
        cp_msg.pose.orientation = pose_msg.pose.orientation
        self.cp_pub.publish(cp_msg)

        self.step_counter += 1
        if self.step_counter % 10 == 0:
            self.robot_path_msg.header.stamp = stamp
            self.robot_path_msg.poses.append(pose_msg)
            if len(self.robot_path_msg.poses) > 1500:
                self.robot_path_msg.poses = self.robot_path_msg.poses[-1500:]
            self.robot_path_pub.publish(self.robot_path_msg)

            self.cp_path_msg.header.stamp = stamp
            self.cp_path_msg.poses.append(cp_msg)
            if len(self.cp_path_msg.poses) > 1500:
                self.cp_path_msg.poses = self.cp_path_msg.poses[-1500:]
            self.cp_path_pub.publish(self.cp_path_msg)

        if self.state == 'CONCLUIDO':
            self.publish_cmd(0.0, 0.0)
            self.status_pub.publish(String(data='CONCLUIDO'))
            return

        # Ponto inicial comum de todas as 5 curvas em t = 0: (A, 0) com orientação +pi/2
        x0, y0, vx0, vy0, _, _ = compute_reference(self.current_traj_id, 0.0, self.amplitude)
        yaw0 = math.atan2(vy0, vx0)

        if self.state == 'INDO_PARA_INICIO':
            v, w, aligned = go_to_start_feedback_linearization(
                x, y, yaw, x0, y0, yaw0,
                d=self.control_point_d,
                max_v=self.max_v,
                max_w=self.max_w,
            )
            self.publish_cmd(v, w)

            ref_msg = PoseStamped()
            ref_msg.header.stamp = stamp
            ref_msg.header.frame_id = 'odom'
            ref_msg.pose.position.x = x0
            ref_msg.pose.position.y = y0
            self.ref_pub.publish(ref_msg)

            err_d0 = math.hypot(x0 - x_d, y0 - y_d)
            err_c0 = math.hypot(x0 - x, y0 - y)
            self.status_pub.publish(
                String(data=f'INICIO|0|{x0:.4f}|{y0:.4f}|{err_d0:.4f}|{err_c0:.4f}|{x_d:.4f}|{y_d:.4f}')
            )

            if aligned:
                self.state = 'SEGUINDO_TRAJETORIA'
                self.traj_start_clock = now
                self.robot_path_msg.poses.clear()
                self.cp_path_msg.poses.clear()
                self.publish_ideal_curve(self.current_traj_id, stamp)
                self.get_logger().info(
                    f'Iniciando {TRAJECTORIES_SPEC[self.current_traj_id]["name"]} '
                    f'(período = {trajectory_period(self.current_traj_id):.1f}s) | '
                    f'P_d(0)=({x_d:.3f}, {y_d:.3f})'
                )
            return

        # Quando skip_go_to_start=True, inicia o relógio da trajetória no primeiro passo
        if self.traj_start_clock is None:
            self.traj_start_clock = now
            self.robot_path_msg.poses.clear()
            self.cp_path_msg.poses.clear()
            self.publish_ideal_curve(self.current_traj_id, stamp)
            self.get_logger().info(
                f'Iniciando {TRAJECTORIES_SPEC[self.current_traj_id]["name"]} '
                f'DIRETO (condição inicial fora da trajetória) | '
                f'Centro(0)=({x:.3f}, {y:.3f}) | P_d(0)=({x_d:.3f}, {y_d:.3f}) | '
                f'Ref(0)=({x0:.3f}, {y0:.3f})'
            )

        # Tempo exato decorrido na trajetória atual medido pelo relógio simulado
        traj_elapsed = (now - self.traj_start_clock).nanoseconds * 1e-9
        period = trajectory_period(self.current_traj_id)

        if traj_elapsed >= period:
            self.get_logger().info(
                f'Concluída {TRAJECTORIES_SPEC[self.current_traj_id]["name"]}!'
            )
            self.seq_idx += 1
            if self.seq_idx < len(self.sequence):
                self.current_traj_id = self.sequence[self.seq_idx]
                self.traj_start_clock = now
                traj_elapsed = 0.0
                self.robot_path_msg.poses.clear()
                self.cp_path_msg.poses.clear()
                self.publish_ideal_curve(self.current_traj_id, stamp)
                self.get_logger().info(
                    f'Alternando suavemente para {TRAJECTORIES_SPEC[self.current_traj_id]["name"]} '
                    f'(período = {trajectory_period(self.current_traj_id):.1f}s)'
                )
            elif self.loop_sequence:
                self.seq_idx = 0
                self.current_traj_id = self.sequence[0]
                self.traj_start_clock = now
                traj_elapsed = 0.0
                self.robot_path_msg.poses.clear()
                self.cp_path_msg.poses.clear()
                self.publish_ideal_curve(self.current_traj_id, stamp)
                self.get_logger().info('Reiniciando ciclo completo das 5 trajetórias!')
            else:
                self.state = 'CONCLUIDO'
                self.publish_cmd(0.0, 0.0)
                self.status_pub.publish(String(data='CONCLUIDO'))
                self.get_logger().info('Todas as 5 trajetórias foram concluídas com sucesso!')
                return

        # Malha fechada por linearização por realimentação do ponto deslocado à distância d
        x_r, y_r, vx_r, vy_r, _, _ = compute_reference(
            self.current_traj_id, traj_elapsed, self.amplitude
        )

        v, w, err_d, err_center, x_d, y_d = track_reference_feedback_linearization(
            x, y, yaw,
            x_r, y_r, vx_r, vy_r,
            d=self.control_point_d,
            kx=self.kx,
            ky=self.ky,
            max_v=self.max_v,
            max_w=self.max_w,
        )
        self.publish_cmd(v, w)

        ref_msg = PoseStamped()
        ref_msg.header.stamp = stamp
        ref_msg.header.frame_id = 'odom'
        ref_msg.pose.position.x = x_r
        ref_msg.pose.position.y = y_r
        self.ref_pub.publish(ref_msg)

        self.status_pub.publish(
            String(
                data=f'TRAJ|{self.current_traj_id}|{x_r:.4f}|{y_r:.4f}|'
                     f'{err_d:.4f}|{err_center:.4f}|{x_d:.4f}|{y_d:.4f}'
            )
        )


def main(args=None):
    rclpy.init(args=args)
    node = JeanTrajectoryFollower()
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
